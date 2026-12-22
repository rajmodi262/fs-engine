"""One call for every LLM need: Groq first, Ollama as offline fallback, Pydantic-validated JSON."""
from __future__ import annotations

import json
import re
import threading
import time
from typing import TypeVar

from openai import OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

from . import config

T = TypeVar("T", bound=BaseModel)

_groq = OpenAI(base_url=config.CLOUD_URL, api_key=config.GROQ_KEY or "none", timeout=120, max_retries=0)
_ollama = OpenAI(base_url=config.OLLAMA_URL, api_key="ollama", timeout=180, max_retries=0)

usage = {"tokens": 0, "calls": 0, "last_backend": "", "waited_s": 0.0}

# ---- Groq token-budget scheduler ----
# Free tier: 8,000 tokens/minute PER MODEL. We read the remaining budget from response headers,
# route each call to a model that has room, wait briefly when all are busy, and only then use Ollama.
_lock = threading.Lock()
_budget: dict[str, dict] = {m: {"remaining": 8000, "reset_at": 0.0} for m in config.GROQ_POOL}
MAX_WAIT_S = 60  # Groq budgets refill within a minute; local 7B on long prompts is slower than waiting


def _dur(s: str) -> float:
    """'577ms' | '7.5s' | '1m2.3s' → seconds."""
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|m|s)", s or ""):
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60}[unit]
    return total


def _reserve(est: int, fast: bool, strict: bool = False) -> str | None:
    order = [config.GROQ_FAST_MODEL if fast else config.GROQ_MODEL] + ([] if strict else list(config.GROQ_POOL))
    if config.OPENROUTER:  # no token budget headers there; 429s are handled in chat()
        with _lock:
            return next((m for m in dict.fromkeys(order) if time.time() >= _budget[m]["reset_at"]), None)
    deadline = time.time() + MAX_WAIT_S
    while True:
        with _lock:
            now = time.time()
            soonest = None
            for m in dict.fromkeys(order):
                b = _budget[m]
                if now >= b["reset_at"]:
                    b["remaining"] = max(b["remaining"], 8000) if b["reset_at"] else b["remaining"]
                if b["remaining"] >= est or now >= b["reset_at"] > 0:
                    b["remaining"] -= est
                    return m
                soonest = b["reset_at"] if soonest is None else min(soonest, b["reset_at"])
        wait = (soonest or now + 1) - time.time() + 0.2
        if time.time() + wait > deadline:
            return None
        usage["waited_s"] += max(wait, 0)
        time.sleep(max(wait, 0.2))


def _record(model: str, headers) -> None:
    with _lock:
        rem = headers.get("x-ratelimit-remaining-tokens")
        if rem is not None:
            _budget[model]["remaining"] = int(float(rem))
            _budget[model]["reset_at"] = time.time() + _dur(headers.get("x-ratelimit-reset-tokens", "60s"))


def _est_tokens(messages: list[dict]) -> int:
    return sum(len(m["content"]) for m in messages) // 3 + 1200  # chars/3 + room for the reply


def chat(messages: list[dict], json_mode: bool = False, fast: bool = False, temperature: float = 0.2,
         strict: bool = False) -> str:
    """strict: only the main model may answer (facts from memory); no pool substitute, no local fallback."""
    # OpenRouter free models differ in JSON-mode support: ask() parses JSON from plain text instead
    kw = {"response_format": {"type": "json_object"}} if json_mode and not config.OPENROUTER else {}
    errors = []
    if config.GROQ_KEY and not config.OFFLINE:
        for _ in range(4):
            model = _reserve(_est_tokens(messages), fast, strict)
            if model is None:
                errors.append("groq: all models over budget")
                break
            try:
                raw = _groq.chat.completions.with_raw_response.create(
                    model=model, messages=messages, temperature=temperature, **kw)
                _record(model, raw.headers)
                r = raw.parse()
                usage["calls"] += 1
                usage["tokens"] += getattr(r.usage, "total_tokens", 0) or 0
                usage["last_backend"] = f"groq:{model}"
                text = r.choices[0].message.content or ""
                return re.sub(r"(?s)<think>.*?</think>", "", text).strip()
            except RateLimitError as e:
                m = re.search(r"try again in ([\dhms.]+)", str(e))
                with _lock:
                    _budget[model].update(remaining=0, reset_at=time.time() + (_dur(m.group(1)) if m else 20))
                errors.append(f"groq {model}: rate limited")
            except Exception as e:  # timeout, server error, offline → try Ollama
                if kw and "validate JSON" in str(e):  # Groq's JSON mode rejected it: retry as plain text, ask() parses it
                    kw = {}
                    errors.append(f"groq {model}: JSON mode rejected, retrying as text")
                    continue
                errors.append(f"groq {model}: {type(e).__name__}: {str(e)[:160]}")
                break
    if strict:
        raise RuntimeError("main model unavailable (strict) -> " + " | ".join(errors))
    model = config.OLLAMA_FAST_MODEL if fast else config.OLLAMA_MODEL
    if errors:
        print("llm fallback to ollama:", " | ".join(errors), flush=True)
    try:
        r = _ollama.chat.completions.create(model=model, messages=messages, temperature=temperature, **kw)
        usage["calls"] += 1
        usage["tokens"] += getattr(r.usage, "total_tokens", 0) or 0
        usage["last_backend"] = f"ollama:{model}"
        return r.choices[0].message.content or ""
    except Exception as e:
        errors.append(f"ollama: {type(e).__name__}: {str(e)[:160]}")
    raise RuntimeError("all LLM backends failed -> " + " | ".join(errors))


def _extract_json(text: str) -> str:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"[\[{].*[\]}]", text, re.S)
    return m.group(0) if m else text


def ask(prompt: str, schema: type[T] | None = None, system: str = "", fast: bool = False, strict: bool = False) -> T | str:
    """Plain text answer, or a validated `schema` instance (one retry that shows the model its error)."""
    sys = system or "You are a precise data and research analyst. Never invent facts; say 'unknown' when unsure."
    if schema is None:
        return chat([{"role": "system", "content": sys}, {"role": "user", "content": prompt}], fast=fast)

    spec = json.dumps(schema.model_json_schema())
    msgs = [
        {"role": "system", "content": f"{sys}\nReply with ONLY a JSON object matching this JSON schema:\n{spec}"},
        {"role": "user", "content": prompt},
    ]
    last = ""
    for attempt in range(2):
        out = chat(msgs, json_mode=True, fast=fast, strict=strict)
        if not out.strip() and attempt == 0 and not strict:  # gpt-oss can spend its whole reply on hidden reasoning: try the other model
            fast = not fast
            out = chat(msgs, json_mode=True, fast=fast)
        try:
            return schema.model_validate_json(_extract_json(out))
        except (ValidationError, ValueError) as e:
            last = str(e)[:800]
            msgs += [{"role": "assistant", "content": out},
                     {"role": "user", "content": f"That JSON was invalid: {last}\nReturn corrected JSON only."}]
    raise ValueError(f"LLM output failed validation for {schema.__name__}: {last}")


def embed(texts: list[str]) -> list[list[float]]:
    """Local embeddings via Ollama (works offline)."""
    r = _ollama.embeddings.create(model=config.EMBED_MODEL, input=texts)
    return [d.embedding for d in r.data]


def timed(fn, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    return out, int((time.perf_counter() - t) * 1000)
