"""Enrichment: named entities (spaCy, offline), LLM record extraction from text, LLM gap filling with confidence."""
from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd
from pydantic import BaseModel
from rapidfuzz import fuzz, process

from . import llm
from .models import Entity

_LABELS = {"ORG": "org", "PERSON": "person", "GPE": "place", "LOC": "place", "PRODUCT": "product",
           "MONEY": "money", "NORP": "group", "EVENT": "event"}
_NOISE = {"isbn", "issn", "retrieved", "archived", "doi", "pmid", "jstor", "oclc", "wayback machine", "the original"}
_nlp = None


def nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    return _nlp


def entities(texts: list[str], run_id: str = "", types: set[str] | None = None) -> list[Entity]:
    """Aggregate entities across texts; near-identical names are merged into one entity with aliases."""
    counts: dict[tuple[str, str], int] = {}
    for doc in nlp().pipe((t[:100_000] for t in texts), batch_size=8):
        for e in doc.ents:
            t = _LABELS.get(e.label_)
            name = e.text.strip(" .,'\"")
            if t and len(name) > 1 and name.lower() not in _NOISE and (types is None or t in types):
                counts[(name, t)] = counts.get((name, t), 0) + 1
    # spaCy-sm sometimes tags one name as org AND person AND place: keep only its majority type
    best: dict[str, tuple[str, int]] = {}
    for (name, t), n in counts.items():
        k = name.lower()
        if k not in best or n > best[k][1]:
            best[k] = (t, n)
    totals: dict[str, int] = {}
    for (name, t), n in counts.items():
        totals[name.lower()] = totals.get(name.lower(), 0) + n
    counts = {(name, t): totals[name.lower()] for (name, t) in counts if best[name.lower()][0] == t}
    out: list[Entity] = []
    for (name, t), n in sorted(counts.items(), key=lambda x: -x[1]):
        same = [e for e in out if e.type == t]
        hit = process.extractOne(name, [e.name for e in same], scorer=fuzz.token_sort_ratio, score_cutoff=90) if same else None
        if hit:
            e = same[hit[2]]
            e.mentions += n
            if name not in e.aliases:
                e.aliases.append(name)
        else:
            out.append(Entity(run_id=run_id, name=name, type=t, mentions=n))
    return out


def link(names: list[str], ents: list[Entity], cutoff: int = 88) -> list[str]:
    """Entity id for each name ('' when no match)."""
    choices = {a: e.id for e in ents for a in [e.name, *e.aliases]}
    keys = list(choices)
    out = []
    for n in names:
        hit = process.extractOne(str(n), keys, scorer=fuzz.token_sort_ratio, score_cutoff=cutoff) if keys and n else None
        out.append(choices[hit[0]] if hit else "")
    return out


class FieldSpec(BaseModel):
    name: str
    type: str = "string"  # string | number | date | list
    description: str = ""


class _Extraction(BaseModel):
    records: list[dict[str, Any]]


_WORD = re.compile(r"[a-z0-9]{3,}")


def focus(text: str, terms: str, max_chars: int) -> str:
    """Keep the paragraphs most relevant to the task (term overlap, numbers), in original order.
    Cuts LLM tokens 2-4x on long pages without losing the facts."""
    if len(text) <= max_chars:
        return text
    want = set(_WORD.findall(terms.lower()))
    paras = [p for p in re.split(r"\n+", text) if len(p.strip()) > 30]
    scored = []
    for i, p in enumerate(paras):
        words = set(_WORD.findall(p.lower()))
        scored.append((len(words & want) + 0.5 * bool(re.search(r"\d", p)), i))
    keep, size = set(), 0
    for score, i in sorted(scored, reverse=True):
        if size + len(paras[i]) > max_chars:
            continue
        keep.add(i)
        size += len(paras[i])
    return "\n".join(paras[i] for i in sorted(keep))


def extract_records(text: str, fields: list[FieldSpec], question: str, max_chars: int = 12000) -> list[dict]:
    """Structured rows from unstructured text. Only facts present in the text; missing → null."""
    spec = "\n".join(f"- {f.name} ({f.type}): {f.description}" for f in fields)
    body = focus(text, question + " " + " ".join(f"{f.name} {f.description}" for f in fields), max_chars)
    prompt = (f"Task context: {question}\n\nExtract every relevant item from the TEXT as records with these fields:\n{spec}\n"
              "Only items that are in scope of the task context; skip unrelated entities mentioned in passing. "
              "Use null when a field is not stated. Do not guess. Numbers as plain numbers (convert lakh/crore/million).\n"
              f"Return {{\"records\": [...]}}.\n\nTEXT:\n{body}")
    res = llm.ask(prompt, _Extraction, fast=True)
    names = {f.name for f in fields}
    return [{k: r.get(k) for k in names} for r in res.records if any(r.get(k) not in (None, "") for k in names)]


class _Resolve(BaseModel):
    same_as: dict[str, str] = {}      # alias → canonical name
    renamed: dict[str, str] = {}      # former company name → current name
    out_of_scope: list[str] = []


def resolve(names: list[str], task: str) -> tuple[dict[str, str], list[str]]:
    """Entity resolution in one cheap call: former names / abbreviations → one name, and names outside the task scope."""
    names = [n for n in dict.fromkeys(map(str, names)) if n and n != "None"][:120]
    if len(names) < 2:
        return {}, []
    r = llm.ask(f"TASK: {task}\nNAMES: {json.dumps(names)}\n"
                "1) same_as: names in the list that are the SAME entity (abbreviation, legal name vs brand) → the "
                "brand name used in the list. Different products or subsidiaries of one parent stay separate.\n"
                "2) renamed: check EVERY name: is it a company's FORMER name, from before a well-known rebrand? "
                "Map it to the current name, even if the current name is not in the list (e.g. {\"Facebook\": \"Meta\"}).\n"
                "3) out_of_scope: names that clearly do not belong to the task's scope.\nUse names exactly as given.",
                _Resolve)  # strong model: the fast one missed renames like Grofers → Blinkit
    valid = set(names)
    r.same_as = {**r.renamed, **r.same_as}
    for n in names:  # 'Legal Name Pvt Ltd (Brand)' where Brand is also listed → Brand, no LLM needed
        m = re.search(r"\(([^)]+)\)\s*$", n)
        if m and m.group(1).strip() in valid and m.group(1).strip() != n:
            r.same_as.setdefault(n, m.group(1).strip())
    # b may be outside the list: a lone old name ("Grofers") is renamed to its current one; the log shows every rename
    same = {a: b for a, b in r.same_as.items() if a in valid and b and a != b}
    return same, [n for n in r.out_of_scope if n in valid]


class _Harmonise(BaseModel):
    same_as: dict[str, str] = {}  # variant label → label to keep


def harmonise(values: list[str], column: str) -> dict[str, str]:
    """Synonym labels in one category column ('Financial technology', 'FinTech') → one label already in the column."""
    values = [v for v in dict.fromkeys(map(str, values)) if v and v != "None"][:80]
    if len(values) < 3:
        return {}
    r = llm.ask(f"Column '{column}' has these labels: {json.dumps(values)}\n"
                "same_as: map each label that means the SAME category as another label (synonym, spelling, "
                "abbreviation) to the one label to keep. The label to keep must be one from the list. "
                "Leave distinct categories alone.", _Harmonise, fast=True)
    valid = set(values)
    return {a: b for a, b in r.same_as.items() if a in valid and b in valid and a != b}


class _Roster(BaseModel):
    names: list[str] = []


def roster(task: str, have: list[str], n: int) -> list[str]:
    """Names of real, well-known entities in the task's scope that the sources did not mention (names only)."""
    r = llm.ask(f"TASK: {task}\nALREADY HAVE: {json.dumps(have[:150])}\n"
                f"List up to {n} MORE real, well-known entities that fit the task's scope exactly and are not in the list. "
                "Official common names only. No duplicates, no defunct or merged entities, no guesses: fewer is fine.",
                _Roster, strict=True)
    seen = {h.lower() for h in have}
    out = [x.strip() for x in r.names if x.strip() and x.strip().lower() not in seen]
    return [x for x in dict.fromkeys(out) if not process.extractOne(x, have or [""], scorer=fuzz.ratio, score_cutoff=90)][:n]


def target_count(question: str) -> int | None:
    """'dataset of 40 fintech startups' → 40 (ignores years like 2024)."""
    for m in re.finditer(r"\b(\d{2,3})\b", question):
        n = int(m.group(1))
        if 10 <= n <= 200:
            return n
    return None


class _Fill(BaseModel):
    row: int
    field: str
    value: Any
    confidence: float
    reason: str = ""


class _Fills(BaseModel):
    fills: list[_Fill]


# people and money change or get confused: only a source may supply them, never model memory
NEVER_FILL = re.compile(r"(?i)founder|ceo|person|people|owner|director|investor|email|phone|contact|"
                        r"fund|revenue|valuation|price|amount|profit|sales|salary|employee|headcount|usd|inr|_cr$|_m$")


def fill_missing(df: pd.DataFrame, key: str, cols: list[str], context: str = "", min_conf: float = 0.85,
                 batch: int = 15, max_rows: int = 60) -> tuple[pd.DataFrame, list[dict]]:
    """Ask the LLM to fill empty cells it is confident about. Returns (df, audit log of every filled cell).
    Only stable facts (city, year, sector…): in testing the model invented founders and funding at 0.9 confidence."""
    df = df.copy()
    cols = [c for c in cols if not NEVER_FILL.search(c)]
    if not cols:
        return df, []
    todo = df[df[cols].isna().any(axis=1)].head(max_rows)
    audit: list[dict] = []
    for start in range(0, len(todo), batch):
        part = todo.iloc[start:start + batch]
        rows = [{"row": int(i), key: r[key], **{c: (None if pd.isna(r[c]) else r[c]) for c in cols}} for i, r in part.iterrows()]
        prompt = (f"{context}\nSome fields are null. Fill a null ONLY if you are confident it is a well-known public fact. "
                  f"Give confidence 0-1. Skip anything uncertain.\nRows:\n{json.dumps(rows, default=str)}")
        try:
            res = llm.ask(prompt, _Fills, strict=True)  # main model only: smaller ones guessed facts in testing
        except Exception:
            continue
        for f in res.fills:
            if f.confidence >= min_conf and f.field in cols and f.row in df.index and pd.isna(df.at[f.row, f.field]):
                v = f.value
                if pd.api.types.is_numeric_dtype(df[f.field]):
                    from .clean import parse_number
                    v = parse_number(v)
                    if v is None:
                        continue
                try:
                    df.at[f.row, f.field] = v
                except (ValueError, TypeError):  # wrong type for the column
                    continue
                audit.append(f.model_dump())
    return df, audit
