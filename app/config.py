"""Paths and settings. Everything configurable lives in .env (see .env.example)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"          # cached fetches: offline replay
DEMO = DATA / "demo"
UPLOADS = DATA / "uploads"
for d in (DATA, RAW, DEMO, UPLOADS):
    d.mkdir(parents=True, exist_ok=True)


def _load_env():
    # Minimal .env loader: python-dotenv is optional.
    # the parent folder's .env holds the key, so task copies find it and a zipped task never contains it
    for f in (ROOT / ".env", ROOT.parent / ".env"):
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"'))


_load_env()

DB_PATH = Path(os.getenv("FS_DB", DATA / "app.duckdb"))
CHROMA_PATH = DATA / "chroma"

# Cloud LLM: OpenRouter when its key is set (replaces Groq), else Groq. The GROQ_* names are the cloud slot.
OPENROUTER = bool(os.getenv("OPENROUTER_API_KEY"))
if OPENROUTER:
    CLOUD_URL = "https://openrouter.ai/api/v1"
    GROQ_KEY = os.getenv("OPENROUTER_API_KEY", "")
    # tested 2026-12-07: super-vl answered right in ~4 s; ultra-550b hung, gemma was 429 (shared free pool)
    GROQ_MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
    GROQ_FAST_MODEL = os.getenv("OPENROUTER_FAST_MODEL", GROQ_MODEL)
    GROQ_POOL = [GROQ_MODEL, "recursive/flint-v1.1:free"]  # flint: correct but ~30 s, used only when super-vl is busy
else:
    CLOUD_URL = "https://api.groq.com/openai/v1"
    GROQ_KEY = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    GROQ_FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
    # Each Groq model has its own 8k tokens/minute budget, so spreading work across models multiplies throughput.
    GROQ_POOL = [m for m in os.getenv("GROQ_POOL", f"{GROQ_MODEL},{GROQ_FAST_MODEL},qwen/qwen3.8-27b").split(",") if m]
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_FAST_MODEL = os.getenv("OLLAMA_FAST_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
OFFLINE = os.getenv("FS_OFFLINE", "0") == "1"   # force local LLM + cache-only fetches
