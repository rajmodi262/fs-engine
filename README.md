<h1 align="center">fs-engine</h1>
<p align="center"><b>Turn a question or a messy file into decisions you can check.</b></p>
<p align="center">
<img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-agent-1C3C3C">
<img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
<img alt="DuckDB" src="https://img.shields.io/badge/DuckDB-FFF000?logo=duckdb&logoColor=black">
<img alt="Ollama" src="https://img.shields.io/badge/Ollama-works%20offline-000000">
</p>

![Start screen](docs/images/01-home.jpg)


An agentic data-to-intelligence engine. Give it a question and, optionally, a messy file or some URLs.
It plans the research, collects sources, cleans and consolidates the data, finds anomalies and trends,
and writes an advisory report in which **every insight links back to its evidence**.

```mermaid
flowchart LR
  P["Planner"] --> C["Collector"] --> L["Cleaner"] --> K{"Critic"}
  K -- "too little found, once" --> C
  K --> E["Enricher"] --> A["Analyst"] --> R["Reporter"]
```

## Run

```powershell
python -m uvicorn app.main:app --port 8000      # API + UI at http://localhost:8000, docs at /docs
python scripts/selfcheck.py                     # 16 checks, ~1 min
python scripts/selfcheck.py --offline           # + full agent run with no internet (~3.5 min)
python scripts/dryrun.py companies|docs         # run a demo task on the live server, scored against its answer key
python scripts/make_demo.py                     # messy sales file + answer key
python scripts/make_demo_extra.py               # messy company list + 3 short reports, with answer keys
```

Cloud LLM: `OPENROUTER_API_KEY` in a `.env` file (copy `.env.example`) (OpenRouter free models; 50 requests/day on the free tier),
or else `GROQ_API_KEY`. Without either, or with `FS_OFFLINE=1`,
everything runs on local Ollama models (`qwen2.5:7b`, `qwen2.5:3b`, `nomic-embed-text`).

## Modes

| Mode | Trigger | What happens |
|---|---|---|
| **Table: transactions** | a CSV/XLSX/JSON with repeated keys (orders per customer) | clean (types, dates, ₹/lakh/crore, spelling variants, duplicates) → anomalies, trends, rankings → report. Follow-up questions become **read-only SQL** over the cleaned table. |
| **Table: entity list** | key column ≥80% unique, ≤300 rows (one row per company) | as above, plus entity resolution (legal name → brand, former → current name, duplicates merged), synonym labels merged (FinTech / Financial technology), audited AI gap filling, and count-based rankings and charts. |
| **Documents** | PDFs / markdown / HTML uploaded | the files are the whole corpus (no web search): extraction into a comparison table, conflicts resolved in favour of each company's own document, and **cited** follow-up answers. |
| **Research** | no file | web search + Wikipedia + news → LLM extraction into a typed table → **entity resolution** (old names, out-of-scope) → **consolidation across sources** with majority vote and visible conflicts → critic may search once more → LLM gap filling (≥0.85 confidence, audited) → report. Follow-up questions use **cited retrieval**. |

## Modules (`app/`)

| File | Role |
|---|---|
| `config.py` | paths, models, `.env` |
| `models.py` | Run, AgentStep, Source, RawDocument, Entity, Record, Signal, Insight |
| `db.py` | DuckDB tables generated from the models |
| `llm.py` | `ask(prompt, Schema)`: Pydantic-validated JSON with one self-correcting retry. OpenRouter (or Groq with a token-budget scheduler across 3 models), Ollama fallback |
| `acquire.py` | search (DuckDuckGo), fetch (httpx → Playwright), Wikipedia (REST), Google News RSS, files. **Disk cache** = offline replay |
| `clean.py` | number/date/currency parsing, fuzzy canonical spelling (never merges `250ml` with `500ml`), city aliases, dedupe, `consolidate()` |
| `enrich.py` | spaCy entities, relevance-focused LLM extraction, entity resolution, audited gap filling |
| `analyse.py` | robust z-score anomalies (per group), IsolationForest outliers, trends, Pareto rankings, gaps |
| `rag.py` | Chroma + local embeddings with citations; NL→SQL in an isolated, file-access-disabled DuckDB |
| `graph.py` | the LangGraph agent; every step logged for the live trace |
| `main.py` | FastAPI: runs, SSE stream, tables (raw/clean), evidence, ask, export (CSV/JSON/Markdown) |

## UI (`web/`)

Plain HTML/CSS/JS, no build step. Three panes: live agent trace, result canvas, evidence. Three themes switched by
`?theme=bauhaus|brutal|deck`; all components read CSS variables, so a theme is one file in `web/themes/`.

## Data model

```mermaid
erDiagram
  RUN ||--o{ AGENT_STEP : logs
  RUN ||--o{ SOURCE : collects
  SOURCE ||--o{ RAW_DOCUMENT : contains
  RAW_DOCUMENT ||--o{ RECORD : "extracted into"
  ENTITY ||--o{ RECORD : "is about"
  RUN ||--o{ SIGNAL : finds
  SIGNAL }o--o{ RECORD : "points to"
  RUN ||--o{ INSIGHT : writes
  RUN { string id
    string question
    string status }
  SOURCE { string kind
    string uri
    float reliability }
  RECORD { json fields
    float quality_score }
  SIGNAL { string kind
    float zscore }
  INSIGHT { string title
    float confidence
    list evidence_ids }
```

## API

`POST /api/upload` · `POST /api/runs` · `GET /api/runs/{id}/stream` (SSE) · `GET /api/runs/{id}` ·
`/table?which=clean|raw&q=` · `/records` `/signals` `/insights` `/entities` `/sources` `/steps` ·
`GET /api/evidence/{id}` · `POST /api/runs/{id}/ask` · `GET /api/runs/{id}/export?fmt=csv|json|md` · `GET /api/health`

## Measured (this laptop, free Groq tier; OpenRouter free calls take ~4 s, up to ~30 s when busy)

| Scenario | Time |
|---|---|
| File mode, 432 messy rows | 10–20 s |
| Company list, 30 rows, 13 gaps | ~18 s; 11 fills right, 1 debatable, 1 left empty |
| Three reports, 7 test questions | ~18 s; 7/7 correct, disagreement flagged |
| Research mode, ~12 web sources | ~2.5 min (mostly waiting for the 8k tokens/min limits) |
| File mode fully offline (Ollama 7B) | ~3.5 min |

## Known limits
- **Spelling repair can join different values.** `fuzzy_groups` joins text that is 88% alike, so `Product A`, `Product B` and `Product C`, or `North Zone` and `South Zone`, become one value. Check the cleaning log before you trust totals per group.
- Codes with leading zeros (PIN, phone) are read as numbers and lose the zeros; an unfinished last month looks like a fall in `trends`.
- Research speed and volume are capped by the free tier: OpenRouter allows 50 requests/day (a research run uses ~25–40).
- Entity resolution only merges names the model is confident about. Grofers → Blinkit and "Bundl Technologies (Swiggy)" → Swiggy are tested; obscure rebrands are not guaranteed.
- `fuzzy_groups` skips columns with more than 6,000 distinct values (O(n²) comparison).
