"""The agent: Planner → Collector → Cleaner → Critic (↺ Collector once if coverage is thin) → Enricher → Analyst → Reporter.
Every node logs AgentSteps (DB + in-memory bus for the live SSE trace)."""
from __future__ import annotations

import json
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, field_validator

from . import acquire, analyse, clean, config, db, enrich, llm, rag
from .models import AgentStep, Insight, RawDocument, Record, Run, Source, new_id

EVENTS: dict[str, list[dict]] = {}       # run_id → steps, read by the SSE endpoint
TABLES: dict[str, dict[str, pd.DataFrame]] = {}  # run_id → {"raw", "clean"}
INDEXING: dict[str, str] = {}  # run_id → running | done
RUNS_DIR = config.DATA / "runs"
RUNS_DIR.mkdir(exist_ok=True)


def emit(run_id: str, node: str, message: str, ms: int = 0, tokens: int = 0) -> None:
    step = AgentStep(run_id=run_id, node=node, message=message, duration_ms=ms, tokens=tokens)
    db.insert(step)
    EVENTS.setdefault(run_id, []).append(json.loads(step.model_dump_json()))


# ---------------- LLM schemas ----------------
class Plan(BaseModel):
    archetype: str = Field(description="A acquire&structure | B messy-data insight | C docs Q&A | D research/market intel | "
                                       "E agentic automation | F dashboard; may combine e.g. 'A+D'")
    sub_questions: list[str] = Field(description="3-5 concrete questions that together answer the task")
    search_queries: list[str] = Field(default=[], description="up to 4 web search queries (empty if a file is given)")
    wiki_titles: list[str] = Field(default=[], description="up to 3 exact Wikipedia article titles that help")
    news_queries: list[str] = Field(default=[], description="up to 2 news queries if recency matters")
    fields: list[enrich.FieldSpec] = Field(description="3-8 fields of the target table. If a data file is given, use its "
                                                       "columns exactly. Otherwise quantities MUST be type 'number' with the "
                                                       "unit in the name, e.g. total_funding_usd_m, founded_year")
    key_field: str = Field(description="field that identifies one record, e.g. company name")


class Critique(BaseModel):
    enough: bool
    gaps: list[str] = []
    new_queries: list[str] = []


class _Ins(BaseModel):
    title: str
    body: str
    confidence: float
    severity: str = "med"
    evidence_ids: list[str] = []


class Report(BaseModel):
    headline: str
    summary: str
    insights: list[_Ins]
    recommendations: list[str] = []

    @field_validator("recommendations", mode="before")
    @classmethod
    def _flatten(cls, v):  # models sometimes return [{"recommendation": "...", "evidence_ids": [...]}]
        out = []
        for x in v or []:
            if isinstance(x, dict):
                x = next((x[k] for k in ("recommendation", "text", "action", "title") if isinstance(x.get(k), str)),
                         next((y for y in x.values() if isinstance(y, str)), json.dumps(x)))
            out.append(str(x))
        return out


class State(TypedDict, total=False):
    run_id: str
    question: str
    files: list[str]
    urls: list[str]
    plan: Plan
    docs: list[tuple[Source, RawDocument]]
    mode: str                    # "table" (file given) | "text" (web/docs)
    table: pd.DataFrame
    stats: dict
    entities: list
    signals: list
    profile: dict
    loops: int
    extra_queries: list[str]
    file_table: pd.DataFrame     # table loaded from an uploaded file
    raw_rows: list[dict]         # text mode: extracted rows so far (critic loop adds more)
    done_docs: list[str]
    conflicts: list[dict]
    entity_list: bool


def node(name: str):
    """Wrap a node: time it, count tokens, log start/finish, surface errors as steps."""
    def deco(fn):
        def run(state: State) -> dict:
            rid = state["run_id"]
            t0, tok0 = time.perf_counter(), llm.usage["tokens"]
            emit(rid, name, "started")
            out, msg = fn(state)
            emit(rid, name, msg, int((time.perf_counter() - t0) * 1000), llm.usage["tokens"] - tok0)
            return out
        return run
    return deco


_STOP = set("the and for with from that this what which their about into over into have has are was were will "
            "how who why when where list companies company india indian data".split())


def _relevance(text: str, terms: str) -> float:
    """Share of task keywords that appear anywhere in the document (long list pages put the rows late)."""
    want = {w for w in re.findall(r"[a-z0-9]{3,}", terms.lower()) if w not in _STOP}
    have = set(re.findall(r"[a-z0-9]{3,}", text.lower()))
    return len(want & have) / max(len(want), 1)


def _jsonable(v: Any):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
        return None
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    if isinstance(v, np.generic):
        return v.item()
    return v


# ---------------- nodes ----------------
@node("planner")
def planner(s: State):
    ctx = ""
    if s.get("files"):
        p = Path(s["files"][0])
        if p.suffix.lower() in acquire.TABLE_EXT:
            df = acquire.read_table(p)
            ctx = f"\nA data file is provided: {p.name}, columns {list(df.columns)}, sample rows {df.head(3).to_dict('records')}. " \
                  "Use its (snake_case) columns as fields; no web searches needed."
        else:
            ctx = f"\nA document is provided: {p.name}."
    if s.get("urls"):
        ctx += f"\nURLs provided: {s['urls']}"
    plan = llm.ask(f"TASK: {s['question']}{ctx}\nPlan the research and the target table.", Plan)
    plan.search_queries, plan.wiki_titles, plan.news_queries = plan.search_queries[:4], plan.wiki_titles[:3], plan.news_queries[:2]
    db.update_run(s["run_id"], archetype=plan.archetype)
    return ({"plan": plan, "loops": 0},
            f"archetype {plan.archetype}; {len(plan.sub_questions)} sub-questions; "
            f"schema: {', '.join(f.name for f in plan.fields)}; key: {plan.key_field}")


@node("collector")
def collector(s: State):
    rid, plan = s["run_id"], s["plan"]
    docs: list[tuple[Source, RawDocument]] = list(s.get("docs", []))
    table = s.get("file_table")
    seen = {src.uri for src, _ in docs}
    for f in s.get("files", []) if not docs else []:
        p = Path(f)
        if p.suffix.lower() in acquire.TABLE_EXT:
            table = acquire.read_table(p)
            src = Source(run_id=rid, kind="file", uri=str(p), title=p.name, reliability=0.9)
            db.insert(src)
            table["_source_id"] = src.id
            emit(rid, "collector", f"loaded table {p.name}: {len(table)} rows × {len(table.columns) - 1} cols")
        else:
            src, doc = acquire.read_text_file(p, rid)
            db.insert(src, doc)  # stored like fetched pages, so follow-up questions use cited retrieval
            docs.append((src, doc))
    urls = list(s.get("urls", []))
    own = bool(s.get("files"))  # the user's files are the corpus: no web search, only URLs they gave
    queries = s.get("extra_queries") or ([] if table is not None or own else plan.search_queries)
    for q in queries:
        try:
            hits = acquire.search(q, 4)
            urls += [h["url"] for h in hits[:3]]
            emit(rid, "collector", f"search '{q}' → {len(hits)} results")
        except Exception as e:
            emit(rid, "collector", f"search '{q}' failed: {type(e).__name__}")
    jobs = [("url", u) for u in dict.fromkeys(urls) if u not in seen]
    if table is None and not own and not s.get("extra_queries"):
        jobs += [("wiki", t) for t in plan.wiki_titles] + [("news", q) for q in plan.news_queries]

    def get(job):
        kind, x = job
        try:
            if kind == "url":
                return acquire.fetch(x, rid)
            if kind == "wiki":
                return acquire.wikipedia(x, rid)
            return acquire.news_doc(x, rid)
        except Exception:
            return None

    with ThreadPoolExecutor(8) as ex:
        got = [g for g in ex.map(get, jobs[:14]) if g and len(g[1].text) >= 300]
    new = []
    for src, doc in got:
        src.run_id = rid
        if src.uri not in seen:
            seen.add(src.uri)
            new.append((src, doc))
            db.insert(src, doc)
    docs += new
    new += [d for d in docs if d[0].kind == "file" and not s.get("docs")]  # uploaded documents, first pass
    if new:  # embeddings are slow locally (~4 chunks/s): index in the background, Q&A uses what is ready
        def _index(batch=new):
            INDEXING[rid] = "running"
            try:
                emit(rid, "indexer", f"indexed {rag.index(rid, batch)} chunks for follow-up questions")
            except Exception as e:
                emit(rid, "indexer", f"indexing skipped ({type(e).__name__}); follow-up Q&A unavailable")
            INDEXING[rid] = "done"
        threading.Thread(target=_index, daemon=True).start()
    mode = s.get("mode") or ("table" if table is not None else "text")
    return ({"docs": docs, "file_table": table, "mode": mode, "extra_queries": []},
            f"{len(got)}/{len(jobs[:14])} sources fetched; {len(docs)} documents total" + (" + 1 table" if table is not None else ""))


@node("cleaner")
def cleaner(s: State):
    rid, plan = s["run_id"], s["plan"]
    conflicts: list[dict] = []
    done, rows = set(s.get("done_docs", [])), list(s.get("raw_rows", []))
    if s["mode"] == "table":
        raw = s["file_table"]
    else:
        def ext(pair):
            src, doc = pair
            try:
                return [{**r, "_doc_id": doc.id, "_source_id": src.id} for r in
                        enrich.extract_records(doc.text, plan.fields, s["question"], max_chars=span)]
            except Exception as e:
                emit(rid, "cleaner", f"extraction failed on '{src.title[:50]}': {type(e).__name__}")
                return []
        span = 6000  # 12k was tried for list pages: the model copied one company's founders onto its neighbours
        todo = [d for d in s["docs"] if d[1].id not in done]
        terms = s["question"] + " " + " ".join(plan.sub_questions)
        scores = {d[1].id: _relevance(d[1].text, terms) for d in todo}
        cut = max(scores.values(), default=0) * 0.35
        skipped = [d for d in todo if scores[d[1].id] < cut]
        if skipped:
            emit(rid, "cleaner", f"skipped {len(skipped)} low-relevance documents: "
                                 + ", ".join(d[0].title[:40] for d in skipped[:4]))
        done |= {d[1].id for d in skipped}
        todo = [d for d in todo if scores[d[1].id] >= cut]
        with ThreadPoolExecutor(3) as ex:
            new_rows = [r for rs in ex.map(ext, todo) for r in rs]
        rows += new_rows
        done |= {d[1].id for d in todo}
        emit(rid, "cleaner", f"extracted {len(new_rows)} raw records from {len(todo)} new documents ({len(rows)} total)")
        raw = pd.DataFrame(rows) if rows else pd.DataFrame(columns=[f.name for f in plan.fields])
    key = clean.snake(plan.key_field) if clean.snake(plan.key_field) in [clean.snake(c) for c in raw.columns] else None
    text_mode = s["mode"] == "text" and key and key in raw.columns
    df, stats = clean.clean(raw, key=key, merge=not text_mode)
    # an uploaded list of entities (one row per company), not transactions (many orders per customer)
    entity_list = s["mode"] == "table" and key in df.columns and len(df) <= 300 and df[key].nunique() >= 0.8 * len(df)
    if entity_list:
        try:
            same, _ = enrich.resolve(df[key].dropna().unique().tolist(), s["question"])
        except Exception:
            same = {}
        if same:
            n_before = len(df)
            df[key] = df[key].map(lambda x: same.get(x, x))
            df = df.groupby(key, sort=False, as_index=False).first()  # merged duplicates keep every non-empty field
            stats["log"].insert(0, f"resolved {len(same)} names (" + ", ".join(f"{a} → {b}" for a, b in list(same.items())[:6])
                                + f"); {n_before - len(df)} duplicate rows merged")
            stats["rows_out"] = len(df)
        for c in [c for c in df.columns if c != key and not c.startswith("_") and stats["types"].get(c) == "text"
                  and 3 <= df[c].nunique() <= 40 and not re.search(r"city|location|hq|url|website|email", c)]:
            try:
                same = enrich.harmonise(df[c].dropna().unique().tolist(), c)
            except Exception:
                continue
            if same:
                df[c] = df[c].map(lambda x: same.get(x, x))
                stats["log"].insert(1, f"'{c}': {len(same)} synonym labels merged ("
                                    + ", ".join(f"{a} → {b}" for a, b in list(same.items())[:4]) + ")")
    if text_mode and len(df):
        n_before = len(df)
        try:
            same, out = enrich.resolve(df[key].dropna().unique().tolist(), s["question"])
        except Exception:
            same, out = {}, []
        if same:
            df[key] = df[key].map(lambda x: same.get(x, x))
            stats["log"].insert(0, "resolved aliases: " + ", ".join(f"{a} → {b}" for a, b in list(same.items())[:6]))
        if out:
            df = df[~df[key].isin(out)]
            stats["log"].insert(0, f"dropped {len(out)} out-of-scope: " + ", ".join(out[:8]))
        df, conflicts = clean.consolidate(df, key, titles={src.id: f"{src.title} {src.uri}" for src, _ in s["docs"]})
        df, wiped = clean.shared_people(df, key)
        if wiped:
            stats["log"].insert(0, "blanked people copied across companies (extraction error): " + "; ".join(wiped[:4]))
        stats["log"].insert(0, f"consolidated {n_before} mentions into {len(df)} unique {key} "
                               f"({len(conflicts)} fields where sources disagree)")
        stats["rows_out"] = len(df)
    df["_rid"] = [new_id("rec") for _ in range(len(df))]
    TABLES[rid] = {"raw": raw.drop(columns=[c for c in raw.columns if str(c).startswith("_")], errors="ignore"), "clean": df}
    recs = [Record(id=r["_rid"], run_id=rid, doc_id=str(r.get("_doc_id") or ""),
                   source_ids=list(r.get("_source_ids") or ([r["_source_id"]] if r.get("_source_id") else [])),
                   fields={k: _jsonable(v) for k, v in r.items() if not str(k).startswith("_")},
                   quality_score=float(r["_quality"])) for r in df.to_dict("records")]
    db.insert(*recs)
    db.update_run(rid, stats={k: stats.get(k) for k in ("rows_in", "rows_out", "exact_dupes", "fuzzy_merged", "key",
                                                         "avg_quality", "types", "log")} | {"conflicts": len(conflicts)})
    return ({"table": df, "stats": stats, "raw_rows": rows, "done_docs": sorted(done), "conflicts": conflicts,
             "entity_list": entity_list},
            f"{stats['rows_in']} → {stats['rows_out']} rows; " + "; ".join(stats["log"][:4]))


@node("enricher")
def enricher(s: State):
    rid, df, key = s["run_id"], s["table"], s["stats"].get("key")
    if not key or re.search(r"(^|_)(id|code|no)$", key):  # entities must be names (customer), not order ids
        key = clean.guess_key(df[[c for c in df.columns if not c.startswith("_")]])
    msg = []
    if s["mode"] == "text" and s["docs"]:
        ents = enrich.entities([d.text for _, d in s["docs"]], rid, types={"org", "person", "place", "product"})[:60]
        msg.append(f"{len(ents)} entities")
    roster_ids: list[str] = []
    want = enrich.target_count(s["question"]) if s["mode"] == "text" and not s.get("files") else None
    if want and key and key in df.columns and len(df) < 0.8 * want:
        try:
            extra = enrich.roster(s["question"], df[key].dropna().astype(str).tolist(), want - len(df))
        except Exception as e:
            extra = []
            msg.append(f"could not list more names ({type(e).__name__}: {str(e)[:80]})")
        if extra:  # names only, from model knowledge; every detail is then filled (and marked) by fill_missing
            src = Source(run_id=rid, kind="api", uri="llm://model-knowledge",
                         title="Model knowledge: names only, details filled and marked by AI", reliability=0.3)
            db.insert(src)
            add = pd.DataFrame({key: extra, "_rid": [new_id("rec") for _ in extra], "_source_ids": [[src.id]] * len(extra)})
            df = pd.concat([df, add], ignore_index=True)
            roster_ids = add["_rid"].tolist()
            msg.append(f"asked for {want}, sources named {len(df) - len(extra)}: added {len(extra)} names from model knowledge")
    if (s["mode"] == "text" and s["docs"]) or s.get("entity_list"):
        if key and key in df.columns:
            gap_cols = [c for c in df.columns if not c.startswith("_") and c != key and df[c].isna().any()]
            if gap_cols:
                df, audit = enrich.fill_missing(df, key, gap_cols, context=s["question"], max_rows=60)
                kept = [c for c in gap_cols if enrich.NEVER_FILL.search(c)]
                msg.append(f"LLM filled {len(audit)} missing cells (confidence ≥ 0.85)"
                           + (f"; left to sources only: {', '.join(kept)}" if kept else ""))
                if audit:  # every AI-filled cell is recorded, so the UI can mark it
                    fills = [{**a, "rid": df.at[a["row"], "_rid"]} for a in audit]
                    cur = db.query("SELECT stats FROM runs WHERE id = ?", [rid])[0]["stats"] or {}
                    db.update_run(rid, stats={**cur, "fills": fills})
    if roster_ids:  # store the added rows (after filling) so their evidence tags resolve
        cols = [c for c in df.columns if not c.startswith("_")]
        df["_quality"] = df[cols].notna().mean(axis=1).round(3)
        db.insert(*[Record(id=r["_rid"], run_id=rid, source_ids=list(r["_source_ids"]), quality_score=float(r["_quality"]),
                           fields={k: _jsonable(r[k]) for k in cols}) for r in df[df["_rid"].isin(roster_ids)].to_dict("records")])
    if s["mode"] != "text" or not s["docs"]:  # table mode: entities = distinct key values
        ents = []
        if key and key in df.columns:
            ents = [enrich.Entity(run_id=rid, name=str(k), type="org", mentions=int(n))
                    for k, n in df[key].value_counts().head(60).items()]
        msg.append(f"{len(ents)} distinct {key or 'keys'}")
    if key and key in df.columns and ents:
        ids = enrich.link(df[key].astype(str).tolist(), ents)
        df["_entity_id"] = ids
        msg.append(f"{sum(1 for i in ids if i)} records linked to entities")
    db.insert(*ents)
    TABLES[rid]["clean"] = df
    df.to_parquet(RUNS_DIR / f"{rid}_clean.parquet")
    TABLES[rid]["raw"].astype(str).to_parquet(RUNS_DIR / f"{rid}_raw.parquet")
    return {"table": df, "entities": ents}, "; ".join(msg) or "nothing to enrich"


@node("analyst")
def analyst(s: State):
    rid = s["run_id"]
    df = s["table"]
    sig, prof = analyse.auto(df)
    key = s["stats"].get("key")
    for c in s.get("conflicts", []):
        rid_of = df.loc[df[key] == c["key"], "_rid"].tolist() if key and key in df.columns else []
        sig.append(analyse.Signal(kind="conflict", metric=c["field"], record_ids=rid_of,
                                  detail=f"{c['key']}: sources disagree on {c['field']} {c['values']} → using "
                                         f"{c['chosen']} ({c['rule']})"))
    for x in sig:
        x.run_id = rid
    db.insert(*sig)
    kinds = pd.Series([x.kind for x in sig]).value_counts().to_dict() if sig else {}
    return {"signals": sig, "profile": prof}, f"{len(sig)} signals: {kinds or 'none'}"


@node("critic")
def critic(s: State):
    if s["mode"] == "table":
        return {"loops": 1, "extra_queries": []}, "file analysis: no extra collection needed"
    df = s["table"]
    cols = [c for c in df.columns if not c.startswith("_")]
    fill = {c: f"{df[c].notna().mean():.0%}" for c in cols}
    c = llm.ask(f"TASK: {s['question']}\nSub-questions: {s['plan'].sub_questions}\n"
                f"Data so far: {len(df)} records; field coverage {fill}; "
                f"entities: {df[s['stats'].get('key') or cols[0]].astype(str).tolist()[:40]}\n"
                "Is this enough to answer the task well? If not, list gaps and up to 3 new web search queries.",
                Critique, fast=True)
    want = enrich.target_count(s["question"])
    have_rows = bool(want) and len(df) >= 0.8 * want  # enough entities: more searching only costs minutes
    can_loop = (s["mode"] == "text" and not s.get("files") and s.get("loops", 0) < 1 and c.new_queries
                and not c.enough and not have_rows)
    return ({"loops": s.get("loops", 0) + 1, "extra_queries": c.new_queries[:3] if can_loop else []},
            ("enough evidence" if c.enough else f"gaps: {'; '.join(c.gaps[:3])}") +
            (f" → searching again: {c.new_queries[:3]}" if can_loop else ""))


def _route(s: State) -> str:
    return "collector" if s.get("extra_queries") else "enricher"


@node("reporter")
def reporter(s: State):
    rid, df = s["run_id"], s["table"]
    sig = s["signals"]
    cols = [c for c in df.columns if not c.startswith("_")]
    top = df.sort_values("_quality", ascending=False).head(25) if len(df) else df
    records = [{"id": r["_rid"], **{c: _jsonable(r[c]) for c in cols}} for r in top.to_dict("records")]
    sources = [{"id": src.id, "title": src.title, "uri": src.uri} for src, _ in s.get("docs", [])][:20]
    prompt = (f"TASK: {s['question']}\nCLEANING LOG: {s['stats']['log']}\nPROFILE: {json.dumps(s['profile'], default=str)[:3000]}\n"
              f"SIGNALS (computed by statistics, trust the numbers): {json.dumps([{'id': x.id, 'kind': x.kind, 'detail': x.detail} for x in sig], default=str)[:5000]}\n"
              f"RECORDS (sample): {json.dumps(records, default=str)[:6000]}\nSOURCES: {json.dumps(sources)[:2000]}\n\n"
              "Write an advisory report: a one-line headline, a 3-4 sentence summary, 4-7 insights and 3 recommendations. "
              "Each insight: decision-relevant, quantified, confidence 0-1, severity low|med|high, and evidence_ids taken ONLY "
              "from the ids above (signal ids, record ids or source ids). No claims without evidence.")
    rep = llm.ask(prompt, Report)
    valid = {x.id for x in sig} | {r["id"] for r in records} | {x["id"] for x in sources} | set(df["_rid"])
    ins = []
    for i in rep.insights:
        ev = [e for e in i.evidence_ids if e in valid]
        conf = i.confidence if ev else min(i.confidence, 0.4)  # unsupported claims are down-weighted, not hidden
        ins.append(Insight(run_id=rid, title=i.title, body=i.body, confidence=round(conf, 2), evidence_ids=ev,
                           severity=i.severity if i.severity in ("low", "med", "high") else "med"))
    db.insert(*ins)
    summary = f"# {rep.headline}\n\n{rep.summary}\n\n## Recommendations\n" + "\n".join(f"- {r}" for r in rep.recommendations)
    db.update_run(rid, summary=summary)
    return {}, f"{len(ins)} insights; headline: {rep.headline}"


def build():
    g = StateGraph(State)
    for name, fn in [("planner", planner), ("collector", collector), ("cleaner", cleaner), ("enricher", enricher),
                     ("analyst", analyst), ("critic", critic), ("reporter", reporter)]:
        g.add_node(name, fn)
    g.set_entry_point("planner")
    # critic judges coverage right after cleaning; enrichment (costly LLM gap filling) runs once, at the end
    for a, b in [("planner", "collector"), ("collector", "cleaner"), ("cleaner", "critic"),
                 ("enricher", "analyst"), ("analyst", "reporter")]:
        g.add_edge(a, b)
    g.add_conditional_edges("critic", _route, {"collector": "collector", "enricher": "enricher"})
    g.add_edge("reporter", END)
    return g.compile()


GRAPH = build()


def run(question: str, files: list[str] | None = None, urls: list[str] | None = None, background: bool = True) -> str:
    r = Run(question=question, status="running")
    db.insert(r)
    EVENTS[r.id] = []

    def go():
        try:
            GRAPH.invoke({"run_id": r.id, "question": question, "files": files or [], "urls": urls or []},
                         {"recursion_limit": 30})
            db.update_run(r.id, status="done")
            emit(r.id, "system", "done")
        except Exception as e:
            traceback.print_exc()
            db.update_run(r.id, status="failed")
            emit(r.id, "system", f"failed: {type(e).__name__}: {str(e)[:300]}")

    if background:
        threading.Thread(target=go, daemon=True).start()
    else:
        go()
    return r.id


def table(run_id: str, which: str = "clean") -> pd.DataFrame | None:
    """In-memory table, or the parquet copy after a server restart."""
    if run_id in TABLES and which in TABLES[run_id]:
        return TABLES[run_id][which]
    p = RUNS_DIR / f"{run_id}_{which}.parquet"
    return pd.read_parquet(p) if p.exists() else None
