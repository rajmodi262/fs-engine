"""HTTP API (BLUEPRINT §5) + static front-end. Run:  python -m uvicorn app.main:app --port 8000"""
from __future__ import annotations

import asyncio
import io
import json
import re
import uuid
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import analyse, config, db, graph, llm, rag

app = FastAPI(title="fs-engine", version="0.1")
WEB = config.ROOT / "web"
MAX_UPLOAD = 50 * 1024 * 1024
UPLOAD_EXT = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".parquet", ".pdf", ".txt", ".md", ".html", ".htm"}  # same list as web/index.html accept=


class RunIn(BaseModel):
    question: str
    files: list[str] = []   # paths returned by /upload
    urls: list[str] = []


class AskIn(BaseModel):
    question: str


def _run_or_404(run_id: str) -> dict:
    r = db.query("SELECT * FROM runs WHERE id = ?", [run_id])
    if not r:
        raise HTTPException(404, "run not found")
    return r[0]


@app.get("/api/health")
def health():
    ollama = True
    try:
        llm._ollama.models.list()
    except Exception:
        ollama = False
    return {"provider": "openrouter" if config.OPENROUTER else "groq", "groq": bool(config.GROQ_KEY) and not config.OFFLINE, "ollama": ollama, "offline": config.OFFLINE,
            "models": {"main": config.GROQ_MODEL, "pool": config.GROQ_POOL, "local": config.OLLAMA_MODEL},
            "usage": llm.usage}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(file.filename or "upload").name)[:120]  # no path traversal
    if Path(name).suffix.lower() not in UPLOAD_EXT:
        raise HTTPException(415, f"unsupported file type; use one of {', '.join(sorted(UPLOAD_EXT))}")
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file larger than 50 MB")
    dest = config.UPLOADS / f"{uuid.uuid4().hex[:6]}_{name}"  # same filename twice must not overwrite
    dest.write_bytes(data)
    return {"path": str(dest), "name": dest.name, "bytes": len(data)}


@app.post("/api/runs")
def start_run(body: RunIn):
    if not body.question.strip():
        raise HTTPException(422, "question is empty")
    files = []
    for f in body.files:  # only files that came through /upload (or the demo folder)
        p = Path(f).resolve()
        if not (p.is_file() and (config.UPLOADS.resolve() in p.parents or config.DEMO.resolve() in p.parents)):
            raise HTTPException(400, f"unknown file: {f}")
        files.append(str(p))
    urls = [u for u in body.urls if re.match(r"^https?://", u)]
    rid = graph.run(body.question.strip(), files, urls)
    return {"run_id": rid}


@app.get("/api/runs")
def list_runs(limit: int = 20):
    return db.query("SELECT id, question, archetype, status, started_at FROM runs ORDER BY started_at DESC LIMIT ?",
                    [min(limit, 100)])


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    r = _run_or_404(run_id)
    counts = {t: db.query(f"SELECT count(*) n FROM {t} WHERE run_id = ?", [run_id])[0]["n"]
              for t in ("agent_steps", "sources", "records", "entities", "signals", "insights")}
    return {**r, "counts": counts, "indexing": graph.INDEXING.get(run_id, "none")}


@app.get("/api/runs/{run_id}/stream")
async def stream(run_id: str):
    """Server-Sent Events: every agent step as it happens, then an 'end' event."""
    _run_or_404(run_id)

    async def gen():
        sent = 0
        if run_id not in graph.EVENTS:  # finished before a restart: replay from DB
            graph.EVENTS[run_id] = db.query("SELECT * FROM agent_steps WHERE run_id = ? ORDER BY \"at\"", [run_id])
        idle = 0
        while True:
            evs = graph.EVENTS.get(run_id, [])
            while sent < len(evs):
                yield f"event: step\ndata: {json.dumps(evs[sent], default=str)}\n\n"
                sent += 1
                idle = 0
            status = db.query("SELECT status FROM runs WHERE id = ?", [run_id])[0]["status"]
            if status in ("done", "failed") and sent >= len(graph.EVENTS.get(run_id, [])):
                yield f"event: end\ndata: {json.dumps({'status': status})}\n\n"
                return
            idle += 1
            if idle % 50 == 0:
                yield ": keep-alive\n\n"
            await asyncio.sleep(0.25)

    return StreamingResponse(gen(), media_type="text/event-stream; charset=utf-8",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/runs/{run_id}/steps")
def steps(run_id: str):
    return db.query("SELECT * FROM agent_steps WHERE run_id = ? ORDER BY \"at\"", [run_id])


@app.get("/api/runs/{run_id}/table")
def table(run_id: str, which: str = "clean", limit: int = 500, offset: int = 0, q: str = ""):
    """Cleaned (or raw, for the before/after view) table, paged and optionally filtered by text."""
    if which not in ("clean", "raw"):
        raise HTTPException(422, "which must be clean or raw")
    df = graph.table(run_id, which)
    if df is None:
        return {"columns": [], "rows": [], "total": 0}
    if q:
        mask = df.astype(str).apply(lambda c: c.str.contains(q, case=False, regex=False)).any(axis=1)
        df = df[mask]
    page = df.iloc[offset: offset + min(limit, 2000)]
    return {"columns": [str(c) for c in df.columns], "total": len(df),
            "rows": json.loads(page.to_json(orient="records", date_format="iso"))}


for _t in ("records", "signals", "insights", "entities", "sources"):
    def _make(t):
        def handler(run_id: str):
            return db.by_run(t, run_id)
        handler.__name__ = f"get_{t}"
        return handler
    app.get(f"/api/runs/{{run_id}}/{_t}")(_make(_t))


@app.get("/api/runs/{run_id}/charts")
def run_charts(run_id: str):
    df = graph.table(run_id)
    return [] if df is None else analyse.charts(df, db.by_run("signals", run_id))


@app.get("/api/evidence/{item_id}")
def evidence(item_id: str):
    """Resolve any id an insight cites (sig_, rec_, src_, doc_, ent_) to the underlying object."""
    table = {"sig": "signals", "rec": "records", "src": "sources", "doc": "raw_documents", "ent": "entities"}.get(item_id[:3])
    if not table:
        raise HTTPException(404, "unknown id type")
    r = db.query(f"SELECT * FROM {table} WHERE id = ?", [item_id])
    if not r:
        raise HTTPException(404, "not found")
    out = r[0]
    if table == "raw_documents":
        out["text"] = out["text"][:5000]
    return {"type": table, **out}


@app.post("/api/runs/{run_id}/ask")
def ask(run_id: str, body: AskIn):
    """Follow-up question: SQL over the cleaned table for file runs, cited retrieval for research runs."""
    _run_or_404(run_id)
    # documents (web pages or uploaded PDFs/markdown) were stored for this run → cited retrieval
    has_docs = db.query("SELECT count(*) n FROM raw_documents d JOIN sources s ON d.source_id = s.id WHERE s.run_id = ?",
                        [run_id])[0]["n"] > 0
    df = graph.table(run_id)
    if has_docs:
        return {"mode": "documents", **rag.answer_docs(run_id, body.question)}
    if df is not None:
        return {"mode": "table", **rag.answer_table(df, body.question)}
    raise HTTPException(409, "run has no data yet")


@app.get("/api/runs/{run_id}/export")
def export(run_id: str, fmt: str = "csv"):
    r = _run_or_404(run_id)
    df = graph.table(run_id)
    clean_cols = [c for c in df.columns if not c.startswith("_")] if df is not None else []
    if fmt == "csv":
        buf = io.StringIO()
        (df[clean_cols] if df is not None else pd.DataFrame()).to_csv(buf, index=False)
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{run_id}.csv"'})
    if fmt == "json":
        payload = {"run": r, "insights": db.by_run("insights", run_id), "signals": db.by_run("signals", run_id),
                   "records": json.loads(df[clean_cols].to_json(orient="records", date_format="iso")) if df is not None else []}
        return Response(json.dumps(payload, default=str, indent=2), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{run_id}.json"'})
    if fmt == "md":
        ins = db.by_run("insights", run_id)
        srcs = {s["id"]: s for s in db.by_run("sources", run_id)}
        lines = [r["summary"] or f"# {r['question']}", "", "## Insights"]
        for i in sorted(ins, key=lambda x: {"high": 0, "med": 1, "low": 2}[x["severity"]]):
            cites = [f"[{srcs[e]['title'] or srcs[e]['uri']}]({srcs[e]['uri']})" for e in i["evidence_ids"] if e in srcs]
            lines += [f"### {i['title']}  ·  {i['severity']} · confidence {i['confidence']:.0%}", i["body"],
                      ("Sources: " + ", ".join(cites)) if cites else f"Evidence: {', '.join(i['evidence_ids'])}", ""]
        lines += ["## Sources"] + [f"- [{s['title'] or s['uri']}]({s['uri']})" for s in srcs.values()]
        return Response("\n".join(lines), media_type="text/markdown",
                        headers={"Content-Disposition": f'attachment; filename="{run_id}.md"'})
    raise HTTPException(422, "fmt must be csv, json or md")


@app.get("/api/demo")
def demo_files():
    return [{"name": p.relative_to(config.DEMO).as_posix(), "path": str(p)} for p in sorted(config.DEMO.rglob("*"))
            if p.is_file() and "answer" not in p.name]


# Front-end (Phase 2). Until it exists, a minimal page proves the server is up.
if WEB.exists() and (WEB / "index.html").exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
else:
    @app.get("/", response_class=HTMLResponse)
    def root():
        return "<pre>fs-engine API is running. Docs: <a href='/docs'>/docs</a>. Front-end arrives in Phase 2.</pre>"
