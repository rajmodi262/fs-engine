"""Two ways to ask follow-up questions about a run:
- documents → retrieval (Chroma + local embeddings) with numbered citations
- tables    → natural language to SQL, executed read-only by DuckDB on the cleaned table"""
from __future__ import annotations

import re

import chromadb
import duckdb
import pandas as pd
from pydantic import BaseModel

from . import config, llm
from .models import RawDocument, Source

_client = None


def client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(config.CHROMA_PATH))
    return _client


def chunk(text: str, size: int = 1400, overlap: int = 200) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 2 <= size:
            cur = f"{cur}\n\n{p}" if cur else p
            continue
        if cur:
            out.append(cur)
        while len(p) > size:  # very long paragraph: hard split with overlap
            out.append(p[:size])
            p = p[size - overlap:]
        cur = (out[-1][-overlap:] + "\n\n" + p) if out else p
    if cur:
        out.append(cur)
    return out


def index(run_id: str, docs: list[tuple[Source, RawDocument]]) -> int:
    col = client().get_or_create_collection(f"run_{run_id}", metadata={"hnsw:space": "cosine"})
    ids, texts, metas = [], [], []
    for src, doc in docs:
        for i, c in enumerate(chunk(doc.text)):
            ids.append(f"{doc.id}:{i}")
            texts.append(c)
            metas.append({"doc_id": doc.id, "source_id": src.id, "title": src.title[:200], "uri": src.uri})
    for s in range(0, len(ids), 32):  # nomic-embed wants a task prefix
        emb = llm.embed(["search_document: " + t for t in texts[s:s + 32]])
        col.upsert(ids=ids[s:s + 32], documents=texts[s:s + 32], metadatas=metas[s:s + 32], embeddings=emb)
    return len(ids)


def retrieve(run_id: str, q: str, k: int = 6) -> list[dict]:
    try:
        col = client().get_collection(f"run_{run_id}")
    except Exception:
        return []
    r = col.query(query_embeddings=llm.embed(["search_query: " + q]), n_results=k)
    return [{"text": d, **m, "score": round(1 - dist, 3)}
            for d, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


def answer_docs(run_id: str, q: str) -> dict:
    hits = retrieve(run_id, q)
    if not hits:
        return {"answer": "No indexed documents for this run.", "citations": []}
    ctx = "\n\n".join(f"[{i + 1}] ({h['title']}) {h['text']}" for i, h in enumerate(hits))
    ans = llm.ask(f"Answer using ONLY the numbered sources. Cite like [1][3]. If they do not contain the answer, say so. "
                  "If sources give different figures for the same thing, give each figure with its source and say "
                  "which is primary (a company's own report beats an estimate).\n\n"
                  f"SOURCES:\n{ctx}\n\nQUESTION: {q}")
    ans = re.sub(r"【(\d+)】", r"[\1]", ans)  # some models cite with full-width brackets
    used = {int(n) for n in re.findall(r"\[(\d+)\]", ans) if 0 < int(n) <= len(hits)}
    return {"answer": ans, "citations": [{"n": i + 1, "source_id": h["source_id"], "title": h["title"], "uri": h["uri"],
                                          "snippet": h["text"][:300]} for i, h in enumerate(hits) if i + 1 in used]}


class _SQL(BaseModel):
    sql: str = ""
    explanation: str = ""


READ_ONLY = "This is read-only analysis: I can answer questions about the data, but not change or delete it."
_WRITE_INTENT = re.compile(r"(?i)\b(drop|delete|remove|update|insert|alter|truncate|modify|overwrite|erase)\b")


def _safe_select(sql: str) -> str:
    s = sql.strip().rstrip(";")
    if ";" in s or not re.match(r"(?is)^\s*(select|with)\b", s):
        raise ValueError("only a single SELECT query is allowed")
    if not re.search(r"(?i)\bfrom\s+t\b", s):  # must read the data, not echo text like SELECT 'table dropped'
        raise ValueError("query must read from table t")
    return s


def answer_table(df: pd.DataFrame, q: str) -> dict:
    """NL → DuckDB SQL over table `t`. Isolated in-memory connection with file access disabled."""
    if _WRITE_INTENT.search(q):
        return {"answer": READ_ONLY, "sql": "", "rows": []}
    cols = [c for c in df.columns if not c.startswith("_") or c == "_rid"]
    schema = ", ".join(f"{c} ({df[c].dtype}" + (f", {df[c].min():%Y-%m-%d} to {df[c].max():%Y-%m-%d}"
                       if pd.api.types.is_datetime64_any_dtype(df[c]) and df[c].notna().any() else "") + ")" for c in cols)
    sample = df[cols].head(3).to_dict("records")
    db = duckdb.connect(":memory:")
    db.register("t", df[cols])
    db.execute("SET enable_external_access = false")
    err, sql = "", ""
    for _ in range(2):
        g = llm.ask(f"DuckDB table `t` columns: {schema}\nSample rows: {sample}\n"
                    f"{('Previous SQL failed: ' + err) if err else ''}\nWrite ONE DuckDB SELECT answering: {q}\n"
                    "Return the smallest result that answers it (aggregate for totals/rankings; include _rid only when listing "
                    "individual rows). LIMIT 50. Relative periods ('last 3 months') are relative to the LATEST date in "
                    "the data, never CURRENT_DATE. If it cannot be answered from t, return sql as an empty string.", _SQL)
        if not g.sql.strip():
            return {"answer": "That question cannot be answered from this table's columns.", "sql": "", "rows": []}
        try:
            sql = _safe_select(g.sql)
            res = db.execute(sql).fetchdf()
            break
        except Exception as e:
            err = f"{sql or g.sql} -> {e}"[:500]
    else:
        return {"answer": f"Could not build a valid query ({err}).", "sql": sql, "rows": []}
    rows = res.head(50).to_dict("records")
    summary = llm.ask(f"Question: {q}\nSQL result ({len(res)} rows): {rows[:20]}\nAnswer in 1-3 sentences with the numbers. "
                      "Do not add currency symbols or units that are not in the column names or data.", fast=True,
                      system="You report the result of a read-only SELECT. Never claim data was changed.")
    return {"answer": summary, "sql": sql, "rows": rows}
