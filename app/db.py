"""DuckDB storage. Tables are generated from the Pydantic models; lists/dicts are stored as JSON text."""
from __future__ import annotations

import json
import threading
from datetime import datetime
from typing import Any, get_origin

import duckdb
from pydantic import BaseModel

from .config import DB_PATH
from .models import TABLES

_lock = threading.Lock()
_con: duckdb.DuckDBPyConnection | None = None


def _sql_type(ann) -> str:
    if ann in (int,):
        return "BIGINT"
    if ann in (float, float | None):
        return "DOUBLE"
    if ann is datetime:
        return "TIMESTAMP"
    if get_origin(ann) in (list, dict) or ann in (list, dict):
        return "JSON"
    return "VARCHAR"


def con() -> duckdb.DuckDBPyConnection:
    global _con
    if _con is None:
        _con = duckdb.connect(str(DB_PATH))
        for table, model in TABLES.items():
            cols = ", ".join(f'"{n}" {_sql_type(f.annotation)}' for n, f in model.model_fields.items())
            _con.execute(f'CREATE TABLE IF NOT EXISTS {table} ({cols}, PRIMARY KEY (id))')
    return _con


def _table_of(m: BaseModel) -> str:
    for t, cls in TABLES.items():
        if isinstance(m, cls):
            return t
    raise TypeError(f"no table for {type(m).__name__}")


def _row(m: BaseModel) -> list[Any]:
    out = []
    for n in type(m).model_fields:
        v = getattr(m, n)
        out.append(json.dumps(v, default=str) if isinstance(v, (list, dict)) else v)
    return out


def insert(*items: BaseModel) -> None:
    """Upsert one or more models (same or mixed types)."""
    if not items:
        return
    with _lock:
        c = con().cursor()
        for m in items:
            t = _table_of(m)
            names = list(type(m).model_fields)
            ph = ", ".join("?" * len(names))
            c.execute(f'INSERT OR REPLACE INTO {t} ({", ".join(chr(34)+n+chr(34) for n in names)}) VALUES ({ph})', _row(m))


def query(sql: str, params: list | None = None) -> list[dict]:
    with _lock:
        c = con().cursor()
        rel = c.execute(sql, params or [])
        cols = [d[0] for d in rel.description]
        rows = [dict(zip(cols, r)) for r in rel.fetchall()]
    for r in rows:  # decode JSON columns
        for k, v in r.items():
            if isinstance(v, str) and v[:1] in "[{":
                try:
                    r[k] = json.loads(v)
                except ValueError:
                    pass
    return rows


def by_run(table: str, run_id: str, order: str = "") -> list[dict]:
    if table not in TABLES:
        raise ValueError(table)
    return query(f"SELECT * FROM {table} WHERE run_id = ? {('ORDER BY ' + order) if order else ''}", [run_id])


def update_run(run_id: str, **fields) -> None:
    sets = ", ".join(f"{k} = ?" for k in fields)
    vals = [json.dumps(v, default=str) if isinstance(v, (dict, list)) else v for v in fields.values()]
    with _lock:
        con().cursor().execute(f"UPDATE runs SET {sets} WHERE id = ?", [*vals, run_id])
