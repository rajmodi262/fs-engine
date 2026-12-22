"""Known-good check for every module. Run before the drive (and after any change):
    python scripts/selfcheck.py            # fast: everything except the full offline agent run
    python scripts/selfcheck.py --offline  # also proves the whole agent works with NO internet (slow: local LLM)
Uses a throwaway database, so real runs are untouched."""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["FS_DB"] = str(ROOT / "data" / "selfcheck.duckdb")
sys.path.insert(0, str(ROOT))
for f in ROOT.joinpath("data").glob("selfcheck.duckdb*"):
    f.unlink()

import app  # noqa: E402,F401  (utf-8 console)
from app import acquire, analyse, clean, config, db, graph, llm, rag  # noqa: E402
from app.models import Run  # noqa: E402

results = []


def check(name):
    def deco(fn):
        t = time.perf_counter()
        try:
            note = fn() or ""
            results.append((True, name, note, time.perf_counter() - t))
        except Exception as e:
            results.append((False, name, f"{type(e).__name__}: {e}"[:300], time.perf_counter() - t))
        ok, _, msg, dt = results[-1]
        print(f"{'PASS' if ok else 'FAIL'}  {name:<34} {dt:6.1f}s  {msg}")
        return fn
    return deco


if not (ROOT / "data/demo/sales_messy.csv").exists():
    import runpy
    runpy.run_path(str(ROOT / "scripts/make_demo.py"))
KEY = json.loads((ROOT / "data/demo/sales_answer_key.json").read_text())


@check("number parsing")
def _():
    cases = {"₹1,200": 1200, "$3.4k": 3400, "1.2 Cr": 1.2e7, "5 lakh": 5e5, "(300)": -300, "US$280 million": 2.8e8,
             "INR 450 crore": 4.5e9, "12%": 12, "abc": None}
    bad = {k: clean.parse_number(k) for k, v in cases.items() if clean.parse_number(k) != v}
    assert not bad, bad


@check("fuzzy merge guards")
def _():
    g = clean.fuzzy_groups(["Cold Brew 250ml", "Cold Brew 500ml", "Bengaluru", "Bengaluru", "Bangaluru",
                            "Zepto", "ZEPTO", "Zepto Private Limited", "State Bank of India", "Bank"], 88)
    assert g["Cold Brew 250ml"] != g["Cold Brew 500ml"], "sizes merged"
    assert g["Bangaluru"] == "Bengaluru" and g["Zepto Private Limited"] == "Zepto" and g["Bank"] == "Bank", g


@check("clean demo file vs answer key")
def _():
    df, st = clean.clean(acquire.read_table(ROOT / "data/demo/sales_messy.csv"))
    assert st["exact_dupes"] == KEY["exact_duplicates"], st["exact_dupes"]
    assert df["customer_name"].nunique() == KEY["true_customers"], sorted(df["customer_name"].unique())
    assert st["types"]["order_date"] == "date" and st["types"]["amount"] == "number"
    return f"{st['rows_in']}→{st['rows_out']} rows, {df['customer_name'].nunique()} customers"


@check("anomalies vs planted answers")
def _():
    df, _ = clean.clean(acquire.read_table(ROOT / "data/demo/sales_messy.csv"))
    df["_rid"] = df["order_id"]
    sig, _ = analyse.auto(df)
    found = {r for s in sig if s.kind == "anomaly" for r in s.record_ids}
    missed = set(KEY["planted_anomaly_order_ids"]) - found
    assert not missed, f"missed {missed}"
    return f"4/4 planted found, {len(found) - 4} extra flagged"


@check("company list: cities, count signals, charts")
def _():
    df, _ = clean.clean(acquire.read_table(ROOT / "data/demo/companies_messy.json"), key="company")
    cities = set(df["hq_city"].dropna())
    assert cities <= {"Bengaluru", "Gurugram", "Noida", "Delhi", "Mumbai", "Chennai"}, cities
    sig, _ = analyse.auto(df)
    assert any(s.kind == "ranking" and "hq_city" in s.metric for s in sig), [s.metric for s in sig]
    ch = analyse.charts(df, [])
    assert ch and all(c["kind"] == "bar" and c["xlabel"] not in ("company", "website") for c in ch), ch
    return f"{len(cities)} clean cities, {len(sig)} signals, {len(ch)} charts"


@check("source conflicts never invent a number")
def _():
    import pandas as pd
    df = pd.DataFrame({"company": ["Kestrel Foods"] * 2, "growth": [17.1, 12.0], "_source_id": ["s1", "s2"]})
    out, cf = clean.consolidate(df, "company", titles={"s1": "kestrel_foods_fy25.md", "s2": "market_note.md"})
    assert out.growth[0] == 17.1 and cf and cf[0]["rule"] == "the company's own document", (out, cf)
    out, _ = clean.consolidate(pd.DataFrame({"company": ["A"] * 4, "x": [10.0, 11.0, 30.0, 12.0], "_source_id": list("abcd")}), "company")
    assert out.x[0] in (11.0, 12.0), out  # a stated value, not the 11.5 average
    return "own document wins; otherwise a stated value"


@check("founders copied across companies are blanked")
def _():
    import pandas as pd
    df = pd.DataFrame({"name": ["Zerodha", "CRED", "MobiKwik", "Groww", "Acko"],
                       "founders": ["R Bhargava", "R Bhargava", "R Bhargava", "Lalit Keshre", None]})
    out, wiped = clean.shared_people(df, "name")
    assert out.founders.tolist()[:4] == [None, None, None, "Lalit Keshre"] and len(wiped) == 1, (out, wiped)
    return "3-company copy blanked, unique founder kept"


@check("target count in a question")
def _():
    from app import enrich
    assert enrich.target_count("Build a dataset of 40 Indian fintech startups") == 40
    assert enrich.target_count("EV makers in 2024 and 2025") is None  # years are not counts
    return "40 found, years ignored"


@check("AI never fills people or money")
def _():
    from app import enrich
    blocked = [c for c in ["founders", "total_funding_usd_m", "ceo", "revenue_inr_cr"] if not enrich.NEVER_FILL.search(c)]
    allowed = [c for c in ["hq_city", "sector", "founded_year", "website"] if enrich.NEVER_FILL.search(c)]
    assert not blocked and not allowed, (blocked, allowed)
    return "people/money: sources only"


@check("database round-trip")
def _():
    r = Run(question="selfcheck")
    db.insert(r)
    db.update_run(r.id, status="done")
    assert db.query("SELECT status FROM runs WHERE id=?", [r.id])[0]["status"] == "done"


@check("LLM structured output (cloud)")
def _():
    from pydantic import BaseModel

    class C(BaseModel):
        city: str
    out = llm.ask("Capital of France?", C)
    assert out.city.lower() == "paris", out
    return llm.usage["last_backend"]


@check("LLM offline fallback (Ollama)")
def _():
    from pydantic import BaseModel

    class C(BaseModel):
        city: str
    config.OFFLINE = True
    try:
        out = llm.ask("Capital of Japan?", C, fast=True)
    finally:
        config.OFFLINE = False
    assert "tokyo" in out.city.lower(), out
    return llm.usage["last_backend"]


@check("local embeddings")
def _():
    assert len(llm.embed(["hello"])[0]) > 100


@check("web fetch + cache replay offline")
def _():
    acquire.wikipedia("Zepto (company)")  # online once (or cached already)
    config.OFFLINE = True
    try:
        _, d = acquire.wikipedia("Zepto (company)")
    finally:
        config.OFFLINE = False
    assert len(d.text) > 2000
    return f"{len(d.text)} chars from cache"


@check("table Q&A: answers + read-only guard")
def _():
    df, _ = clean.clean(acquire.read_table(ROOT / "data/demo/sales_messy.csv"))
    df["_rid"] = df["order_id"]
    a = rag.answer_table(df, "How many orders are there in total?")
    assert any(str(len(df)) in json.dumps(r, default=str) for r in a["rows"]), a
    assert rag.answer_table(df, "drop table t")["answer"] == rag.READ_ONLY
    return a["sql"][:60]


@check("full agent run (file mode)")
def _():
    rid = graph.run("Analyse this sales data and advise management.", files=[str(ROOT / "data/demo/sales_messy.csv")],
                    background=False)
    r = db.query("SELECT status FROM runs WHERE id=?", [rid])[0]
    ins = db.by_run("insights", rid)
    assert r["status"] == "done", graph.EVENTS[rid][-1]
    assert len(ins) >= 3 and all(i["evidence_ids"] for i in ins), "insights without evidence"
    return f"{len(ins)} insights, all with evidence"


if "--offline" in sys.argv:
    @check("full agent run OFFLINE (no internet)")
    def _():
        config.OFFLINE = True
        try:
            rid = graph.run("Analyse this sales data and advise management.",
                            files=[str(ROOT / "data/demo/sales_messy.csv")], background=False)
        finally:
            config.OFFLINE = False
        assert db.query("SELECT status FROM runs WHERE id=?", [rid])[0]["status"] == "done", graph.EVENTS[rid][-1]
        return f"{len(db.by_run('insights', rid))} insights via {llm.usage['last_backend']}"

failed = [r for r in results if not r[0]]
print(f"\n{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
