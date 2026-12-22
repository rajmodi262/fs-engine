"""Run a demo task through the live server and score it against the answer key.

    python scripts/dryrun.py companies     # enrichment: duplicates, spellings, AI fills vs truth
    python scripts/dryrun.py docs          # document Q&A: each question vs the expected answer
    python scripts/dryrun.py "any question" [file ...]   # free task, timing + headline only

Needs the server on :8000 (preview "fs-engine" or `python -m uvicorn app.main:app --app-dir fs-engine`).
"""
import json, re, sys, time
from pathlib import Path
import httpx
sys.stdout.reconfigure(encoding="utf-8")

API = "http://localhost:8000/api"
DEMO = Path(__file__).resolve().parents[1] / "data" / "demo"
TASKS = {
    "companies": ("Clean this company list, merge duplicates, fill the missing HQ cities, founded years and sectors, "
                  "and show how the companies spread by sector and city.", ["companies_messy.json"]),
    "docs": ("Compare Kestrel Foods and Tarangini Textiles on growth, margins and risks, and say which one looks healthier.",
             [f"docs/{p.name}" for p in sorted((DEMO / "docs").glob("*"))]),
}
c = httpx.Client(timeout=180)


def run(question, files):
    t = time.time()
    rid = c.post(f"{API}/runs", json={"question": question, "files": [str(DEMO / f) for f in files]}).json()["run_id"]
    while True:
        try:
            r = c.get(f"{API}/runs/{rid}").json()
        except httpx.TransportError:  # one dropped poll while the server is busy is not a failure
            time.sleep(3)
            continue
        if r["status"] != "running":
            break
        time.sleep(2)
    print(f"{rid}: {r['status']} in {time.time() - t:.0f} s (open http://localhost:8000/#{rid})")
    for s in c.get(f"{API}/runs/{rid}/steps").json():
        if s.get("duration_ms"):
            print(f"  {s['node']:<10} {s['duration_ms'] / 1000:6.1f} s  {s['message'][:110]}")
    for i in c.get(f"{API}/runs/{rid}/insights").json():
        print(f"  [{i['severity']:<4}] {i['title']}  ({len(i.get('evidence_ids', []))} evidence)")
    return rid, r


def score_companies(rid):
    key = json.loads((DEMO / "companies_answer_key.json").read_text(encoding="utf-8"))
    t = c.get(f"{API}/runs/{rid}/table", params={"limit": 2000}).json()
    rows, cols = t["rows"], t["columns"]
    rows = [dict(zip(cols, r)) if isinstance(r, list) else r for r in rows]
    name_col = next((k for k in cols if "company" in k.lower()), cols[0])
    print(f"\nrows after cleaning: {len(rows)} (truth: {key['true_companies']}; one duplicate planted)")
    names = [str(r[name_col]) for r in rows]
    print("Swiggy duplicate merged:", sum("swiggy" in n.lower() for n in names) == 1)
    print("Grofers shown as Blinkit:", any("blinkit" in n.lower() for n in names))
    cities = sorted({str(r.get("hq_city")) for r in rows})
    print("distinct HQ cities:", cities)
    right = wrong = empty = 0
    for b in key["blank_cells"]:
        row = next((r for r in rows if b["company"].lower() in str(r[name_col]).lower()), None)
        got = row.get(b["field"]) if row else None
        if got in (None, "", "None", "nan"):
            empty += 1; verdict = "left empty"
        elif re.sub(r"\D", "", str(got))[:4] == str(b["true_value"]) or str(got).strip().lower() == str(b["true_value"]).lower():
            right += 1; verdict = "right"
        else:
            wrong += 1; verdict = f"WRONG (truth {b['true_value']})"
        print(f"  {b['company']:<12} {b['field']:<8} → {got!s:<18} {verdict}")
    print(f"AI fills: {right} right, {wrong} wrong, {empty} left empty out of {len(key['blank_cells'])}")


def score_docs(rid):
    key = json.loads((DEMO / "docs_answer_key.json").read_text(encoding="utf-8"))
    for q in key["questions"]:
        a = c.post(f"{API}/runs/{rid}/ask", json={"question": q["q"]}).json()
        print(f"\nQ: {q['q']}\n   expected: {q['a']}\n   got:      {str(a.get('answer'))[:300]}")
        if q.get("trap"):
            print(f"   check:    {q['trap']}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "companies"
    question, files = TASKS.get(which, (which, sys.argv[2:]))
    rid, r = run(question, files)
    if r["status"] == "done" and which == "companies":
        score_companies(rid)
    if r["status"] == "done" and which == "docs":
        score_docs(rid)
