"""Turn messy tables into clean ones, and keep a log of every fix (shown as before/after in the UI)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

NULLS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "nil", "unknown", "#n/a"}
MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9,
        "l": 1e5, "lac": 1e5, "lakh": 1e5, "lakhs": 1e5, "cr": 1e7, "crore": 1e7, "crores": 1e7}
_NUM = re.compile(r"^\(?([-+]?\d[\d,]*\.?\d*)\)?\s*([a-z]+)?$")
LEGAL = re.compile(r"\b(private|pvt|limited|ltd|inc|llp|llc|corp|corporation|co|company|plc|gmbh)\b\.?", re.I)


def snake(name: str) -> str:
    name = str(name)
    lead = "_" if name.startswith("_") else ""  # internal columns (_source_id, _rid) keep their prefix
    s = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    return lead + (s or "col")


def parse_number(v) -> float | None:
    """'₹1,200' '$3.4k' '1.2 Cr' '5 lakh' '12%' '(300)' → float."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (int, float, np.number)):
        return float(v)
    s = str(v).strip().lower()
    neg = s.startswith("(") and s.endswith(")")
    s = re.sub(r"[₹$€£¥%]", "", s).strip()
    s = re.sub(r"^(?:usd|us|inr|rs\.?)\s*(?=[\d(])", "", s)  # 'us$280m' → '280m'
    s = re.sub(r"\s*\((?!\d).*\)$", "", s)  # trailing note: '100 million (Zomato)' → '100 million'
    s = re.sub(r"(usd|inr)", "", s).strip()
    m = _NUM.match(s.replace(" ", ""))  # '1.2 cr' → '1.2cr'
    if not m:
        return None
    num, unit = m.groups()
    try:
        x = float(num.replace(",", ""))
    except ValueError:
        return None
    if unit:
        if unit not in MULT:
            return None
        x *= MULT[unit]
    return -x if neg else x


def norm_key(s: str) -> str:
    s = LEGAL.sub(" ", str(s).lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _display_rank(v: str, freq: int):
    # Prefer properly cased, then shortest without legal suffix ('Zepto' over 'ZEPTO Pvt Ltd'), then most frequent.
    cased = not (v.islower() or v.isupper())
    return (not cased, len(LEGAL.sub("", v).strip()), len(v), -freq, v)


def fuzzy_groups(values: list[str], threshold: int = 90) -> dict[str, str]:
    """Map each value to one canonical spelling. Values whose numbers differ ('250ml' vs '500ml') never merge."""
    freq = pd.Series(values).dropna().astype(str).value_counts()
    uniq = list(freq.index)
    if len(uniq) < 2 or len(uniq) > 6000:  # shortcut: O(n²) matrix, skip above 6k unique values
        return {u: u for u in uniq}
    keys = [norm_key(u) for u in uniq]
    digits = [re.findall(r"\d+", k) for k in keys]
    toks = [k.split() for k in keys]
    sim = process.cdist(keys, keys, scorer=fuzz.ratio, score_cutoff=threshold, workers=-1)
    pairs = {(i, j) for i, j in zip(*np.nonzero(sim)) if i < j}
    if len(uniq) <= 1500:  # word-subset pass: 'tata consumer' ⊂ 'tata consumer products'
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                a, b = sorted((toks[i], toks[j]), key=len)
                if len(a) >= 2 and a and b and a[0] == b[0] and set(a) <= set(b):
                    pairs.add((i, j))
    parent = list(range(len(uniq)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        if digits[i] == digits[j]:
            parent[find(j)] = find(i)
    groups: dict[int, list[str]] = {}
    for i, u in enumerate(uniq):
        groups.setdefault(find(i), []).append(u)
    canon = {r: min(g, key=lambda v: _display_rank(v, int(freq[v]))) for r, g in groups.items()}
    return {u: canon[find(i)] for i, u in enumerate(uniq)}


def guess_key(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if re.search(r"(^|_)(name|company|customer|client|vendor|product|title|org)", c):
            return c
    text = [c for c in df.columns if df[c].dtype in (object, "string") and not re.search(r"(^|_)(id|code|no)$", c)]
    return max(text, key=lambda c: df[c].nunique(), default=None)


PEOPLE = re.compile(r"(?i)founder|ceo|person|director|owner|chair|promoter")


def shared_people(df: pd.DataFrame, key: str, max_share: int = 2) -> tuple[pd.DataFrame, list[str]]:
    """The same founders on 3+ different companies is an extraction error (values copied between rows): blank them."""
    wiped = []
    for c in [c for c in df.columns if PEOPLE.search(c) and c != key]:
        n = df.dropna(subset=[c]).groupby(df[c].astype(str))[key].nunique()
        for v in n[n > max_share].index:
            df.loc[df[c].astype(str) == v, c] = None
            wiped.append(f"{c}={v} ({n[v]} companies)")
    return df, wiped


def consolidate(df: pd.DataFrame, key: str, src_col: str = "_source_id",
                titles: dict[str, str] | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Research mode: many sources describe the same entity. Collapse to ONE row per key:
    each field takes the value most sources agree on; numbers that disagree take the entity's own document
    (its title names the entity), else the stated value nearest the median, never an average nobody stated.
    Every disagreement is returned as a conflict so the user sees where sources contradict each other."""
    fields = [c for c in df.columns if c != key and not c.startswith("_")]
    rows, conflicts = [], []
    for k, g in df.groupby(key, sort=False):
        row = {key: k, "_n_sources": int(g[src_col].nunique()) if src_col in g else len(g),
               "_source_ids": sorted(set(g[src_col].dropna())) if src_col in g else []}
        for c in fields:
            vals = g[c].dropna()
            if vals.empty:
                row[c] = None
                continue
            counts = vals.astype(str).value_counts()
            if pd.api.types.is_numeric_dtype(g[c]) and vals.nunique() > 1:
                word = str(k).lower().split()[0] if str(k).split() else ""
                own = (g.loc[vals.index, src_col].map(lambda x: word in str((titles or {}).get(x, "")).lower())
                       if titles and word and src_col in g else pd.Series(False, index=vals.index))
                if own.any():
                    row[c], rule = float(vals[own].iloc[0]), "the company's own document"
                else:
                    row[c], rule = float(vals.iloc[int((vals - vals.median()).abs().argmin())]), "stated value nearest the median"
                spread = (vals.max() - vals.min()) / abs(vals.median()) if vals.median() else 0
                if spread > 0.15:  # >15% disagreement between sources is worth surfacing
                    conflicts.append({"key": k, "field": c, "values": sorted(set(vals.round(2).tolist())),
                                      "chosen": row[c], "rule": rule})
            else:
                top = counts.index[0]
                row[c] = vals[vals.astype(str) == top].iloc[0]
                if len(counts) > 1:  # any disagreement is shown, with its votes
                    conflicts.append({"key": k, "field": c, "values": {v: int(n) for v, n in counts.head(4).items()},
                                      "chosen": top, "rule": "tie, first seen" if counts.iloc[0] == counts.iloc[1]
                                      else "majority vote"})
        rows.append(row)
    out = pd.DataFrame(rows)
    out["_quality"] = out[[c for c in out.columns if not c.startswith("_")]].notna().mean(axis=1).round(3)
    return out, conflicts


# Renamed Indian cities: fuzzy matching cannot know these.
CITY_ALIASES = {"bangalore": "Bengaluru", "gurgaon": "Gurugram", "bombay": "Mumbai", "madras": "Chennai",
                "calcutta": "Kolkata", "poona": "Pune", "baroda": "Vadodara", "trivandrum": "Thiruvananthapuram",
                "mysore": "Mysuru", "mangalore": "Mangaluru", "new delhi": "Delhi"}


def clean(df: pd.DataFrame, key: str | None = None, dayfirst: bool = True, merge: bool = True) -> tuple[pd.DataFrame, dict]:
    """merge=False keeps same-key rows apart (research mode: consolidate() merges them with source voting)."""
    log: list[str] = []
    stats = {"rows_in": len(df), "cols_in": len(df.columns)}
    df = df.copy()

    # 1. column names
    new = [snake(c) for c in df.columns]
    if new != list(df.columns):
        log.append(f"renamed {sum(a != b for a, b in zip(df.columns, new))} columns to snake_case")
    df.columns = new
    df = df.loc[:, ~df.columns.duplicated()]

    # 2. text tidy + null tokens
    nulls = 0
    for c in df.columns:
        if df[c].dtype == object:
            s = df[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
            mask = s.str.lower().isin(NULLS)
            nulls += int(mask.sum())
            df[c] = s.mask(mask)
    df = df.dropna(how="all")
    if nulls:
        log.append(f"converted {nulls} placeholder values (N/A, -, null…) to empty")

    # 3. types: numbers first (so '2024' is not read as a date), then dates
    types = {}
    for c in df.columns:
        col = df[c]
        if col.dtype != "string" and col.dtype != object:
            types[c] = "number" if pd.api.types.is_numeric_dtype(col) else str(col.dtype)
            continue
        nn = col.dropna()
        if nn.empty:
            types[c] = "empty"
            continue
        nums = nn.map(parse_number)
        if nums.notna().mean() >= 0.8:
            df[c] = col.map(parse_number).astype(float)
            types[c] = "number"
            log.append(f"'{c}': parsed {int(nums.notna().sum())} values to numbers (currency, k/lakh/crore, %)")
            continue
        if re.search(r"date|time|day|month|year|_at$|_on$", c) or nn.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}").mean() > 0.6:
            dt = pd.to_datetime(col, errors="coerce", dayfirst=dayfirst, format="mixed")
            if dt.notna().sum() >= 0.8 * len(nn):
                df[c] = dt
                types[c] = "date"
                log.append(f"'{c}': unified {int(dt.notna().sum())} dates (mixed formats)")
                continue
        types[c] = "text"

    # 4. canonical spelling for categorical text (e.g. 'mumbai ', 'Mumbai', 'MUMBAI', 'Bangalore')
    for c, t in types.items():
        if t != "text":
            continue
        if re.search(r"city|location|hq|headquarter|place|town", c):
            # 'Bangalore, Karnataka' → 'Bangalore'; 'NOIDA' → 'Noida'
            df[c] = df[c].str.split(",").str[0].str.strip()
            df[c] = df[c].where(~df[c].str.isupper().fillna(False), df[c].str.title())
            hits = df[c].str.lower().isin(CITY_ALIASES)
            if hits.any():
                df.loc[hits, c] = df.loc[hits, c].str.lower().map(CITY_ALIASES)
                log.append(f"'{c}': {int(hits.sum())} old city names → current names (Bangalore → Bengaluru…)")
        n = df[c].nunique()
        if 1 < n <= max(200, len(df) // 2):
            mapping = fuzzy_groups(df[c].dropna().tolist(), 88)
            changed = sum(1 for k, v in mapping.items() if k != v)
            if changed:
                df[c] = df[c].map(lambda x: mapping.get(x, x) if pd.notna(x) else x)
                log.append(f"'{c}': merged {changed} spelling variants into canonical values")

    # 5. duplicates: exact, then same key with no conflicting fields → merge
    before = len(df)
    df = df.drop_duplicates()
    stats["exact_dupes"] = before - len(df)
    if stats["exact_dupes"]:
        log.append(f"removed {stats['exact_dupes']} exact duplicate rows")
    key = key or guess_key(df)
    merged = 0
    if key and key in df.columns:
        mapping = fuzzy_groups(df[key].dropna().tolist(), 92)
        df[key] = df[key].map(lambda x: mapping.get(x, x) if pd.notna(x) else x)
    if merge and key and key in df.columns:
        rows = []
        for _, g in df.groupby(key, dropna=False, sort=False):
            if len(g) == 1:
                rows.append(g)
                continue
            conflict = any(g[c].dropna().nunique() > 1 for c in g.columns if c != key and not c.startswith("_"))
            if conflict:
                rows.append(g)
            else:
                rows.append(g.bfill().iloc[[0]])
                merged += len(g) - 1
        df = pd.concat(rows) if rows else df
        if merged:
            log.append(f"merged {merged} near-duplicate rows on '{key}' (fuzzy match, no conflicting fields)")
    stats["fuzzy_merged"] = merged
    stats["key"] = key

    # 6. quality score per row = share of filled cells
    df = df.reset_index(drop=True)
    df["_quality"] = df[[c for c in df.columns if not c.startswith("_")]].notna().mean(axis=1).round(3)
    stats.update(rows_out=len(df), types=types, log=log,
                 avg_quality=float(df["_quality"].mean()) if len(df) else 0.0)
    return df, stats
