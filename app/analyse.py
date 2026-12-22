"""Statistics engine: profile, anomalies (robust z + IsolationForest), trends, rankings → Signal objects.
Pure numbers here; the LLM only explains them later, so insights stay grounded."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .models import Signal

RID = "_rid"  # record-id column, links every signal back to its evidence


def profile(df: pd.DataFrame) -> dict:
    cols = {}
    for c in df.columns:
        if c.startswith("_"):
            continue
        s = df[c]
        info = {"dtype": str(s.dtype), "nulls": int(s.isna().sum()), "unique": int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            info.update(min=float(s.min()), max=float(s.max()), mean=round(float(s.mean()), 3), median=float(s.median()))
        elif pd.api.types.is_datetime64_any_dtype(s) and s.notna().any():
            info.update(min=str(s.min().date()), max=str(s.max().date()))
        elif s.notna().any():
            info["top"] = {str(k): int(v) for k, v in s.value_counts().head(3).items()}
        cols[c] = info
    return {"rows": len(df), "columns": cols}


def _ids(df: pd.DataFrame, mask) -> list[str]:
    return df.loc[mask, RID].astype(str).tolist() if RID in df.columns else [str(i) for i in df.index[mask]]


def numeric_cols(df):
    return [c for c in df.columns if not c.startswith("_") and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 2]


def date_cols(df):
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


def cat_cols(df, lo=2, hi=40):
    return [c for c in df.columns if not c.startswith("_") and df[c].dtype in (object, "string") and lo <= df[c].nunique() <= hi]


def anomalies(df: pd.DataFrame, metric: str, group: str | None = None, z: float = 3.5) -> list[Signal]:
    """Robust z-score (median/MAD), optionally within each group, so one big segment does not hide others."""
    out = []
    parts = df.groupby(group, dropna=False) if group else [(None, df)]
    for g, part in parts:
        s = part[metric].dropna()
        if len(s) < 8:
            continue
        med = s.median()
        mad = (s - med).abs().median() * 1.4826
        if mad == 0:
            continue
        rz = (part[metric] - med) / mad
        for idx in rz[rz.abs() >= z].index:
            v = float(part.at[idx, metric])
            where = f" in {group}={g}" if group else ""
            out.append(Signal(kind="anomaly", metric=metric, value=v, zscore=round(float(rz[idx]), 2),
                              detail=f"{metric}={v:,.2f} vs typical {med:,.2f}{where} ({'high' if rz[idx] > 0 else 'low'})",
                              record_ids=_ids(part, part.index == idx)))
    return out


def multivariate_outliers(df: pd.DataFrame, cols: list[str], contamination: float = 0.03) -> list[Signal]:
    if len(cols) < 2 or len(df) < 40:
        return []
    from sklearn.ensemble import IsolationForest
    X = df[cols].astype(float)
    X = X.fillna(X.median())
    X = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    model = IsolationForest(contamination=contamination, random_state=7).fit(X)
    score = -model.score_samples(X)
    flag = model.predict(X) == -1
    out = []
    for idx in np.argsort(-score)[: int(flag.sum())]:
        row = df.iloc[idx]
        top = max(cols, key=lambda c: abs(X.iloc[idx][c]))
        out.append(Signal(kind="outlier", metric="+".join(cols), value=round(float(score[idx]), 3),
                          detail=f"unusual combination, driven mostly by {top}={row[top]}",
                          record_ids=_ids(df, df.index == df.index[idx])))
    return out


def trends(df: pd.DataFrame, date: str, metric: str, freq: str = "MS") -> list[Signal]:
    s = df.dropna(subset=[date]).set_index(date)[metric].resample(freq).sum(min_count=1).dropna()
    if len(s) < 3:
        return []
    x = np.arange(len(s))
    slope = float(np.polyfit(x, s.values, 1)[0])
    last, prev = float(s.iloc[-1]), float(s.iloc[-2])
    chg = (last - prev) / abs(prev) * 100 if prev else 0.0
    peak = s.idxmax()
    return [
        Signal(kind="trend", metric=metric, value=round(slope, 3),
               detail=f"{metric} per period trend {'up' if slope > 0 else 'down'} ({slope:+,.2f}/period over {len(s)} periods); "
                      f"last period {chg:+.1f}% vs previous; peak {peak:%Y-%m} at {s.max():,.2f}"),
    ]


def rankings(df: pd.DataFrame, group: str, metric: str | None, n: int = 5) -> list[Signal]:
    """Share of the metric per group; with no metric, share of rows (e.g. companies per city)."""
    agg = (df.groupby(group)[metric].sum() if metric else df[group].value_counts()).sort_values(ascending=False)
    metric = metric or "rows"
    if agg.empty or agg.sum() == 0:
        return []
    share = (agg / agg.sum() * 100).round(1)
    top = "; ".join(f"{k}: {v:,.0f} ({share[k]}%)" for k, v in agg.head(n).items())
    conc = float(share.head(max(1, len(share) // 5)).sum())  # top-20% share (Pareto check)
    return [Signal(kind="ranking", metric=f"{metric} by {group}", value=conc,
                   detail=f"top: {top}. Top 20% of {group} hold {conc:.0f}% of {metric}")]


def gaps(df: pd.DataFrame, min_null: float = 0.2) -> list[Signal]:
    return [Signal(kind="gap", metric=c, value=round(float(df[c].isna().mean() * 100), 1),
                   detail=f"{c} missing in {df[c].isna().mean():.0%} of rows")
            for c in df.columns if not c.startswith("_") and df[c].isna().mean() >= min_null]


def _merge_by_record(sig: list[Signal]) -> list[Signal]:
    """One anomaly per record: keep the strongest metric, mention the others."""
    best: dict[str, Signal] = {}
    rest = []
    for s in sig:
        if s.kind != "anomaly" or len(s.record_ids) != 1:
            rest.append(s)
            continue
        r = s.record_ids[0]
        if r not in best:
            best[r] = s
            continue
        keep, other = (best[r], s) if abs(best[r].zscore or 0) >= abs(s.zscore or 0) else (s, best[r])
        keep.detail += f"; also {other.metric} z={other.zscore}"
        best[r] = keep
    return list(best.values()) + rest


def auto(df: pd.DataFrame, max_signals: int = 40) -> tuple[list[Signal], dict]:
    """Run everything that fits the columns present."""
    nums, dates, cats = numeric_cols(df), date_cols(df), cat_cols(df)
    sig: list[Signal] = []
    for m in nums[:4]:
        sig += anomalies(df, m, cats[0] if cats and df[cats[0]].value_counts().min() >= 8 else None)
        if dates:
            sig += trends(df, dates[0], m)
        for c in cats[:2]:
            sig += rankings(df, c, m)
    groups = [c for c in cats if df[c].nunique() <= 0.5 * len(df)]  # skip names/websites: one row each
    if not nums:  # a list of entities: rank categories by count
        for c in groups[:3]:
            sig += rankings(df, c, None)
    sig = _merge_by_record(sig)
    flagged = {r for s in sig if s.kind == "anomaly" for r in s.record_ids}
    sig += [s for s in multivariate_outliers(df, nums[:5]) if not set(s.record_ids) & flagged]
    sig += gaps(df)
    order = {"anomaly": 0, "trend": 1, "ranking": 2, "outlier": 3, "gap": 4}
    sig.sort(key=lambda s: (order.get(s.kind, 9), -abs(s.zscore or 0)))
    return sig[:max_signals], profile(df)


def _metric(nums: list[str]) -> str | None:
    pref = [c for c in nums if re.search(r"amount|revenue|sales|value|price|funding|cost|profit|spend|total", c)]
    return (pref or nums or [None])[0]


def charts(df: pd.DataFrame, signals: list[dict]) -> list[dict]:
    """Pick up to two charts that fit the columns. Library-agnostic: the front-end draws them."""
    nums, dates, cats = numeric_cols(df), date_cols(df), cat_cols(df, 2, 60)
    nums = [c for c in nums if not re.search(r"(^|_)(year|id)$", c)] or nums
    m = _metric(nums)
    if not m:  # categorical list: how rows spread over the two most informative categories
        return [{"kind": "bar", "title": f"Rows by {g}", "x": [str(k) for k in vc.index], "y": [int(v) for v in vc.values],
                 "xlabel": g, "ylabel": "rows"} for g in [c for c in cats if df[c].nunique() <= 0.5 * len(df)][:2] for vc in [df[g].value_counts().head(12)]]
    flagged = {r for s in signals if s["kind"] in ("anomaly", "outlier") for r in s.get("record_ids", [])}
    out = []
    if dates:
        d = dates[0]
        s = df.dropna(subset=[d]).set_index(d)[m].resample("MS").sum(min_count=1).dropna()
        out.append({"kind": "line", "title": f"{m} per month", "x": [str(i.date()) for i in s.index],
                    "y": [float(v) for v in s.values], "xlabel": d, "ylabel": m})
    if flagged and RID in df.columns:
        base = df.dropna(subset=[m])
        x = base[dates[0]].astype(str).tolist() if dates else list(range(len(base)))
        out.append({"kind": "scatter", "title": f"Every record by {m}, unusual ones marked", "x": x,
                    "y": base[m].astype(float).tolist(), "flag": base[RID].isin(flagged).tolist(),
                    "ids": base[RID].tolist(), "xlabel": dates[0] if dates else "record", "ylabel": m})
    if len(out) < 2:
        g = cats[0] if cats else next((c for c in df.columns if not c.startswith("_") and df[c].dtype in (object, "string")), None)
        if g:
            agg = df.groupby(g)[m].sum().sort_values(ascending=False).head(12)
            out.append({"kind": "bar", "title": f"{m} by {g}", "x": [str(k) for k in agg.index],
                        "y": [float(v) for v in agg.values], "xlabel": g, "ylabel": m})
    return out[:2]
