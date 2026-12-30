"""
research/moonshot3.py -- moonshot round 3: prune the losers (Dec 30, 2026; Connor: "we have means to find losers with
the CNN and other tools. If they are the problem then prune them ... qualitative data points, not just quantitative").

PRE-REGISTERED (written before running):
  base      round-2 selected design B / L3 (raw-price fix, fundamentals, 3-month top-decile label), walk-forward by year.
            Each month rank the top 40, apply the vetoes, keep the first 20 survivors. Hold 3 months, 3% round-trip cost.
  vetoes    V1 CNN: chart-CNN v2 collapse head (two seeds averaged, last Friday on/before formation) in the top 20% of
                that week's cross-section (the 20% veto that improved all four books in both periods, Nov 15).
            V2 DILUTION: any 424B offering filed in the prior 180 days.
            V3 LLM (qualitative): an 8-K in the prior 90 days that Claude judged negative (direction < 0) with
                materiality >= 0.5. Coverage 2024-26 only -> reported, NOT used in selection.
  combos    none, V1, V2, V1+V2 (selection set); V1+V2+V3 (reported).
  windows   DEV 2022-23 (CNN v2 available from 2022; its 2022-23 was early-stopping validation -- semi-clean)
            RECHECK 2024-25 (seen once in round 2 for the base model; the vetoes are new)
            FRESH 2026 cohorts Jan-Aug with 3-month forward returns (never used anywhere -- the clean test)
  selection the combo with the best DEV compounded growth.
  pass      selected combo beats SPY by >= 5 points a year in DEV and RECHECK, AND beats SPY in FRESH 2026.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import moonshot2 as M2
RD = M2.RD


def cnn():
    p = [pd.read_parquet(f"{RD}/results/chart_cnn2_preds_seed{s}.parquet", columns=["symbol", "week", "p_crash"]) for s in (0, 1)]
    c = p[0].merge(p[1], on=["symbol", "week"], suffixes=("0", "1"))
    c["pc"] = (c.p_crash0 + c.p_crash1) / 2; c["week"] = pd.to_datetime(c.week)
    c["pct"] = c.groupby("week").pc.rank(pct=True)
    return c[["symbol", "week", "pct"]]


def llm_neg(D):
    e = pd.concat([pd.read_parquet(f"{RD}/llm_full/part{i}/events.parquet", columns=["accession", "symbol", "filing_date"]) for i in (0, 1)])
    j = pd.concat([pd.read_parquet(f"{RD}/llm_full/part{i}/judgements.parquet", columns=["accession", "direction", "materiality"]) for i in (0, 1)])
    m = e.merge(j, on="accession"); m["filing_date"] = pd.to_datetime(m.filing_date)
    neg = m[(m.direction < 0) & (m.materiality >= 0.5)][["symbol", "filing_date"]]
    out = pd.Series(False, index=D.index)
    by = neg.groupby("symbol").filing_date.apply(list).to_dict()
    for i, (s, d) in zip(D.index, zip(D.sym, D.date)):
        fl = by.get(s)
        if fl and any(d - pd.Timedelta(days=90) < x <= d for x in fl):
            out[i] = True
    return out, m.filing_date.min()


def growth(sel, dates, years, cost=0.03, h=3):
    pdd = sel.groupby("date").agg(r=("fwd3", "mean"), spy=("spy3", "first"))
    ds = [d for d in dates if pd.Timestamp(d).year in years]
    g, s = [], []
    for o in range(h):
        reb = [d for d in ds[o::h] if d in pdd.index]
        if not reb:
            continue
        yrs = len(reb) * h / 12
        g.append(np.prod(1 + pdd.loc[reb].r.values - cost) ** (1 / yrs) - 1); s.append(np.prod(1 + pdd.loc[reb].spy.values) ** (1 / yrs) - 1)
    return np.mean(g), np.mean(s), len(ds)


def main():
    D, designs = M2.build()
    P = M2.run(D, designs["B"], "L3", (2022, 2023, 2024, 2025, 2026), cat=["sic2"])
    c = cnn().sort_values("week"); left = P[["sym", "date"]].reset_index().rename(columns={"sym": "symbol"}).sort_values("date")
    m = pd.merge_asof(left, c, left_on="date", right_on="week", by="symbol", direction="backward", tolerance=pd.Timedelta(days=10))
    P["v1"] = (m.set_index("index").pct.reindex(P.index) >= 0.8)
    P["v2"] = P.off > 0
    v3, start3 = llm_neg(P); P["v3"] = v3
    print(f"veto coverage among scored rows: CNN {P.v1.mean():.1%} flagged (CNN score present {m.pct.notna().mean():.0%}), dilution {P.v2.mean():.1%}, LLM-negative 8-K {P.v3.mean():.2%} (LLM data from {start3:%Y-%m})")
    dates = sorted(P.date.unique())
    combos = {"none": [], "V1 CNN": ["v1"], "V2 dilution": ["v2"], "V1+V2": ["v1", "v2"], "V1+V2+V3 LLM": ["v1", "v2", "v3"]}
    W = {"DEV 2022-23": (2022, 2023), "RECHECK 2024-25": (2024, 2025), "FRESH 2026": (2026,)}
    res = {}
    for name, vs in combos.items():
        top40 = P.sort_values("p", ascending=False).groupby("date").head(40)
        keep = top40[~top40[vs].any(axis=1)] if vs else top40
        sel = keep.groupby("date").head(20)
        line = []
        for wl, yrs in W.items():
            g, s, n = growth(sel, dates, yrs); res[(name, wl)] = (g, s)
            line.append(f"{wl}: {g*100:+6.1f}% (SPY {s*100:+.1f}%)")
        print(f"  {name:14}: " + " | ".join(line) + f" | lost >50% of picks {(sel.fwd3 < -0.5).mean():.1%}, avg pick {sel.fwd3.mean()*100:+.1f}%/3m")
    best = max(["none", "V1 CNN", "V2 dilution", "V1+V2"], key=lambda k: res[(k, "DEV 2022-23")][0])
    d, r, f = res[(best, "DEV 2022-23")], res[(best, "RECHECK 2024-25")], res[(best, "FRESH 2026")]
    ok = d[0] - d[1] >= 0.05 and r[0] - r[1] >= 0.05 and f[0] > f[1]
    print(f"SELECTED on DEV: {best} -> DECISION: {'PASSES' if ok else 'fails'} (DEV and RECHECK beat SPY by >= 5 pts/yr, FRESH 2026 beats SPY)")


if __name__ == "__main__":
    main()
