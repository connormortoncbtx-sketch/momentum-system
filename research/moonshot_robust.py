"""
research/moonshot_robust.py -- robustness round for research/moonshot.py (Dec 30, 2026; Connor: "Yes").

PRE-REGISTERED (written before running):
  changes   ETFs / ETNs / funds / trusts / leveraged products removed from the universe (name or ARCA listing in
            assets.parquet / eodhd delisted list). Same walk-forward model and features as moonshot.py.
  grid      top N in {10, 20} x hold {1, 3, 6, 12} months x round-trip cost {1%, 3%}. A strategy rebalances every
            `hold` months into that month's top N (equal weight); compounded growth per year, averaged over all
            start offsets; SPY compounded the same way. Max drawdown on the rebalance path (offset 0).
  PRIMARY   top 20, 3-month hold, 3% cost (practical: 20 positions, quarterly turnover, realistic small-cap costs).
  pass      PRIMARY beats SPY by >= 5 points a year (compounded) in BOTH 2020-22 and 2023-25. Everything else is
            reported, not used to decide.
"""
import os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import moonshot as M
from sklearn.ensemble import HistGradientBoostingClassifier

PAT = re.compile(r"\b(ETF|ETN|FUND|TRUST|PROSHARES|DIREXION|ISHARES|SPDR|LEVERAGED|ULTRA|2X|3X|BULL|BEAR|INVERSE|INDEX)\b", re.I)


def etf_like():
    a = pd.read_parquet(f"{M.RD}/assets.parquet")
    bad = set(a[a.name.fillna("").str.contains(PAT) | (a.exchange == "ARCA")].symbol)
    try:
        e = pd.read_csv(f"{M.RD}/delisted/eodhd_us_delisted.csv", usecols=["Code", "Name", "Type"])
        bad |= set(e[(e.Type.fillna("").str.upper() != "COMMON STOCK") | e.Name.fillna("").str.contains(PAT)].Code.astype(str))
    except Exception as ex:
        print("eodhd list:", ex)
    return bad


def main():
    C, H, V = M.load(); D = M.features(C, H, V)
    bad = etf_like(); n0 = len(D); D = D[~D.sym.isin(bad)]
    print(f"removed ETF-like rows: {n0 - len(D):,} of {n0:,}")
    preds = []
    for Y in range(2020, 2026):
        tr = D[D.date + pd.DateOffset(months=12) < pd.Timestamp(f"{Y}-01-01")]; te = D[D.date.dt.year == Y]
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                           l2_regularization=1.0, random_state=0).fit(tr[M.FEATS], tr.moon)
        preds.append(te.assign(p=m.predict_proba(te[M.FEATS])[:, 1]))
    P = pd.concat(preds)
    dates = sorted(P.date.unique())
    col = {1: ("fwd1", "spy1"), 3: ("fwd3", "spy3"), 6: ("fwd6", "spy6"), 12: ("fwd", "spy_fwd")}
    res = {}
    for N in (10, 20):
        top = P.sort_values("p", ascending=False).groupby("date").head(N)
        for h in (1, 3, 6, 12):
            fc, sc = col[h]
            per_date = top.groupby("date").agg(r=(fc, "mean"), spy=(sc, "first"), hit=("moon", "mean"))
            for cost in (0.01, 0.03):
                for lab, lo, hi in (("2020-22", 2020, 2022), ("2023-25", 2023, 2025)):
                    ds = [d for d in dates if lo <= pd.Timestamp(d).year <= hi]
                    g, s, dd = [], [], None
                    for o in range(h):
                        reb = ds[o::h]
                        if not reb:
                            continue
                        rr = per_date.loc[reb].r.values - cost; sp = per_date.loc[reb].spy.values
                        yrs = len(reb) * h / 12
                        g.append(np.prod(1 + rr) ** (1 / yrs) - 1); s.append(np.prod(1 + sp) ** (1 / yrs) - 1)
                        if o == 0:
                            nav = np.cumprod(1 + rr); dd = (nav / np.maximum.accumulate(nav) - 1).min()
                    res[(N, h, cost, lab)] = (np.mean(g), np.mean(s), dd)
    print("compounded growth per year (strategy vs SPY), max drawdown on the rebalance path:")
    for N in (10, 20):
        for h in (1, 3, 6, 12):
            for cost in (0.01, 0.03):
                a = res[(N, h, cost, "2020-22")]; b = res[(N, h, cost, "2023-25")]
                tag = "  <- PRIMARY" if (N, h, cost) == (20, 3, 0.03) else ""
                print(f"  top {N:2d}, hold {h:2d}m, cost {cost:.0%}: 2020-22 {a[0]*100:+6.1f}% (SPY {a[1]*100:+5.1f}%, DD {a[2]*100:4.0f}%) | "
                      f"2023-25 {b[0]*100:+6.1f}% (SPY {b[1]*100:+5.1f}%, DD {b[2]*100:4.0f}%){tag}")
    a = res[(20, 3, 0.03, "2020-22")]; b = res[(20, 3, 0.03, "2023-25")]
    ok = a[0] - a[1] >= 0.05 and b[0] - b[1] >= 0.05
    print(f"DECISION (top 20, 3-month hold, 3% cost): {'PASSES' if ok else 'fails'}")


if __name__ == "__main__":
    main()
