"""
research/condor_wing_pct.py -- what wing width, as a SHARE OF THE PRICE, earns most after fees? (Dec 7, 2026; Connor:
"is 0.15% data backed?" -- it was chosen to reproduce today's $1 XSP wing, not optimized.)
Real quotes: SPY 0DTE condors (natural fills, held, live range cuts), wings $2 / $5 / $10. Because SPY rose from ~$270
to ~$700 over 2018-26, each fixed-dollar wing covers a range of percentages: bin all trades by wing / SPY price.
Fees: $2.21 per condor (4 contracts), at risk ~80% of the width (credit not stored). Return on risk is scale-free, so
the comparison is the edge per dollar at risk; the account-level growth at each wing uses the same 15%/slot stake.
Not a pass/fail test -- a measurement to set CONDOR_WING_PCT; any change goes through the Feb-Mar review.
"""
import os
import numpy as np, pandas as pd

RD = os.environ.get("RESEARCH_DATA", "research_data")
FEE = 2.21
BINS = [0, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 5]


def main():
    b = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    b["ts"] = pd.to_datetime(b.ts); b["d"] = b.ts.dt.normalize(); b["tm"] = b.ts.dt.strftime("%H:%M")
    b = b[(b.tm >= "09:30") & (b.tm < "16:00")]
    g = b.groupby("d")
    D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
    D["rng20"] = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    O = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
    O = O[(O.und == "SPY") & (O.struct == "condor") & (O.exit == "hold")]; O["d"] = pd.to_datetime(O.d)
    # raw (unadjusted) SPY level for the dollar->percent conversion: the 5m file is dividend-adjusted, so use the
    # option strike scale instead -- the series' own strikes aren't stored; adjusted price is within ~1-12% (older years)
    px = b[b.tm == "14:00"].set_index("d").open
    rows = []
    for et, k, cut in (("14:00", 1.0, 1.4), ("15:00", 0.5, 1.5)):
        pr = b[b.tm < et].groupby("d"); rr = (pr.high.max() - pr.low.min()) / D.o / D.rng20
        x = O[(O.entry == et) & (O.k == k)].copy()
        x = x[x.d.isin(rr.index[rr < cut])]
        x["W"] = x.wing.map({0: 2.0, 1: 5.0, 2: 10.0})
        x["wpct"] = x.W / x.d.map(px) * 100
        x["net"] = x.ror - FEE / (0.8 * x.W * 100)
        x["slot"] = et
        rows.append(x)
    X = pd.concat(rows)
    X["bin"] = pd.cut(X.wpct, BINS)
    X["per"] = np.where(X.d.dt.year <= 2023, "2018-23", "2024-26")
    T = X.groupby(["slot", "per", "bin"], observed=True).agg(n=("net", "size"), mean_net=("net", lambda s: s.mean() * 100),
                                                               win=("net", lambda s: (s > 0).mean() * 100),
                                                               g15=("net", lambda s: np.log1p(0.15 * s).mean() * 1e4)).reset_index()
    pd.set_option("display.width", 200)
    print("mean_net = average return on risk after fees (%); g15 = average daily log growth at 15% stake (basis points)")
    print(T[T.n >= 40].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
