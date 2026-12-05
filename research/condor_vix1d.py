"""
research/condor_vix1d.py -- pre-registered D8 (skip on high VIX1D/VIX) and D3 (size 1.5x / 0.75x by the same ratio).
See docs/2026-10_strategy_research.md, "PRE-REGISTRATION: bad-day tests D1-D8". Real quotes: SPY condors ($2 wings,
natural fills, held, live range cuts), net of $2.21 fees per condor on ~80% of width at risk. Dev Apr 2023 - Jun 2024,
holdout Jul 2024 - Oct 2026; thresholds (terciles of the ratio) from dev only.
"""
import os
import numpy as np, pandas as pd

RD = os.environ.get("RESEARCH_DATA", "research_data")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F, FEE = 0.15, 2.21


def main():
    v = pd.read_csv(f"{REPO}/data/vix_term.csv", parse_dates=["date"]).set_index("date").sort_index()
    ratio = (v.VIX1D / v.VIX).shift(1)                       # prior close, known before the open
    b = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    b["ts"] = pd.to_datetime(b.ts); b["d"] = b.ts.dt.normalize(); b["tm"] = b.ts.dt.strftime("%H:%M")
    b = b[(b.tm >= "09:30") & (b.tm < "16:00")]
    g = b.groupby("d")
    D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
    D["rng20"] = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    O = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
    O = O[(O.und == "SPY") & (O.struct == "condor") & (O.wing == 0) & (O.exit == "hold")]; O["d"] = pd.to_datetime(O.d)
    S = {}
    for et, k, cut in (("14:00", 1.0, 1.4), ("15:00", 0.5, 1.5)):
        pr = b[b.tm < et].groupby("d"); rr = (pr.high.max() - pr.low.min()) / D.o / D.rng20
        x = O[(O.entry == et) & (O.k == k)].set_index("d").ror
        S[et] = (x - FEE / 160)[x.index.isin(rr.index[rr < cut])]    # $2 wings: ~$160 at risk
    B = pd.concat(S, axis=1).fillna(0)
    B["ratio"] = ratio.reindex(B.index)
    B = B.dropna(subset=["ratio"])
    dev = B[(B.index >= "2023-04-01") & (B.index <= "2024-06-30")]
    hold = B[(B.index >= "2024-07-01")]
    lo, hi = dev.ratio.quantile(1 / 3), dev.ratio.quantile(2 / 3)
    print(f"ratio terciles (dev): {lo:.3f} / {hi:.3f}; days dev {len(dev)} hold {len(hold)}")
    for name, X in (("dev", dev), ("hold", hold)):
        base = F * X["14:00"] + F * X["15:00"]
        top, bot = X.ratio >= hi, X.ratio < lo
        skip = base.where(~top, 0.0)
        size = base * np.where(top, 1.5, np.where(bot, 0.75, 1.0))
        gr = lambda r: (np.exp(np.log1p(r).mean() * 252) - 1) * 100
        bl = lambda r: (r <= -0.10).mean() * 100
        print(f"{name}: top-third days mean {base[top].mean()*100:+.2f}%/day lose {(base[top]<0).mean()*100:.0f}% | "
              f"bottom {base[bot].mean()*100:+.2f}% | middle {base[~top & ~bot].mean()*100:+.2f}%")
        print(f"   growth base {gr(base):.0f}% | D8 skip {gr(skip):.0f}% | D3 size {gr(size):.0f}%   "
              f"days <=-10%: base {bl(base):.1f} skip {bl(skip):.1f} size {bl(size):.1f}")


if __name__ == "__main__":
    main()
