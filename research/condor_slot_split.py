"""
research/condor_slot_split.py -- how should the condor stake be split between the 2pm-ET-entry (1pm CT) and the
3pm-ET-entry (2pm CT) slots? (Dec 5, 2026; Connor.)
PRE-REGISTERED: total stake held at 30%; share to the 3pm slot s in {0, 0.25, 0.33, 0.5 (live), 0.67, 0.75, 1.0}.
Real quotes: SPY condors ($2 wings, natural fills, held, live range cuts: 2pm k1 cut 1.4, 3pm k0.5 cut 1.5), net of fees
two ways: $2 wings ($2.21 / ~$160 at risk) and the live $1 wings ($2.21 / ~$80 at risk, scenario). Pick s on dev
2018-23; it replaces 0.5 only if it also beats 0.5 on growth in holdout 2024-Oct 2026 without more days losing >= 10%.
Also reported: the growth-optimal total stake at the chosen split. 6 trials (one per non-live split).
"""
import os
import numpy as np, pandas as pd

RD = os.environ.get("RESEARCH_DATA", "research_data")
FEE, TOTAL = 2.21, 0.30
SPLITS = (0.0, 0.25, 0.33, 0.5, 0.67, 0.75, 1.0)


def main():
    b = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    b["ts"] = pd.to_datetime(b.ts); b["d"] = b.ts.dt.normalize(); b["tm"] = b.ts.dt.strftime("%H:%M")
    b = b[(b.tm >= "09:30") & (b.tm < "16:00")]
    g = b.groupby("d")
    D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
    D["rng20"] = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    O = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
    O = O[(O.und == "SPY") & (O.struct == "condor") & (O.wing == 0) & (O.exit == "hold")]; O["d"] = pd.to_datetime(O.d)
    for wing, risk in (("$2 wings", 160), ("$1 wings (scenario)", 80)):
        S = {}
        for et, k, cut in (("14:00", 1.0, 1.4), ("15:00", 0.5, 1.5)):
            pr = b[b.tm < et].groupby("d"); rr = (pr.high.max() - pr.low.min()) / D.o / D.rng20
            x = O[(O.entry == et) & (O.k == k)].set_index("d").ror
            S[et] = (x - FEE / risk)[x.index.isin(rr.index[rr < cut])]
        B = pd.concat(S, axis=1).fillna(0)
        print(f"\n== {wing}")
        rows = []
        for per, m in (("dev 2018-23", B.index.year <= 2023), ("hold 2024-26", B.index.year >= 2024)):
            y = B[m]
            for s in SPLITS:
                r = TOTAL * ((1 - s) * y["14:00"] + s * y["15:00"])
                fs = np.arange(0.02, 1.0, 0.02)
                gk = [np.log1p(f * ((1 - s) * y["14:00"] + s * y["15:00"])).mean() for f in fs]
                rows.append(dict(period=per, share_3pm=s, growth_ann_pct=(np.exp(np.log1p(r).mean() * 252) - 1) * 100,
                                 median_week_pct=((1 + r).groupby(r.index.to_period("W")).prod() - 1).median() * 100,
                                 days_le_minus10_pct=(r <= -0.10).mean() * 100, losing_days_pct=(r < 0).mean() * 100,
                                 optimal_total=fs[int(np.argmax(gk))]))
        R = pd.DataFrame(rows)
        print(R.round(2).to_string(index=False))
        dev = R[R.period.str.startswith("dev")].set_index("share_3pm"); hold = R[R.period.str.startswith("hold")].set_index("share_3pm")
        best = dev.growth_ann_pct.idxmax()
        ok = (hold.growth_ann_pct[best] > hold.growth_ann_pct[0.5]) and (hold.days_le_minus10_pct[best] <= hold.days_le_minus10_pct[0.5])
        print(f"dev pick: share_3pm={best}; holdout vs 0.5: growth {hold.growth_ann_pct[best]:.0f} vs {hold.growth_ann_pct[0.5]:.0f}, "
              f"days<=-10% {hold.days_le_minus10_pct[best]:.1f} vs {hold.days_le_minus10_pct[0.5]:.1f} -> {'PASS' if ok and best != 0.5 else 'keep 0.5' if best == 0.5 else 'FAIL'}")


if __name__ == "__main__":
    main()
