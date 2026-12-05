"""
research/condor_live_skips.py -- what the LIVE skip rules (Fed decision days, Fed minutes days, last trading day of the
month) do to the backtest (Dec 5, 2026; Connor). Measurement, not a new test: the Fed skips were set a priori; the
month-end skip was adopted from the Nov calendar test (C-c), so its effect here is partly in-sample.
Fed decision dates 2018-2025 are the FOMC statement days (incl. the Mar 3 2020 emergency cut; the Sunday Mar 15 2020
cut had no trading day); 2026 from the published FOMC schedule (data ends Oct 2026). Minutes = decision + 21 days (the live rule).
Real quotes, SPY condors ($2 wings, natural fills, held, live range cuts), net of fees ($2 wings and a $1-wing scenario);
splits 50/50 (live) and the 2:1 tilt toward the 3pm-ET slot; 30% total.
"""
import datetime as dt, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RD = os.environ.get("RESEARCH_DATA", "research_data")
FEE, TOTAL = 2.21, 0.30
FOMC = """2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-03-03 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28""".split()


def main():
    dec = {dt.date.fromisoformat(d) for d in FOMC}
    mins = {d + dt.timedelta(days=21) for d in dec}
    b = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    b["ts"] = pd.to_datetime(b.ts); b["d"] = b.ts.dt.normalize(); b["tm"] = b.ts.dt.strftime("%H:%M")
    b = b[(b.tm >= "09:30") & (b.tm < "16:00")]
    g = b.groupby("d")
    D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
    D["rng20"] = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    days = pd.Series(D.index, index=D.index)
    month_end = set(days.groupby(D.index.to_period("M")).max())
    O = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
    O = O[(O.und == "SPY") & (O.struct == "condor") & (O.wing == 0) & (O.exit == "hold")]; O["d"] = pd.to_datetime(O.d)
    for wing, risk in (("$2 wings", 160), ("$1 wings (scenario)", 80)):
        S = {}
        for et, k, cut in (("14:00", 1.0, 1.4), ("15:00", 0.5, 1.5)):
            pr = b[b.tm < et].groupby("d"); rr = (pr.high.max() - pr.low.min()) / D.o / D.rng20
            x = O[(O.entry == et) & (O.k == k)].set_index("d").ror
            S[et] = (x - FEE / risk)[x.index.isin(rr.index[rr < cut])]
        B = pd.concat(S, axis=1).fillna(0.0)
        dd = pd.Index([x.date() for x in B.index])
        is_dec, is_min, is_me = dd.isin(dec), dd.isin(mins), B.index.isin(month_end)
        skip = is_dec | is_min | is_me
        print(f"\n== {wing}: skipped days {skip.sum()} of {len(B)} (decision {is_dec.sum()}, minutes {is_min.sum()}, month-end {is_me.sum()})")
        rows = []
        for per, m in (("2018-23", B.index.year <= 2023), ("2024-26", B.index.year >= 2024)):
            y = B[m]; sk = skip[m]
            for lab, s in (("50/50", 0.5), ("2:1 tilt", 2 / 3)):
                base = TOTAL * ((1 - s) * y["14:00"] + s * y["15:00"])
                for rule, r in (("no skips", base), ("live skips", base.where(~sk, 0.0))):
                    wk = (1 + r).groupby(r.index.to_period("W")).prod() - 1
                    ann = np.exp(np.log1p(r).mean() * 252)
                    rows.append(dict(period=per, split=lab, rule=rule, median_week=wk.median() * 100,
                                     avg_week_compounded=(ann ** (1 / 52) - 1) * 100, annual_x=ann,
                                     days_le_minus10=(r <= -0.10).mean() * 100))
            for nm, fl in (("decision", is_dec[m]), ("minutes", is_min[m]), ("month-end", is_me[m])):
                r = TOTAL * 0.5 * (y["14:00"] + y["15:00"])
                print(f"   {per} {nm:9s} days: n {fl.sum():3d}, 50/50 mean {r[fl].mean()*100:+.2f}%/day vs other {r[~skip[m]].mean()*100:+.2f}%")
        pd.set_option("display.width", 200)
        print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
