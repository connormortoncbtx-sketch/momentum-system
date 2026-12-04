"""
research/condor_megacap_events.py -- do condors lose more on days a mega-cap has a scheduled event? (Dec 4, 2026; after
Dec 2, when chip/mega-cap selling in the last 6 minutes -- ahead of Nvidia CEO testimony -- put the 3pm condor ~0.9
through its short put while the equal-weight S&P was flat.)

PRE-REGISTERED (before any result was seen). Mega-caps: NVDA AAPL MSFT AMZN GOOGL META AVGO TSLA (2018-2026 earnings
dates from earnings_events.parquet; testimony/product events are not in the data, so earnings stand in for "scheduled
mega-cap event").
  E1 "pre" days: a mega-cap reports after that day's close (pre_date) -- positioning into the close, like Dec 2
  E2 "reaction" days: the trading day after a mega-cap report (d0)
  Outcome: real-quote SPY condors (natural fills, $2 wings, hold, after the live range cuts): 2pm k=1, 3pm k=0.5.
  PASS for a skip rule (per flag, per slot): skipping flagged days raises growth at 15% stake in BOTH dev 2018-23 and
  holdout 2024-Oct 2026. 4 trials (2 flags x 2 slots). Also reported: SPY's |last-10-min move| on flagged vs other days.
"""
import os
import numpy as np, pandas as pd

RD = os.environ.get("RESEARCH_DATA", "research_data")
MEGA = ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO", "TSLA"]
F = 0.15


def main():
    e = pd.read_parquet(f"{RD}/earnings_events.parquet")
    e = e[e.symbol.isin(MEGA)]
    pre = set(pd.to_datetime(e.pre_date).dt.normalize()); rea = set(pd.to_datetime(e.d0).dt.normalize())
    b = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    b["ts"] = pd.to_datetime(b.ts); b["d"] = b.ts.dt.normalize(); b["tm"] = b.ts.dt.strftime("%H:%M")
    b = b[(b.tm >= "09:30") & (b.tm < "16:00")]
    g = b.groupby("d")
    D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
    D["rng20"] = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    for t in ("14:00", "15:00"):
        pr = b[b.tm < t].groupby("d")
        D[f"r{t}"] = (pr.high.max() - pr.low.min()) / D.o / D.rng20
    last10 = (b[b.tm == "15:55"].set_index("d").close / b[b.tm == "15:50"].set_index("d").open - 1) * 100
    O = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
    O = O[(O.und == "SPY") & (O.struct == "condor") & (O.wing == 0) & (O.exit == "hold")]
    O["d"] = pd.to_datetime(O.d)
    rows = []
    for et, k, cut in (("14:00", 1.0, 1.4), ("15:00", 0.5, 1.5)):
        x = O[(O.entry == et) & (O.k == k)].set_index("d").ror
        x = x[x.index.isin(D.index[D[f"r{et}"] < cut])]
        for flag, S in (("E1 pre-report", pre), ("E2 reaction", rea)):
            for per, lo, hi in (("dev 2018-23", "2018", "2023-12-31"), ("hold 2024-26", "2024", "2026-12-31")):
                y = x[(x.index >= lo) & (x.index <= hi)]
                fl = y.index.isin(S)
                gr = lambda s: (np.exp(np.log1p(F * s).mean() * 252) - 1) * 100
                full = y; skip = y.where(~fl, 0.0)
                rows.append(dict(slot=et, flag=flag, period=per, n_flag=int(fl.sum()), n_other=int((~fl).sum()),
                                 mean_flag=y[fl].mean() * 100, mean_other=y[~fl].mean() * 100,
                                 lose_flag=(y[fl] < 0).mean() * 100, lose_other=(y[~fl] < 0).mean() * 100,
                                 growth_trade_all=gr(full), growth_skip_flag=gr(skip),
                                 skip_helps=gr(skip) > gr(full)))
    R = pd.DataFrame(rows)
    R.to_csv(f"{RD}/results/condor_megacap_events.csv", index=False)
    print(R.round(2).to_string(index=False))
    l = last10[last10.index >= "2018"].abs()
    for flag, S in (("pre-report", pre), ("reaction", rea)):
        fl = l.index.isin(S)
        print(f"|SPY last-10-min move| {flag}: {l[fl].mean():.3f}% (n {fl.sum()}) vs other {l[~fl].mean():.3f}%; "
              f"share >= 0.19%: {(l[fl] >= .19).mean()*100:.1f}% vs {(l[~fl] >= .19).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
