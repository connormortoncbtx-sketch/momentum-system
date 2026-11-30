"""
research/intraday_momentum_skip.py -- intraday momentum on the condor's skip days (Nov 30, 2026; Connor: "is there some
other kind of position ... to take advantage of the days we'd skip with the condor?").

Known effect (Gao, Han, Li & Zhou 2018, "Market intraday momentum"): the market's move earlier in the day predicts the
last half hour, more strongly on volatile days. Our condor skip trigger IS a volatile-day flag, so: on skip days, does
SPY keep going in the day's direction from the condor's entry time to the close?

PRE-REGISTERED (written before running):
  data      SPY 5-minute bars 2017-01 .. 2026-10 (research_data/intraday_liquid/5m_SPY.parquet), ET timestamps
  skip day  SPY high-low range from 09:30 to entry >= 1.4 x the mean full-day high-low of the prior 20 sessions
            (the live condor's rule)
  entries   14:00 and 15:00 ET (price = the close of the 5-minute bar ending then); exit at the 16:00 close
  signal    A (primary): sign of entry price vs the PRIOR CLOSE;  B (secondary): sign vs today's OPEN
  outcome   SPY return entry -> close in the signal's direction (bp), hit rate, t-stat
  periods   2018-21 (Mon/Wed/Fri expiries) and 2022-26 (daily expiries); 2017 is warm-up
  PASS      primary signal, skip days: mean > 0 with t > 2 in BOTH periods at the 14:00 entry, and the mean exceeds the
            round-trip cost of the trade it would be expressed with (assessed separately from the chain log).
  Reported for context: all days, and non-skip days.
Output: research_data/results/intraday_momentum_skip.csv
"""
import os

import numpy as np
import pandas as pd

RD = os.environ.get("RESEARCH_DATA", "research_data")
CUT = 1.4


def main():
    b = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    b["ts"] = pd.to_datetime(b.ts)
    b["d"] = b.ts.dt.normalize()
    b["end"] = b.ts + pd.Timedelta(minutes=5)
    day = b.groupby("d").agg(open=("open", "first"), close=("close", "last"), hi=("high", "max"), lo=("low", "min"),
                             n=("close", "size"))
    day = day[day.n >= 70]                                     # full sessions only (drops half days)
    day["prev_close"] = day.close.shift(1)
    day["rng20"] = (day.hi - day.lo).rolling(20).mean().shift(1)
    rows = []
    for entry in ("14:00", "15:00"):
        t = pd.Timedelta(entry + ":00")
        sub = b[b.end <= b.d + t]
        agg = sub.groupby("d").agg(px=("close", "last"), hi=("high", "max"), lo=("low", "min"))
        X = day.join(agg, rsuffix="_e").dropna()
        X = X[X.index >= "2018-01-01"]
        X["ratio"] = (X.hi_e - X.lo_e) / X.rng20
        X["skip"] = X.ratio >= CUT
        X["fwd"] = X.close / X.px - 1
        for sig, ref in (("A vs prior close", "prev_close"), ("B vs open", "open")):
            s = np.sign(X.px / X[ref] - 1)
            X["r"] = s * X.fwd
            for per, a, z in (("2018-21", "2018-01-01", "2021-12-31"), ("2022-26", "2022-01-01", "2026-12-31")):
                for grp, m in (("skip days", X.skip), ("non-skip days", ~X.skip), ("all days", X.skip | ~X.skip)):
                    y = X.loc[(X.index >= a) & (X.index <= z) & m, "r"]
                    y = y[y != 0]
                    rows.append(dict(entry=entry, signal=sig, period=per, group=grp, n=len(y),
                                     mean_bp=y.mean() * 1e4, median_bp=y.median() * 1e4, hit=(y > 0).mean() * 100,
                                     t=y.mean() / y.std() * np.sqrt(len(y)) if len(y) > 5 else np.nan,
                                     abs_move_bp=X.loc[y.index, "fwd"].abs().mean() * 1e4))
    R = pd.DataFrame(rows)
    os.makedirs(f"{RD}/results", exist_ok=True)
    R.to_csv(f"{RD}/results/intraday_momentum_skip.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
