"""
research/condor_weekday.py -- condor results by day of the week (Dec 11, 2026; Connor). DESCRIPTIVE, not a rule test.
Real SPY quotes (options_series_daily: $2 wings, natural fills, held), live rules applied: range cuts (2pm k1 cut 1.4,
3pm k0.5 cut 1.5), Fed decision / minutes / month-end skipped, $2.21 fees on ~$160 at risk. Dev 2018-23, holdout 2024-26.
Caveat: SPY had only Mon/Wed/Fri expiries until Nov 2022, so Tue/Thu rows exist only from then (fewer, recent days).
Any weekday rule would be a new pre-registered trial (5 days x 2 slots = 10 comparisons -> expect ~1 false 'hit' at p<.10).
"""
import os, sys, datetime as dt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from condor_live_skips import FOMC
RD = os.environ.get("RESEARCH_DATA", "research_data")
FEE, RISK = 2.21, 160

b = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
b["ts"] = pd.to_datetime(b.ts); b["d"] = b.ts.dt.normalize(); b["tm"] = b.ts.dt.strftime("%H:%M")
b = b[(b.tm >= "09:30") & (b.tm < "16:00")]; g = b.groupby("d")
D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
D["rng20"] = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
days = pd.Series(D.index, index=D.index); month_end = set(days.groupby(D.index.to_period("M")).max())
dec = {dt.date.fromisoformat(d) for d in FOMC}; mins = {d + dt.timedelta(days=21) for d in dec}
O = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
O = O[(O.und == "SPY") & (O.struct == "condor") & (O.wing == 0) & (O.exit == "hold")]; O["d"] = pd.to_datetime(O.d)
NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri"]
S = {}
for et, k, cut in (("14:00", 1.0, 1.4), ("15:00", 0.5, 1.5)):
    pr = b[b.tm < et].groupby("d"); rr = (pr.high.max() - pr.low.min()) / D.o / D.rng20
    x = O[(O.entry == et) & (O.k == k)].set_index("d").ror - FEE / RISK
    x = x[x.index.isin(rr.index[rr < cut])]
    dd = pd.Index([t.date() for t in x.index])
    x = x[~(dd.isin(dec) | dd.isin(mins) | x.index.isin(month_end))]
    S[et] = x
for et, x in S.items():
    print(f"\n== {et} ET entry ({'1pm' if et == '14:00' else '2pm'} CT slot): return on risk per trade, net of fees")
    print(f"{'':4} | {'dev 2018-23':^44} | {'holdout 2024-26':^44}")
    for wd in range(5):
        cells = []
        for m in (x.index.year <= 2023, x.index.year >= 2024):
            y = x[m & (x.index.dayofweek == wd)]
            if len(y) < 10: cells.append(f"{'n=' + str(len(y)):^44}"); continue
            t = y.mean() / y.std() * np.sqrt(len(y))
            cells.append(f"n={len(y):3d} mean {y.mean()*100:+5.1f}% win {(y > 0).mean()*100:3.0f}% big-loss {(y <= -0.5).mean()*100:3.0f}% t {t:+.1f}")
        print(f"{NAMES[wd]:4} | " + " | ".join(cells))
    y = x
    print(f"{'ALL':4} | " + " | ".join(f"n={len(z):3d} mean {z.mean()*100:+5.1f}% win {(z > 0).mean()*100:3.0f}%" for z in (y[y.index.year <= 2023], y[y.index.year >= 2024])))
    # does any weekday differ from the rest? (Welch t, each day vs all other days, full sample)
    print("  each day vs the other days (full 2018-26): " + ", ".join(
        f"{NAMES[wd]} {(x[x.index.dayofweek == wd].mean() - x[x.index.dayofweek != wd].mean())*100:+.1f}pt "
        f"(t {((x[x.index.dayofweek == wd].mean() - x[x.index.dayofweek != wd].mean()) / np.sqrt(x[x.index.dayofweek == wd].var() / (x.index.dayofweek == wd).sum() + x[x.index.dayofweek != wd].var() / (x.index.dayofweek != wd).sum())):+.1f})"
        for wd in range(5)))
