"""
research/turn_of_month.py -- turn-of-month effect for the core stock book (Dec 30, 2026; Connor: "Sure").
PRE-REGISTERED: daily closes 2016 - Nov 2026 (split/dividend adjusted). TOM window = last trading day of a month through
the 3rd trading day of the next (close-to-close returns of those 4 days). Assets: SPY, and the core mix 80% SPY / 20% GLD.
Cash = BIL. Strategy "tilt": 100% invested in TOM days, 60% invested (40% BIL) otherwise.
PASS: SPY's mean daily return in TOM days beats non-TOM days in BOTH 2016-20 and 2021-26 (pooled t >= 2), AND the tilt's
Sharpe beats buy-and-hold in both halves (for the 80/20 mix).
"""
import glob
import numpy as np, pandas as pd
parts = [pd.read_parquet(f, columns=["symbol", "date", "close"]) for f in sorted(glob.glob("/tmp/claude-0/rdata/rd/daily/ohlcv_20*.parquet"))]
d = pd.concat(parts); d = d[d.symbol.isin(["SPY", "GLD", "BIL"])]; d["date"] = pd.to_datetime(d.date).dt.tz_localize(None).dt.normalize()
P = d.pivot_table(index="date", columns="symbol", values="close").sort_index().dropna()
r = P.pct_change().dropna()
mon = r.index.to_period("M"); pos = r.groupby(mon).cumcount() + 1; n = r.SPY.groupby(mon).transform("size")
tom = (pos <= 3) | (pos == n)                           # first 3 days of a month + its last day
r["mix"] = 0.8 * r.SPY + 0.2 * r.GLD
def sharpe(x, rf):
    e = x - rf; return e.mean() / e.std() * np.sqrt(252)
ok = True
for lab, sel in (("2016-20", r.index.year <= 2020), ("2021-26", r.index.year >= 2021)):
    z, t = r[sel], tom[sel]
    a, b = z.SPY[t], z.SPY[~t]
    tt = (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))
    tilt = np.where(t, z.mix, 0.6 * z.mix + 0.4 * z.BIL); tilt = pd.Series(tilt, index=z.index)
    yrs = len(z) / 252
    cg = lambda x: (1 + x).prod() ** (1 / yrs) - 1
    print(f"{lab}: SPY TOM days {a.mean()*1e4:+.1f} bp/day (n {len(a)}) vs other {b.mean()*1e4:+.1f} bp (t {tt:.1f}) | 80/20 buy&hold {cg(z.mix)*100:+.1f}%/yr Sharpe {sharpe(z.mix, z.BIL):.2f} | tilt {cg(tilt)*100:+.1f}%/yr Sharpe {sharpe(tilt, z.BIL):.2f}")
    ok &= a.mean() > b.mean() and sharpe(tilt, z.BIL) > sharpe(z.mix, z.BIL)
a, b = r.SPY[tom], r.SPY[~tom]; tp = (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))
print(f"pooled t {tp:.1f}; share of SPY's total log return earned on TOM days: {np.log1p(a).sum() / np.log1p(r.SPY).sum():.0%} (TOM = {tom.mean():.0%} of days)")
print("DECISION:", "PASSES" if ok and tp >= 2 else "fails")
