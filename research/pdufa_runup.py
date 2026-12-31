"""
research/pdufa_runup.py -- the biotech run-up into known FDA decision dates (Dec 30, 2026; Connor: "Let's look").
PRE-REGISTERED.
Events: PDUFA dates mentioned in company SEC filings (research data biotech/pdufa_mentions.parquet, 2016-2026), one per
(company, date), kept only if FIRST mentioned >= 35 days before the date (publicly known in advance); same-ticker events
within 30 days merged. Prices: daily closes (listed + delisted, split-adjusted -> returns only; liquidity filter on
dollar volume, which reverse splits don't distort).
Trade: buy at the close ~30 calendar days before the PDUFA date (last trading day <= D-30), sell at the close of the last
trading day BEFORE the date -- never hold through the decision. Excess vs XBI. Cost 0.6% round trip.
Liquidity: median dollar volume over the 20 days before entry >= $1M.
PASS (both 2016-20 and 2021-26): mean excess after cost >= +3%, t >= 2, median excess > 0; AND the safer exit
(3 trading days before the date, guards against early decisions leaking in) also has mean excess > 0 in both.
"""
import glob, re
import numpy as np, pandas as pd
RD = "/tmp/claude-0/rdata/rd"
p = pd.read_parquet(f"{RD}/biotech/pdufa_mentions.parquet")
p["filed"] = pd.to_datetime(p.filed, errors="coerce"); p["D"] = pd.to_datetime(p.pdufa_date, errors="coerce")
p["tk"] = p.company.str.extract(r"\(([A-Z][A-Z.\-]{0,5})\)")[0]
p = p.dropna(subset=["filed", "D", "tk"])
ev = p.groupby(["cik", "tk", "D"], as_index=False).filed.min()
ev = ev[(ev.D - ev.filed).dt.days >= 35].sort_values(["tk", "D"])
ev = ev[ev.groupby("tk").D.diff().dt.days.fillna(999) > 30]
ev = ev[(ev.D >= "2016-03-01") & (ev.D <= "2026-12-15")]
syms = set(ev.tk) | {"XBI"}
parts = []
for f in sorted(glob.glob(f"{RD}/daily/*ohlcv_20*.parquet")):
    x = pd.read_parquet(f, columns=["symbol", "date", "close", "volume"]); parts.append(x[x.symbol.isin(syms)])
px = pd.concat(parts); px["date"] = pd.to_datetime(px.date).dt.tz_localize(None).dt.normalize()
px = px.drop_duplicates(["symbol", "date"]).sort_values("date")
S = {s: g.set_index("date") for s, g in px.groupby("symbol")}
X = S["XBI"].close
rows, miss = [], 0
for e in ev.itertuples():
    g = S.get(e.tk)
    if g is None: miss += 1; continue
    c = g.close; idx = c.index
    ent = idx[idx <= e.D - pd.Timedelta(days=30)]; pre = idx[idx < e.D]; post = idx[idx >= e.D]
    if len(ent) < 21 or len(pre) < 3 or len(post) < 5 or ent[-1] <= e.filed: miss += 1; continue
    t0, t1, t3, t5 = ent[-1], pre[-1], pre[-3], post[min(4, len(post) - 1)]
    if (t1 - t0).days < 20: miss += 1; continue
    dv = (g.close * g.volume).loc[:t0].iloc[-20:].median()
    if dv < 1e6: continue
    xr = lambda a, b: (c[b] / c[a] - 1) - (X.asof(b) / X.asof(a) - 1)
    rows.append(dict(tk=e.tk, D=e.D, run=xr(t0, t1) - 0.006, run3=xr(t0, t3) - 0.006, post=xr(t1, t5), raw=c[t1] / c[t0] - 1))
R = pd.DataFrame(rows)
print(f"events: {len(ev)} known >=35 days ahead; {len(R)} tradeable (liquid, priced); {miss} unpriced/too short")
ok = True
for lab, sel in (("2016-20", R.D.dt.year <= 2020), ("2021-26", R.D.dt.year >= 2021)):
    z = R[sel]; t = z.run.mean() / z.run.std() * np.sqrt(len(z))
    print(f"{lab}: n {len(z)} | run-up vs XBI after cost: mean {z.run.mean()*100:+.2f}% (t {t:.1f}), median {z.run.median()*100:+.2f}%, "
          f"win {(z.run > 0).mean():.0%} | safer exit (D-3) {z.run3.mean()*100:+.2f}% | through the decision (D-1 -> D+5) {z.post.mean()*100:+.2f}% median {z.post.median()*100:+.2f}%")
    ok &= z.run.mean() >= 0.03 and t >= 2 and z.run.median() > 0 and z.run3.mean() > 0
print("by year (mean run-up, n):", " ".join(f"{y}:{g.run.mean()*100:+.1f}%({len(g)})" for y, g in R.groupby(R.D.dt.year)))
print("DECISION:", "PASSES" if ok else "fails")
