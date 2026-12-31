"""
research/pdufa_announce.py -- the weeks right after a PDUFA date is first made public (Dec 30, 2026; Connor's follow-up).
PRE-REGISTERED. Same events/prices/filters as pdufa_runup.py, but the clock starts at the FIRST filing that mentions the date.
Primary set: events whose first mention is an 8-K (closest to the actual announcement). Secondary: all first mentions.
Trade: buy at the close of the first trading day AFTER the filing date (the announcement-day reaction is not tradeable,
reported separately), hold 20 trading days or to the last trading day before the decision, whichever comes first.
Excess vs XBI, 0.6% round-trip cost, median dollar volume >= $1M.
PASS (primary set, both 2016-20 and 2021-26): mean excess after cost >= +3%, t >= 2, median > 0.
"""
import glob
import numpy as np, pandas as pd
RD = "/tmp/claude-0/rdata/rd"
p = pd.read_parquet(f"{RD}/biotech/pdufa_mentions.parquet")
p["filed"] = pd.to_datetime(p.filed, errors="coerce"); p["D"] = pd.to_datetime(p.pdufa_date, errors="coerce")
p["tk"] = p.company.str.extract(r"\(([A-Z][A-Z.\-]{0,5})\)")[0]
p = p.dropna(subset=["filed", "D", "tk"]).sort_values("filed")
ev = p.groupby(["cik", "tk", "D"], as_index=False).first()[["tk", "D", "filed", "form"]]
ev = ev[(ev.D - ev.filed).dt.days >= 10].sort_values(["tk", "filed"])
ev = ev[ev.groupby("tk").filed.diff().dt.days.fillna(999) > 30]
ev = ev[(ev.filed >= "2016-01-05") & (ev.filed <= "2026-11-15")]
syms = set(ev.tk) | {"XBI"}
parts = []
for f in sorted(glob.glob(f"{RD}/daily/*ohlcv_20*.parquet")):
    x = pd.read_parquet(f, columns=["symbol", "date", "close", "volume"]); parts.append(x[x.symbol.isin(syms)])
px = pd.concat(parts); px["date"] = pd.to_datetime(px.date).dt.tz_localize(None).dt.normalize()
px = px.drop_duplicates(["symbol", "date"]).sort_values("date")
S = {s: g.set_index("date") for s, g in px.groupby("symbol")}; X = S["XBI"].close
rows = []
for e in ev.itertuples():
    g = S.get(e.tk)
    if g is None: continue
    c = g.close; idx = c.index
    before = idx[idx < e.filed]; on = idx[idx >= e.filed]; after = idx[idx > e.filed]
    if len(before) < 20 or len(after) < 3: continue
    t0 = after[0]; pre = idx[(idx < e.D) & (idx > t0)]
    if len(pre) < 2: continue
    t1 = pre[min(19, len(pre) - 1)]
    dv = (g.close * g.volume).loc[:t0].iloc[-20:].median()
    if dv < 1e6: continue
    xr = lambda a, b: (c[b] / c[a] - 1) - (X.asof(b) / X.asof(a) - 1)
    rows.append(dict(tk=e.tk, filed=e.filed, k8=e.form.startswith("8-K"), r=xr(t0, t1) - 0.006, day0=xr(before[-1], on[0])))
R = pd.DataFrame(rows)
ok = True
for name, Z in (("PRIMARY: first mention in an 8-K", R[R.k8]), ("all first mentions", R)):
    print(name)
    for lab, sel in (("2016-20", Z.filed.dt.year <= 2020), ("2021-26", Z.filed.dt.year >= 2021)):
        z = Z[sel]; t = z.r.mean() / z.r.std() * np.sqrt(len(z))
        print(f"  {lab}: n {len(z)} | announcement day {z.day0.mean()*100:+.2f}% (median {z.day0.median()*100:+.2f}%) | "
              f"next ~4 weeks vs XBI after cost: mean {z.r.mean()*100:+.2f}% (t {t:.1f}), median {z.r.median()*100:+.2f}%, win {(z.r > 0).mean():.0%}")
        if name.startswith("PRIMARY"): ok &= z.r.mean() >= 0.03 and t >= 2 and z.r.median() > 0
print("DECISION:", "PASSES" if ok else "fails")
