"""
research/sp500_adds.py -- front-running S&P 500 additions (Dec 30, 2026; Connor: "let's try them all").
PRE-REGISTERED: month-end cohorts 2018-01 .. 2026-08 (moonshot2 universe: listed + delisted, ETFs out, raw price >= $1).
Candidates = NOT an S&P 500 member at that date (members = current list with 'Date added' before it -- members later
removed are missing, a known gap), raw price >= $5, latest-quarter net income > 0 (index profitability rule, simplified),
ranked by market cap (raw price x shares outstanding, point-in-time). Basket = top 20, equal weight, rebalanced monthly,
0.2% cost a month. Hit = added to the index within the next 3 months.
PASS: beats SPY by >= 5 points a year (compounded) in BOTH 2018-21 and 2022-26, AND hit rate >= 3x the base rate of the
top-200 eligible non-members.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("RESEARCH_DATA", "/tmp/claude-0/rdata/rd")
import moonshot2 as M2
D, _ = M2.build()
cur = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "sp500_current.csv"))
cur["added"] = pd.to_datetime(cur["Date added"], errors="coerce"); cur["Symbol"] = cur.Symbol.str.replace(".", "-", regex=False)
added = dict(zip(cur.Symbol, cur.added)); added.update({k.replace("-", "."): v for k, v in added.items()})
D = D[D.date >= "2018-01-01"].copy()
D["member"] = [added.get(s, pd.NaT) <= d if pd.notna(added.get(s, pd.NaT)) else False for s, d in zip(D.sym, D.date)]
D["hit"] = [pd.notna(added.get(s, pd.NaT)) and d < added[s] <= d + pd.DateOffset(months=3) for s, d in zip(D.sym, D.date)]
E = D[(~D.member) & (D.rawpx >= 5) & (D.roa > 0) & D.lmcap.notna() & D.fwd1.notna()]
rows = []
for d, g in E.groupby("date"):
    g = g.sort_values("lmcap", ascending=False); top, t200 = g.head(20), g.head(200)
    rows.append(dict(date=d, r=top.fwd1.mean() - 0.002, spy=g.spy1.iloc[0], hit=top.hit.mean(), base=t200.hit.mean(), mc=float(np.exp(top.lmcap.median()) / 1e9)))
R = pd.DataFrame(rows).set_index("date")
ok = True
for lab, sel in (("2018-21", R.index.year <= 2021), ("2022-26", R.index.year >= 2022)):
    z = R[sel]; yrs = len(z) / 12
    g, s = np.prod(1 + z.r) ** (1 / yrs) - 1, np.prod(1 + z.spy) ** (1 / yrs) - 1
    print(f"{lab}: next-in-line top 20 {g*100:+.1f}%/yr vs SPY {s*100:+.1f}%/yr | added within 3 months: {z.hit.mean():.1%} of picks vs {z.base.mean():.1%} of the top 200 ({z.hit.mean() / max(z.base.mean(), 1e-9):.1f}x) | median pick ~${z.mc.median():.0f}B")
    ok &= g - s >= 0.05 and z.hit.mean() >= 3 * z.base.mean()
print("additions in data window:", int(cur[(cur.added >= "2018-01-01")].shape[0]))
print("DECISION:", "PASSES" if ok else "fails")
