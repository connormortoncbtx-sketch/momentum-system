"""SPY vs 80/20 SPY/GLD, finer (Dec 16): monthly-rebalanced mixes 100/0, 90/10, 80/20, 70/30; 2016-2026; by year,
drawdowns, recovery, worst month, bad-market behaviour; and inside the account next to the condor."""
import json, os, math, urllib.request, urllib.parse
import numpy as np, pandas as pd
H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
def bars(s):
    out, tok = [], None
    while True:
        q = dict(timeframe="1Day", start="2016-01-01", end="2026-12-15", limit=10000, adjustment="all", feed="sip")
        if tok: q["page_token"] = tok
        js = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://data.alpaca.markets/v2/stocks/{s}/bars?" + urllib.parse.urlencode(q), headers=H), timeout=60).read())
        out += js.get("bars") or []; tok = js.get("next_page_token")
        if not tok: break
    return pd.Series({pd.Timestamp(b["t"][:10]): b["c"] for b in out})
P = pd.DataFrame({s: bars(s) for s in ("SPY", "GLD", "BIL")}).dropna(); R = P.pct_change().dropna()
def mix(w):                       # monthly rebalance to w SPY / 1-w GLD
    v, out, a, g = 1.0, [], w, 1 - w; last_m = None
    for t, r in R.iterrows():
        if last_m is not None and t.month != last_m: a, g = w * v, (1 - w) * v
        a *= 1 + r.SPY; g *= 1 + r.GLD; nv = a + g; out.append(nv / v - 1); v = nv; last_m = t.month
    return pd.Series(out, index=R.index)
M = {f"{int(w*100)}/{int(round((1-w)*100))}": mix(w) for w in (1.0, 0.9, 0.8, 0.7)}
bil = R.BIL
def st(r):
    eq = (1 + r).cumprod(); yrs = len(r) / 252; dd = eq / eq.cummax() - 1
    under = (dd < 0).astype(int); runs = under.groupby((under != under.shift()).cumsum()).sum(); longest = runs.max()
    mo = (1 + r).resample("ME").prod() - 1
    return dict(cagr=eq.iloc[-1] ** (1 / yrs) - 1, vol=r.std() * math.sqrt(252), sharpe=(r.mean() - bil.reindex(r.index).mean()) / r.std() * math.sqrt(252),
                mdd=dd.min(), longest_under=int(longest), worst_month=mo.min(), up_months=(mo > 0).mean())
for per, lo, hi in (("2016-26 (all)", "2016", "2026"), ("2018-23", "2018", "2023"), ("2024-26", "2024", "2026")):
    print(f"::notice::==== {per} ====")
    for k, r in M.items():
        s = st(r[lo:hi]); print(f"::notice::{k:6} CAGR {s['cagr']*100:+5.1f}% | vol {s['vol']*100:4.1f}% | Sharpe {s['sharpe']:.2f} | maxDD {s['mdd']*100:6.1f}% | "
                                f"longest underwater {s['longest_under']} days | worst month {s['worst_month']*100:+.1f}% | up months {s['up_months']*100:.0f}%")
yr = pd.DataFrame({k: (1 + r).groupby(r.index.year).prod() - 1 for k, r in M.items()})
print("::notice::by calendar year (100/0 vs 80/20): " + " | ".join(f"{y}: {yr.loc[y,'100/0']*100:+.0f}% vs {yr.loc[y,'80/20']*100:+.0f}%" for y in yr.index))
# bad markets: SPY's worst 10% of months
mo = pd.DataFrame({k: (1 + r).resample("ME").prod() - 1 for k, r in M.items()})
bad = mo["100/0"] <= mo["100/0"].quantile(0.10)
print(f"::notice::SPY's worst 10% of months ({bad.sum()}): avg SPY {mo.loc[bad,'100/0'].mean()*100:+.1f}% vs 80/20 {mo.loc[bad,'80/20'].mean()*100:+.1f}%; "
      f"gold alone {((1+R.GLD).resample('ME').prod()-1)[bad].mean()*100:+.1f}%; corr SPY-GLD daily {R.SPY.corr(R.GLD):+.2f}")
named = {"2018 Q4": ("2018-10-01", "2018-12-24"), "2020 Covid crash": ("2020-02-19", "2020-03-23"), "2022 bear": ("2022-01-03", "2022-10-12"),
         "2025 Apr tariff drop": ("2025-04-01", "2025-04-08")}
for n, (a, b) in named.items():
    seg = {k: (1 + r[a:b]).prod() - 1 for k, r in M.items()}
    print(f"::notice::{n}: " + " | ".join(f"{k} {v*100:+.1f}%" for k, v in seg.items()))
cd = pd.read_csv("research/results/condor_daily_ror.csv", parse_dates=["date"]).set_index("date")
days = cd.index.intersection(R.index); condor = 0.15 * cd.ror_1pm_ct.reindex(days) + 0.15 * cd.ror_2pm_ct.reindex(days)
for k in ("100/0", "80/20"):
    comb = condor + 0.30 * bil.reindex(days) + 0.70 * M[k].reindex(days)
    for per, lo, hi in (("2018-23", "2018", "2023"), ("2024-26", "2024", "2026")):
        c = comb[lo:hi]; print(f"::notice::with condor, {k} {per}: Sharpe {(c.mean()-bil.reindex(c.index).mean())/c.std()*math.sqrt(252):.2f}")
