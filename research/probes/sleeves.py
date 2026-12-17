"""P2 sleeve test (pre-registered in docs/2026-10_strategy_research.md). Runs in Actions (Alpaca daily bars)."""
import json, os, math, datetime as dt, urllib.request, urllib.parse
import numpy as np, pandas as pd
H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
SYMS = "SPY QQQ RSP IWM IEF TLT GLD USMV QUAL MTUM BTAL DBMF JEPI QYLD XYLD BIL XLB XLE XLF XLI XLK XLP XLU XLV XLY XLRE".split()
px = {}
for s in SYMS:
    out, tok = [], None
    while True:
        q = dict(timeframe="1Day", start="2016-01-01", end="2026-10-30", limit=10000, adjustment="all", feed="sip")
        if tok: q["page_token"] = tok
        js = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://data.alpaca.markets/v2/stocks/{s}/bars?" + urllib.parse.urlencode(q), headers=H), timeout=60).read())
        out += js.get("bars") or []; tok = js.get("next_page_token")
        if not tok: break
    px[s] = pd.Series({pd.Timestamp(b["t"][:10]): b["c"] for b in out})
P = pd.DataFrame(px).sort_index(); R = P.pct_change()
cd = pd.read_csv("research/results/condor_daily_ror.csv", parse_dates=["date"]).set_index("date")
days = cd.index.intersection(R.index); R = R.reindex(days); P = P.reindex(days)
condor = 0.15 * cd.ror_1pm_ct.reindex(days) + 0.15 * cd.ror_2pm_ct.reindex(days)
bil = R.BIL.fillna(0)
month_end = P.index.to_series().groupby(P.index.to_period("M")).max().values
def monthly(choose):
    """weights chosen at each month end from data up to that close, held from the next day."""
    W = pd.DataFrame(0.0, index=P.index, columns=P.columns); cur = None
    for i, t in enumerate(P.index):
        if cur is not None: W.loc[t] = pd.Series(cur)
        if t in month_end: cur = choose(t)
    return (W.shift(0) * R.fillna(0)).sum(axis=1)
Pfull = pd.DataFrame(px).sort_index(); RF = Pfull.pct_change()
def sma(s, t, n): x = Pfull[s].loc[:t].tail(n); return x.mean()
def ret(s, t, n): x = Pfull[s].loc[:t]; return x.iloc[-1] / x.iloc[-n - 1] - 1 if len(x) > n else np.nan
def rv(s, t, n=20): return RF[s].loc[:t].tail(n).std() * math.sqrt(252)
SECT = "XLB XLE XLF XLI XLK XLP XLU XLV XLY XLRE".split(); CYC = "XLK XLY XLF XLI".split(); DEF = "XLP XLU XLV".split()
eq = lambda names: {n: 1 / len(names) for n in names}
def top3(t):
    r = {s: ret(s, t, 126) for s in SECT}; r = {k: v for k, v in r.items() if not np.isnan(v)}
    return eq(sorted(r, key=r.get)[-3:])
up = lambda t: Pfull.SPY.loc[:t].iloc[-1] > sma("SPY", t, 200)
sleeves = {s: R[s].fillna(0) for s in "BIL SPY QQQ RSP IWM IEF TLT GLD USMV QUAL MTUM BTAL DBMF JEPI QYLD XYLD".split()}
sleeves["60/40 SPY/IEF"] = 0.6 * R.SPY + 0.4 * R.IEF
sleeves["80/20 SPY/GLD"] = 0.8 * R.SPY + 0.2 * R.GLD
sleeves["1/3 SPY/TLT/GLD"] = (R.SPY + R.TLT + R.GLD) / 3
sleeves["T1 trend"] = monthly(lambda t: {"SPY": 1} if up(t) else {"BIL": 1})
sleeves["T2 dual momentum"] = monthly(lambda t: {"SPY": 1} if ret("SPY", t, 252) > ret("BIL", t, 252) else {"IEF": 1})
sleeves["S1 sector momentum"] = monthly(top3)
sleeves["S2 sector regime"] = monthly(lambda t: eq(CYC) if up(t) else eq(DEF))
sleeves["S3 momentum+regime"] = monthly(lambda t: top3(t) if up(t) else eq(DEF))
sleeves["S4 vol regime"] = monthly(lambda t: eq(CYC) if rv("SPY", t) < 0.15 else ({**{d: 0.5 / 3 for d in DEF}, "BIL": 0.5} if rv("SPY", t) > 0.25 else {"SPY": 1}))
def stats(r):
    r = r.dropna()
    if len(r) < 100: return None
    eqc = (1 + r).cumprod(); yrs = len(r) / 252
    return dict(cagr=eqc.iloc[-1] ** (1 / yrs) - 1, vol=r.std() * math.sqrt(252), sharpe=(r.mean() - bil.reindex(r.index).mean()) / r.std() * math.sqrt(252),
                mdd=(eqc / eqc.cummax() - 1).min())
rows = []
for name, s in sleeves.items():
    first = s[s != 0].index.min() if (s != 0).any() else None
    comb = condor + 0.30 * bil + 0.70 * s
    for per, lo, hi in (("dev", "2018-01-01", "2023-12-31"), ("hold", "2024-01-01", "2026-12-31")):
        st = stats(comb[lo:hi][comb[lo:hi].index >= (first or pd.Timestamp(lo))]); so = stats(s[lo:hi][s[lo:hi].index >= (first or pd.Timestamp(lo))])
        if st: rows.append(dict(sleeve=name, per=per, comb_sharpe=st["sharpe"], comb_cagr=st["cagr"], comb_mdd=st["mdd"],
                               sleeve_cagr=so["cagr"] if so else np.nan, sleeve_mdd=so["mdd"] if so else np.nan, corr=s[lo:hi].corr(condor[lo:hi])))
T = pd.DataFrame(rows)
base = T[T.sleeve == "BIL"].set_index("per")
for per in ("dev", "hold"):
    t = T[T.per == per].sort_values("comb_sharpe", ascending=False)
    print(f"::notice::==== {per} ({'2018-23' if per == 'dev' else '2024-26'}) combined account (condor 30% + sleeve 70%) ====")
    for _, r in t.iterrows():
        print(f"::notice::{r.sleeve:20} Sharpe {r.comb_sharpe:5.2f} | CAGR {r.comb_cagr*100:+6.1f}% | maxDD {r.comb_mdd*100:6.1f}% || sleeve alone CAGR {r.sleeve_cagr*100:+5.1f}% DD {r.sleeve_mdd*100:6.1f}% corr w/ condor {r.corr:+.2f}")
ok = []
for name in sleeves:
    d = T[(T.sleeve == name)].set_index("per")
    if not {"dev", "hold"} <= set(d.index) or name == "BIL": continue
    if all(d.loc[p, "comb_sharpe"] > base.loc[p, "comb_sharpe"] and d.loc[p, "comb_mdd"] >= base.loc[p, "comb_mdd"] - 0.05 for p in ("dev", "hold")):
        ok.append((name, d.loc["hold", "comb_sharpe"], d.loc["dev", "comb_sharpe"]))
print("::notice::PASSERS (beat cash on combined Sharpe in both periods, drawdown within +5 pts): " + (", ".join(f"{n} (dev {d:.2f} / hold {h:.2f})" for n, h, d in sorted(ok, key=lambda x: -x[1])) or "none"))
