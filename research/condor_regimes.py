"""
research/condor_regimes.py -- thorough sweep of regime / condition variables vs the live condor (Dec 15 2026, Connor).
All features are known BEFORE entry. Outcome: per-trade return on risk (real SPY quotes, live rules + skips, net of fees).
Each feature is cut into quintiles on the full sample; we compare the WORST-looking quintile in dev (2018-23) with the
other four, then check the SAME quintile in holdout (2024-26). Consistent = same sign, |t| >= 2 in both periods.
~16 features x 2 slots = 32 tests -> ~1-2 'consistent' hits expected by chance at this bar. Descriptive, not a rule.
"""
import os, sys, io, contextlib, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    import condor_weekday as W
b, D = W.b, W.D
g = b.groupby("d"); op = g.open.first(); cl = b[b.tm == "15:55"].groupby("d").close.last(); pc = cl.shift(1)
r1 = np.log(cl).diff()
F = pd.DataFrame(index=cl.index)
F["trend 20d"] = pc / cl.shift(21) - 1
F["trend 60d"] = pc / cl.shift(61) - 1
F["vs 50-day avg"] = pc / cl.rolling(50).mean().shift(1) - 1
F["vs 200-day avg"] = pc / cl.rolling(200).mean().shift(1) - 1
F["drawdown from 1y high"] = pc / cl.rolling(252, min_periods=120).max().shift(1) - 1
F["realised vol 20d"] = r1.rolling(20).std().shift(1)
F["vol expanding (5d/20d)"] = r1.rolling(5).std().shift(1) / r1.rolling(20).std().shift(1)
F["prior day return"] = r1.shift(1)
F["prior day |return|"] = r1.shift(1).abs()
F["prior day range"] = ((g.high.max() - g.low.min()) / op).shift(1) / D.rng20
F["gap at open"] = (op / pc - 1) / D.rng20
F["month"] = pd.Series(F.index.month, index=F.index)
F["day of month"] = pd.Series(F.index.day, index=F.index)
rows = []
for et in ("14:00", "15:00"):
    pre = b[b.tm < et].groupby("d"); pe = b[b.tm == et].groupby("d").open.first()
    G = F.copy()
    G["range so far"] = (pre.high.max() - pre.low.min()) / D.o / D.rng20
    G["move open->entry"] = (pe / op - 1) / D.rng20
    G["|move open->entry|"] = G["move open->entry"].abs()
    G["where in day's range"] = (pe - pre.low.min()) / (pre.high.max() - pre.low.min())
    G["last hour move"] = (pe / b[b.tm == f"{int(et[:2]) - 1}:00"].groupby("d").open.first() - 1).abs() / D.rng20
    s = W.S[et].groupby(level=0).mean()
    for f in G.columns:
        x = G[f].reindex(s.index)
        ok = x.notna()
        if ok.sum() < 300: continue
        q = pd.qcut(x[ok].rank(method="first"), 5, labels=False)
        y = s[ok]; dev = y.index.year <= 2023; hol = ~dev
        means = [y[dev & (q == k)].mean() for k in range(5)]
        worst = int(np.argmin(means))
        def stat(per):
            a = y[per & (q == worst)]; o = y[per & (q != worst)]
            d = a.mean() - o.mean(); t = d / np.sqrt(a.var() / len(a) + o.var() / len(o))
            bl = (a <= -0.5).mean() / max((o <= -0.5).mean(), 1e-9)
            return d, t, bl, len(a)
        dd, td, bld, nd = stat(dev); dh, th, blh, nh = stat(hol)
        best = int(np.argmax(means))
        rows.append(dict(slot="1pm CT" if et == "14:00" else "2pm CT", feature=f, worst_q=worst + 1,
                         dev=f"{dd*100:+5.1f}pt t{td:+.1f} BL x{bld:.1f}", hold=f"{dh*100:+5.1f}pt t{th:+.1f} BL x{blh:.1f} n{nh}",
                         consistent=(np.sign(dd) == np.sign(dh)) and abs(td) >= 2 and abs(th) >= 2,
                         partial=(np.sign(dd) == np.sign(dh)) and abs(td) >= 1.5 and abs(th) >= 1.5))
R = pd.DataFrame(rows)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 40)
print(R.to_string(index=False))
print(f"\n{len(R)} tests; consistent (|t|>=2 both periods): {int(R.consistent.sum())}; partial (|t|>=1.5 both): {int(R.partial.sum())}")
