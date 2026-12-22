"""
research/xsp_ideas.py -- two reason-based ideas on the live XSP 1pm trade (Dec 22, 2026; Connor: "we have to find it").
Same data, settlement, fills (mid - 0.01), fees and periods as xsp_search.py (DEV 2024-01..2025-06, A 2025-07..2026-12,
B 2019-23). Reference = the live rule: CONDOR k 0.5 / 0.5, $2 wings, skip SPY range >= 1.4.

PRE-REGISTERED (written before any result; no grid search):
  H1 IRON BUTTERFLY -- sell the ATM call and put (strike = spot rounded), buy wings +/- w, w in {$2, $3}, same skip.
     Reason: if the over-pricing of the day's move is largest at the money, a butterfly collects more of it per $ risked.
     PASSES if (for either w) mean return on risk >= +3% in DEV and A, >= 0 in B, AND above the live condor in all three.
  H2 SKIP FOMC DAYS -- the Fed statement lands at 14:00 ET, the exact entry minute (decision days 2019-2026, hard-coded).
     PASSES (adopt) if the live rule's FOMC-day trades average < 0 in each of DEV+A combined and B.
Aggregates only.
"""
import os, sys
import numpy as np, pandas as pd
RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
T14, T15 = 14 * 3600000, 15 * 3600000
SLOT15 = False
FOMC = set(pd.to_datetime("""2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-03-03 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09""".split()))
def main():
    X = pd.read_parquet(f"{RAW}/xsp_1m.parquet"); X["d"] = pd.to_datetime(X.d)
    for f in ("xsp_db.parquet", "xsp_db15.parquet"):
        if os.path.exists(f"{RAW}/{f}"):
            Z = pd.read_parquet(f"{RAW}/{f}"); Z["d"] = pd.to_datetime(Z.d)
            have = set(zip(X.d, X.ms))                      # Dec 21 fix: skip only (day, minute) books already present
            X = pd.concat([X, Z[[(d, m) not in have for d, m in zip(Z.d, Z.ms)]]], ignore_index=True)
    X = X.drop_duplicates(["d", "ms", "strike", "right"])
    if SLOT15:
        X = X.assign(ms=np.where(X.ms == T15, T14, np.where(X.ms == T14, -1, X.ms)))   # score the 15:00 book as "entry"
    X = X[X.ms.isin([T14, T15]) & (X.ask > 0) & (X.ask >= X.bid) & (X.bid >= 0)]
    cov = X[X.ms == T14].groupby(X.d.dt.year).d.nunique()
    print("::notice::entry-book days by year: " + ", ".join(f"{y}: {n}" for y, n in cov.items()))
    sb = pd.read_parquet(f"{RD}/results/spy_15m_raw_2016.parquet"); sb["d"] = pd.to_datetime(sb.ts.dt.date); sb["tm"] = sb.ts.dt.strftime("%H:%M")
    spy_cl = sb.groupby("d").close.last(); spy14 = sb[sb.tm == "14:00"].set_index("d").open; spy15 = sb[sb.tm == "15:00"].set_index("d").open
    f5 = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    f5["ts"] = pd.to_datetime(f5.ts); f5["d"] = f5.ts.dt.normalize(); f5["tm"] = f5.ts.dt.strftime("%H:%M")
    f5 = f5[(f5.tm >= "09:30") & (f5.tm < "16:00")]
    gg = f5.groupby("d"); DD = pd.DataFrame({"o": gg.open.first(), "h": gg.high.max(), "l": gg.low.min()})
    rng20 = ((DD.h - DD.l) / DD.o).shift(1).rolling(20, min_periods=15).mean()
    pr = f5[f5.tm < ("15:00" if SLOT15 else "14:00")].groupby("d"); rr = (pr.high.max() - pr.low.min()) / DD.o / rng20


    recs = []
    for d, dq in X.groupby("d"):
        if not rr.get(d, np.nan) < 1.4:
            continue
        B = {(int(t), round(float(k), 3), r): (b, a) for t, k, r, b, a in zip(dq.ms, dq.strike, dq.right, dq.bid, dq.ask)}
        def spot(t):
            ks = sorted({k for (tt, k, r) in B if tt == t and (t, k, "C") in B and (t, k, "P") in B})
            par = [(k, k + sum(B[(t, k, "C")]) / 2 - sum(B[(t, k, "P")]) / 2) for k in ks]
            return min(par, key=lambda x: abs(x[0] - x[1]))[1] if par else None
        S = spot(T14)
        if S is None or d not in spy_cl.index:
            continue
        a = float(round(S))
        if (T14, a, "C") not in B or (T14, a, "P") not in B:
            continue
        M = sum(B[(T14, a, "C")]) / 2 + sum(B[(T14, a, "P")]) / 2
        p15 = spot(T15)
        if p15 is not None and d in spy15.index:
            settle = float(spy_cl[d]) * p15 / float(spy15[d])
        elif d in spy14.index:
            settle = float(spy_cl[d]) * S / float(spy14[d])
        else:
            continue
        q = lambda k, r: B.get((T14, float(k), r))
        def score(legs, w, hi):
            qq = [q(k, r) for k, r, _ in legs]
            if any(x is None for x in qq):
                return None
            mid = sum(-s * sum(x) / 2 for x, (_, _, s) in zip(qq, legs))
            if not (0.05 <= mid <= hi) or any(x[0] <= 0 for x, (_, _, s) in zip(qq, legs) if s < 0):
                return None
            cr = mid - 0.01
            pay = sum(-s * (max(settle - k, 0) if r == "C" else max(k - settle, 0)) for k, r, s in legs)
            return max((cr - pay) / (w - cr), -1) - 2.21 / (100 * (w - cr))
        ps, cs = round(S - 0.5 * M), round(S + 0.5 * M)
        res = {"live": score([(ps, "P", -1), (ps - 2, "P", 1), (cs, "C", -1), (cs + 2, "C", 1)], 2, 1.2)}
        for w in (2, 3):
            res[f"fly{w}"] = score([(a, "P", -1), (a - w, "P", 1), (a, "C", -1), (a + w, "C", 1)], w, 0.95 * w)
        recs.append(dict(d=d, fomc=d in FOMC, **res))
    R = pd.DataFrame(recs)
    R["per"] = np.where(R.d < "2024-01-01", "B", np.where(R.d < "2025-07-01", "DEV", "A"))
    print(f"::notice::{len(R)} XSP days scored ({R.d.min():%Y-%m-%d}..{R.d.max():%Y-%m-%d}), {int(R.fomc.sum())} FOMC days")
    st = lambda x: f"{x.mean()*100:+.1f}% (n {x.count()}, win {(x > 0).mean()*100:.0f}%)" if x.count() else "n 0"
    print("::notice::H1 -- per trade, same days where each structure prices:")
    m = {}
    for v in ("live", "fly2", "fly3"):
        for p in ("DEV", "A", "B"):
            m[(v, p)] = R[R.per == p][v].mean()
        print(f"::notice::  {v:5} DEV {st(R[R.per=='DEV'][v])} | A {st(R[R.per=='A'][v])} | B {st(R[R.per=='B'][v])}")
    for v in ("fly2", "fly3"):
        ok = m[(v, "DEV")] >= 0.03 and m[(v, "A")] >= 0.03 and m[(v, "B")] >= 0 and all(m[(v, p)] > m[("live", p)] for p in ("DEV", "A", "B"))
        print(f"::notice::DECISION H1 {v}: {'PASSES' if ok else 'fails'}")
    print("::notice::H2 -- live rule on FOMC days vs other days:")
    for lab, sel in (("DEV+A 2024-26", R.per != "B"), ("B 2019-23", R.per == "B")):
        f, o = R[sel & R.fomc].live, R[sel & ~R.fomc].live
        print(f"::notice::  {lab}: FOMC days {st(f)} | other days {st(o)}")
    ok2 = R[(R.per != "B") & R.fomc].live.mean() < 0 and R[(R.per == "B") & R.fomc].live.mean() < 0
    print(f"::notice::DECISION H2 (skip FOMC days): {'ADOPT' if ok2 else 'no change'}")
    for v in ("fly2", "fly3"):
        print(f"::notice::  {v} on FOMC days 2019-26: {st(R[R.fomc][v])}")

    # Dec 22 add-on (Connor: "What if we paired a condor with a butterfly?") -- PRE-REGISTERED before running:
    # MIX = condor + $2 butterfly, equal $ at risk (per-trade return = average of the two, days where both price).
    # PASSES if MIX account growth beats the condor alone at BOTH the 15% stake and each one's own Kelly stake, in A and B.
    Z = R.dropna(subset=["live", "fly2"]).copy(); Z["mix"] = (Z.live + Z.fly2) / 2
    print(f"::notice::MIX -- {len(Z)} days where both price; same-day correlation condor vs butterfly {Z.live.corr(Z.fly2):+.2f}")
    def g(x, f):
        yrs = max((x.index.max() - x.index.min()).days / 365.25, 0.1); return np.expm1(np.log1p(f * x.clip(lower=-1)).sum() / yrs)
    def kelly(x):
        grid = np.arange(0.01, 0.61, 0.01); return grid[int(np.argmax([np.log1p(f * x).sum() for f in grid]))]
    ok = True
    for p_ in ("DEV", "A", "B"):
        zz = Z[Z.per == p_].set_index("d"); line = []
        for v in ("live", "fly2", "mix"):
            x = zz[v]; kf = kelly(x)
            line.append(f"{v} {x.mean()*100:+.1f}%/trade, 15% {g(x, .15)*100:+.0f}%/yr, Kelly {kf*100:.0f}% -> {g(x, kf)*100:+.0f}%/yr")
        print(f"::notice::  {p_}: " + " | ".join(line))
        if p_ != "DEV":
            ok &= g(zz.mix, .15) > g(zz.live, .15) and g(zz.mix, kelly(zz.mix)) > g(zz.live, kelly(zz.live))
    print(f"::notice::DECISION MIX: {'PASSES' if ok else 'fails'}")
    yb = R.groupby(R.d.dt.year)[["live", "fly2"]].agg(["mean", "count"])
    print("::notice::by year (per trade): " + " | ".join(f"{y}: condor {r[('live','mean')]*100:+.1f}% / fly {r[('fly2','mean')]*100:+.1f}% (n {int(r[('fly2','count')])})" for y, r in yb.iterrows()))


if __name__ == "__main__":
    main()
