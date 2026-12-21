"""
research/xsp_search.py (MODE=15: the same pre-registered search, grid, periods and bar for the 15:00 ET / 2pm-CT entry,
added Dec 21) -- parameter search for a consistent XSP 1pm-CT credit trade (Dec 19, 2026; Connor: "find a
solution to XSP that will get us to SPX capital ... find the parameters that give it the consistency it needs").

PRE-REGISTERED (written before any result):
  data      XSP same-day quotes at 14:00 ET: ThetaData (2019-2026, cached) + Databento (Jul 2024 - Apr 2026, cached).
            Settlement: SPY close x XSP/SPY ratio (15:00 if quoted, else 14:00) -- the same estimate for every variant
            (measured bias ~0.3 pts/trade against short options). Fees $2.21 per 4-leg condor, $1.105 per 2-leg spread.
            Entry at mid - 0.01 (measured on live fills). The live code's quote guards apply.
  grid      structure: CONDOR (both sides) | PUT spread only | CALL spread only
            k_put, k_call in {0.5, 0.75, 1.0, 1.25, 1.5} (short strike = spot -/+ k x ATM straddle, rounded to $1)
            wing in {1, 2, 3} dollars; range skip in {none, 1.4, 1.2, 1.0} (SPY range so far vs 20-day mean)
            -> 300 condor + 60 put + 60 call = 420 variants
  select    on DEV = 2024-01 .. 2025-06 ONLY: the variant with the highest mean return on risk per trade, among
            variants with >= 120 dev trades
  judge     HOLDOUT A = 2025-07 .. 2026-10 (never used for selection); HOLDOUT B = 2019-01 .. 2023-12
  pass      the selected variant passes only if HOLDOUT A mean >= +3% per trade AND HOLDOUT B mean >= 0.
            Also reported: dev vs holdout for the top 10 (how much the dev winners shrink), the share of all 420 variants
            positive in each period, and the selected variant's account growth at 5 / 10 / 15% stake.
Aggregates only.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
T14, T15 = 14 * 3600000, 15 * 3600000
SLOT15 = os.environ.get("MODE") == "15"     # Dec 21: same pre-registered search for the 15:00 ET (2pm CT) entry
KS = (0.5, 0.75, 1.0, 1.25, 1.5); WINGS = (1, 2, 3); CUTS = (None, 1.4, 1.2, 1.0)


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

    variants = [("C", kp, kc, w) for kp in KS for kc in KS for w in WINGS] + [("P", k, None, w) for k in KS for w in WINGS] + [("K", None, k, w) for k in KS for w in WINGS]
    recs, miss = [], {}
    for d, dq in X.groupby("d"):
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
        elif SLOT15 and d in spy15.index:                      # entry book is the 15:00 one: ratio at 15:00
            settle = float(spy_cl[d]) * S / float(spy15[d])
        elif not SLOT15 and d in spy14.index:
            settle = float(spy_cl[d]) * S / float(spy14[d])
        else:
            continue
        q = lambda k, r: B.get((T14, float(k), r))
        res = {}
        for v in variants:
            st, kp, kc, w = v
            legs = []
            if st in ("C", "P"):
                ps = round(S - kp * M); legs += [(ps, "P", -1), (ps - w, "P", 1)]
            if st in ("C", "K"):
                cs = round(S + kc * M); legs += [(cs, "C", -1), (cs + w, "C", 1)]
            qq = [q(k, r) for k, r, _ in legs]
            if any(x is None for x in qq):
                continue
            mid = sum(-s * sum(x) / 2 for x, (_, _, s) in zip(qq, legs))
            if not (0.05 <= mid <= 0.60 * w) or any(x[0] <= 0 for x, (_, _, s) in zip(qq, legs) if s < 0):
                continue
            cr = mid - 0.01
            pay = sum(-s * (max(settle - k, 0) if r == "C" else max(k - settle, 0)) for k, r, s in legs)
            fee = 2.21 if st == "C" else 1.105
            res[v] = max((cr - pay) / (w - cr), -1) - fee / (100 * (w - cr))
        recs.append((d, rr.get(d, np.nan), res))
    if not res:
        miss[("no variant priced")] = miss.get("no variant priced", 0) + 1
    print(f"::notice::days with no priced variant: {miss}")
    print(f"::notice::{len(recs)} XSP days scored ({recs[0][0]:%Y-%m-%d}..{recs[-1][0]:%Y-%m-%d})")
    rows = []
    for d, r_, res in recs:
        for v, x in res.items():
            for cut in CUTS:
                if cut is None or (r_ == r_ and r_ < cut):
                    rows.append((d, v + (cut,), x))
    R = pd.DataFrame(rows, columns=["d", "v", "ror"])
    per = np.where(R.d < "2024-01-01", "B", np.where(R.d < "2025-07-01", "DEV", "A"))
    R["per"] = per
    S_ = R.groupby(["v", "per"]).ror.agg(["mean", "count"]).unstack("per")
    S_.columns = [f"{a}_{b}" for a, b in S_.columns]
    S_ = S_[S_["count_DEV"] >= 120]
    name = lambda v: (("CONDOR" if v[0] == "C" else "PUT" if v[0] == "P" else "CALL") + (f" kp{v[1]}" if v[1] else "") + (f" kc{v[2]}" if v[2] else "")
                      + f" wing${v[3]}" + (f" skip>={v[4]}" if v[4] else " no-skip"))
    for p in ("DEV", "A", "B"):
        print(f"::notice::share of variants positive in {p}: {(S_[f'mean_{p}'] > 0).mean()*100:.0f}% (of {S_[f'mean_{p}'].notna().sum()})")
    top = S_.sort_values("mean_DEV", ascending=False).head(10)
    for v, r in top.iterrows():
        print(f"::notice::top dev: {name(v):42} DEV {r.mean_DEV*100:+5.1f}% (n {r.count_DEV:.0f}) | HOLDOUT A {r.mean_A*100:+5.1f}% (n {r.count_A:.0f}) | HOLDOUT B {r.mean_B*100:+5.1f}% (n {r.count_B:.0f})")
    best = top.index[0]; b = top.iloc[0]
    ok = b.mean_A >= 0.03 and b.mean_B >= 0
    print(f"::notice::SELECTED (dev only): {name(best)} -> HOLDOUT A {b.mean_A*100:+.1f}%/trade, HOLDOUT B {b.mean_B*100:+.1f}%/trade -> "
          f"{'PASSES' if ok else 'FAILS'} the pre-registered bar (A >= +3%, B >= 0)")
    corr = S_[["mean_DEV", "mean_A"]].dropna().corr(method="spearman").iloc[0, 1]
    print(f"::notice::does dev ranking predict holdout? rank corr across variants DEV vs A: {corr:+.2f}")
    sel = R[R.v == best].set_index("d").ror
    stake_table(sel, pd.to_datetime(pd.Series(sorted(set(R.d)))))
    days = pd.Series(1.0, index=pd.to_datetime(sorted(set(R.d))))
    for p, lo, hi in (("HOLDOUT A", "2025-07-01", "2026-12-31"), ("HOLDOUT B", "2019-01-01", "2023-12-31")):
        x = sel[(sel.index >= lo) & (sel.index <= hi)]; idx = days[(days.index >= lo) & (days.index <= hi)].index
        yrs = max((idx.max() - idx.min()).days / 365.25, 0.1)
        print(f"::notice::{p} growth for the selected variant: " + " | ".join(
            f"{int(st*100)}%/trade {((1 + st * x).prod() ** (1 / yrs) - 1) * 100:+.0f}%/yr" for st in (0.05, 0.10, 0.15)) + f" ({len(x)} trades)")


def stake_table(sel, all_days):
    """Dec 19 (Connor: "what is the optimal stake... did you test 30%?"): growth by stake per period + the growth-
    maximising (Kelly) stake, with drawdown. Stake = share of the account at risk per trade."""
    for p, lo, hi in (("DEV 2024-01..2025-06", "2024-01-01", "2025-06-30"), ("HOLDOUT A 2025-07..2026-10", "2025-07-01", "2026-12-31"),
                      ("HOLDOUT B 2019-23", "2019-01-01", "2023-12-31"), ("ALL 2024-26", "2024-01-01", "2026-12-31")):
        x = sel[(sel.index >= lo) & (sel.index <= hi)]
        idx = all_days[(all_days >= lo) & (all_days <= hi)]
        yrs = max((idx.max() - idx.min()).days / 365.25, 0.1)
        grid = np.arange(0.01, 0.61, 0.01)
        lg = [np.log1p(st * x).sum() for st in grid]; kel = grid[int(np.argmax(lg))]
        line = []
        for st in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
            eq = (1 + st * x).cumprod(); dd = (eq / eq.cummax() - 1).min()
            line.append(f"{int(st*100)}%: {(eq.iloc[-1] ** (1 / yrs) - 1) * 100:+.0f}%/yr (DD {dd*100:.0f}%)")
        print(f"::notice::STAKES {p} ({len(x)} trades): Kelly-optimal {kel*100:.0f}% | " + " | ".join(line))


if __name__ == "__main__":
    main()
