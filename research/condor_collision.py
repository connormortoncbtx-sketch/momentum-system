"""
research/condor_collision.py -- the 3pm-ET slot's strike-collision rule (Dec 17, 2026; Connor: "can we backtest before
we make a decision?").

Live since Dec 14: when the 3pm slot's SHORT strike lands on a strike the 2pm slot holds LONG (its wing), the side is
moved one strike further out (put down / call up), because Alpaca can't partly close a position inside a multi-leg
order. When the held long and the new short have the same size the leg can simply sell_to_close it, so the TESTED
strikes are placeable. Question: on collision days, which is better -- tested strikes (A) or shifted (B)?

PRE-REGISTERED (written before any result):
  data      ThetaData SPY same-day quotes, 15-minute grid, 2018 - Oct 2026 (quotes days only; RAW_DIR cache)
  setup     live rules on SPY: 2pm ET entry k=1.0, range cut 1.4; 3pm ET entry k=0.5, cut 1.5; $1 wings (the live
            XSP width; SPY strikes are $1); shorts = round(S -/+ k x ATM straddle mid); held to the close
  collision 3pm short put == 2pm long put, or 3pm short call == 2pm long call (both slots traded that day)
  variants  A = tested strikes; B = that side moved out one strike (repeat while it still lands on a held long)
  fills     mid (the live fills run ~mid) and natural, reported both; fees $2.21 per condor vs ~$80 at risk
  metric    3pm-slot return on risk on collision days (A - B), and the 30% account (15% per slot) growth with A vs B
  decision  keep B (live) only if B beats A on account growth in BOTH dev 2018-23 and holdout 2024-Oct 2026 at mid
            fills; otherwise switch to A when the sizes match. 1 comparison (no search).
Writes only aggregates to results/condor_collision.csv.
"""
import os
import numpy as np, pandas as pd

RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
FEE, RISK = 2.21, 80.0
SLOTS = {"14:00": (1.0, 1.4), "15:00": (0.5, 1.5)}


def ms_of(hhmm):
    h, m = map(int, hhmm.split(":")); return (h * 60 + m) * 60000


def pull_window():
    """Dec 17: the old raw cache expired. Re-pull SPY same-day quotes for 14:00-15:00 ET only (15-minute grid), into
    their own folder so the full-day cache layout is never mixed with this partial one. Resumable within the budget."""
    import sys, datetime as dt
    sys.path.insert(0, os.path.dirname(__file__))
    import options_theta_full as F
    F.RAW = f"{RAW}/collision"; os.makedirs(F.RAW, exist_ok=True)
    F.START = dt.date(2018, 1, 1)
    base = F.quotes_day
    def window(und, d, s0):
        ds = d.strftime("%Y%m%d")
        rows = F.OT.get_v2("/v2/bulk_hist/option/quote", root=und, exp=ds, start_date=ds, end_date=ds, ivl=900000,
                           start_time=ms_of("14:00"), end_time=ms_of("15:00"), use_csv="false")
        if not rows:
            return None
        df = pd.DataFrame(rows); low = {c.lower(): c for c in df.columns}
        q = pd.DataFrame({"strike": pd.to_numeric(df[low["strike"]], errors="coerce"),
                          "right": df[low["right"]].astype(str).str[0].str.upper(),
                          "ms": pd.to_numeric(df[low["ms_of_day"]], errors="coerce"),
                          "bid": pd.to_numeric(df[low["bid"]], errors="coerce"), "ask": pd.to_numeric(df[low["ask"]], errors="coerce")})
        if q.strike.median() > 5000:
            q["strike"] /= 1000
        q = q[(q.strike >= s0 * 0.97) & (q.strike <= s0 * 1.03) & q.ms.isin([ms_of("14:00"), ms_of("15:00")])]
        return q.assign(d=pd.Timestamp(d)).astype({"strike": "float32", "bid": "float32", "ask": "float32", "ms": "int32"})
    F.quotes_day = window
    F.pull("SPY")
    return f"{F.RAW}/spy_q5.parquet"


def main():
    path = f"{RAW}/spy_q5.parquet"
    if not os.path.exists(path):
        path = pull_window()
    q = pd.read_parquet(path)
    q["d"] = pd.to_datetime(q.d); q = q[q.d >= "2018-01-01"]
    q = q[(q.ask > 0) & (q.ask >= q.bid) & (q.bid >= 0) & q.ms.isin([ms_of("14:00"), ms_of("15:00")])]
    b = pd.read_parquet(f"{RD}/results/spy_15m_raw_2016.parquet")
    b["d"] = pd.to_datetime(b.ts.dt.date); b["tm"] = b.ts.dt.strftime("%H:%M")
    opens = b.pivot_table(index="d", columns="tm", values="open"); closes = b.groupby("d").close.last()
    f5 = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    f5["ts"] = pd.to_datetime(f5.ts); f5["d"] = f5.ts.dt.normalize(); f5["tm"] = f5.ts.dt.strftime("%H:%M")
    f5 = f5[(f5.tm >= "09:30") & (f5.tm < "16:00")]
    g = f5.groupby("d"); D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
    rng20 = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    rr = {}
    for et in SLOTS:
        pr = f5[f5.tm < et].groupby("d"); rr[et] = (pr.high.max() - pr.low.min()) / D.o / rng20

    rows = []
    for d, dq in q.groupby("d"):
        if d not in opens.index or d not in closes.index:
            continue
        close = float(closes[d])
        Q = {(t, float(k), r): (bb, aa) for t, k, r, bb, aa in zip(dq.ms, dq.strike.round(3), dq.right, dq.bid, dq.ask)}
        def px(t, k, r):
            return Q.get((ms_of(t), float(k), r))
        def condor(t, ps, cs):
            L = [(ps, "P", -1), (ps - 1, "P", 1), (cs, "C", -1), (cs + 1, "C", 1)]
            qq = [px(t, k, r) for k, r, _ in L]
            if any(x is None for x in qq) or any(x[0] <= 0 for x, (_, _, s) in zip(qq, L) if s < 0):
                return None
            mid = sum(-s * (x[0] + x[1]) / 2 for x, (_, _, s) in zip(qq, L))
            nat = sum((x[0] if s < 0 else -x[1]) for x, (_, _, s) in zip(qq, L))
            pay = sum(-s * (max(close - k, 0) if r == "C" else max(k - close, 0)) for k, r, s in L)
            out = {}
            for f, c0 in (("mid", mid), ("natural", nat)):
                if 0.02 < c0 < 0.6:
                    out[f] = max((c0 - pay) / (1 - c0), -1.0) - FEE / RISK
            return out or None
        strikes, res = {}, {}
        for et, (k, cut) in SLOTS.items():
            if et not in opens.columns or not opens.at[d, et] == opens.at[d, et]:
                break
            S = float(opens.at[d, et]); atm = float(round(S))
            c, p = px(et, atm, "C"), px(et, atm, "P")
            if c is None or p is None:
                break
            M = (c[0] + c[1]) / 2 + (p[0] + p[1]) / 2
            ok = rr[et].get(d, np.nan) < cut
            strikes[et] = (round(S - k * M), round(S + k * M), ok)
        if len(strikes) < 2:
            continue
        ps1, cs1, ok1 = strikes["14:00"]; ps2, cs2, ok2 = strikes["15:00"]
        r1 = condor("14:00", ps1, cs1) if ok1 else None
        rA = condor("15:00", ps2, cs2) if ok2 else None
        coll = bool(r1) and bool(rA) and (ps2 == ps1 - 1 or cs2 == cs1 + 1)
        psB, csB = ps2, cs2
        if coll:
            while psB == ps1 - 1:
                psB -= 1
            while csB == cs1 + 1:
                csB += 1
        rB = condor("15:00", psB, csB) if (coll and rA) else rA
        rows.append(dict(d=d, coll=coll, r1_mid=(r1 or {}).get("mid", 0.0), r1_nat=(r1 or {}).get("natural", 0.0),
                         A_mid=(rA or {}).get("mid", 0.0), A_nat=(rA or {}).get("natural", 0.0),
                         B_mid=(rB or {}).get("mid", 0.0), B_nat=(rB or {}).get("natural", 0.0)))
    T = pd.DataFrame(rows).set_index("d")
    out = []
    for per, m in (("dev 2018-23", T.index.year <= 2023), ("holdout 2024-26", T.index.year >= 2024)):
        X = T[m]; C = X[X.coll]
        for f in ("mid", "nat"):
            accA = 0.15 * X[f"r1_{f}"] + 0.15 * X[f"A_{f}"]; accB = 0.15 * X[f"r1_{f}"] + 0.15 * X[f"B_{f}"]
            gA = (np.exp(np.log1p(accA).mean() * 252) - 1) * 100; gB = (np.exp(np.log1p(accB).mean() * 252) - 1) * 100
            dd = lambda r: ((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min() * 100
            diff = C[f"A_{f}"] - C[f"B_{f}"]
            t = diff.mean() / diff.std() * np.sqrt(len(diff)) if len(diff) > 2 and diff.std() > 0 else np.nan
            row = dict(period=per, fill=f, days=len(X), collision_days=len(C), collision_pct=len(C) / max(len(X), 1) * 100,
                       slot3_ror_A=C[f"A_{f}"].mean(), slot3_ror_B=C[f"B_{f}"].mean(), diff_t=t,
                       slot3_win_A=(C[f"A_{f}"] > 0).mean() * 100, slot3_win_B=(C[f"B_{f}"] > 0).mean() * 100,
                       both_win_A=((C[f"A_{f}"] > 0) & (C[f"r1_{f}"] > 0)).mean() * 100,
                       both_win_B=((C[f"B_{f}"] > 0) & (C[f"r1_{f}"] > 0)).mean() * 100,
                       acct_growth_A=gA, acct_growth_B=gB, acct_mdd_A=dd(accA), acct_mdd_B=dd(accB))
            out.append(row)
            print(f"::notice::{per} [{f}]: {len(C)} collision days of {len(X)} ({row['collision_pct']:.0f}%); 3pm slot on them: "
                  f"A {row['slot3_ror_A']*100:+.1f}% vs B {row['slot3_ror_B']*100:+.1f}% of risk (t {t:.2f}); 3pm wins A {row['slot3_win_A']:.0f}% vs B {row['slot3_win_B']:.0f}%; "
                  f"both slots win A {row['both_win_A']:.0f}% vs B {row['both_win_B']:.0f}% | account growth/yr A {gA:.0f}% vs B {gB:.0f}%, maxDD A {row['acct_mdd_A']:.0f}% vs B {row['acct_mdd_B']:.0f}%")
    R = pd.DataFrame(out)
    os.makedirs(f"{RD}/results", exist_ok=True); R.to_csv(f"{RD}/results/condor_collision.csv", index=False)
    mid = R[R.fill == "mid"].set_index("period")
    keepB = all(mid.acct_growth_B[p] > mid.acct_growth_A[p] for p in mid.index)
    print(f"::notice::DECISION (pre-registered, mid fills): {'keep B (shift out)' if keepB else 'switch to A (tested strikes) when sizes match'}")


if __name__ == "__main__":
    main()
