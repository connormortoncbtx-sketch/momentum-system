"""
research/spy_last_minute.py -- as research/spy_partial_close.py, but the threatened side is bought back at 15:59 ET
(Dec 22, 2026; Connor: "Both" / "Yes"); 15:59 quotes from Databento OPRA cbbo-1m (cached), cost cap $7. Buffers {0.10, 0.25, 0.50}.
Original: SPY condor held to the close, but the THREATENED side bought back at 15:55 ET
(Dec 22, 2026; Connor: "Let's research it"). research/spy_close_early.py showed closing the WHOLE condor at 15:55 gives
the edge away (the last minutes are where it's earned). Here only a side whose short strike is in reach is closed; the
far side, and every side that stays out of reach, expires worthless as a cash-equivalent hold. SPY options settle in
shares: a side left open that finishes between its short strike and wing would be ASSIGNED (100 shares, ~$70k) -- the
event this rule must avoid.

PRE-REGISTERED (written before any result):
  data      cached ThetaData SPY same-day quotes at 14:00 / 15:00 (entries) and 15:55 (exit check), 2018 - Oct 2026
            (ThetaData's Jul 2024 - Apr 2026 hole applies: 2024-26 = 2024 H1 + mid-2026). Live rules (k 1.0 / 0.5, range
            skip 1.4 / 1.5), $1 wings, entry mid - 0.01, fees $2.21 per condor + $1.105 per side bought back
  rule      at 15:55 spot = put-call parity. Close a side (both its legs) if spot is within BUFFER of that side's short
            strike or past it: put side if spot <= short_put + BUFFER, call side if spot >= short_call - BUFFER.
            BUFFER in {0.25, 0.50, 1.00} (3 variants). Buy-back at mid + 0.01 and, pessimistic, at natural.
  outcome   a side left open that settles BETWEEN its short strike and wing = ASSIGNMENT event (net shares left in the
            account; past the wing both legs exercise and the shares offset). [Corrected Dec 22 before reporting: the
            first run also counted past-the-wing closes.]
  pass      a BUFFER passes only if, at the mid + 0.01 buy-back, the per-trade result after fees is >= +3% in BOTH
            2018-23 and 2024-26, AND assignment events are <= 1% of trades in both. Also reported: HOLD (cash-settled,
            the research ideal) and CLOSE-ALL at 15:55 for reference.
Aggregates only.
"""
import os, sys, json, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
FEE, RISK = 2.21, 80.0
SLOTS = {"14:00": (1.0, 1.4), "15:00": (0.5, 1.5)}
EXIT = "15:59"
BUDGET_S = float(os.environ.get("TIME_BUDGET_MIN", "300")) * 60
T0 = time.time()


def ms_of(h):
    a, b = map(int, h.split(":")); return (a * 60 + b) * 60000


def _safe(f, x):
    try:
        return f(x)
    except Exception as e:
        return e


def pull_exit(days):
    """SPY same-day option quotes at 15:59 ET from Databento (OPRA cbbo-1m), cached privately; budget-capped."""
    import re
    import databento as dbn
    C = dbn.Historical(os.environ["DATABENTO_API_KEY"]); cap = float(os.environ.get("DB_CAP_USD") or 7); spent = 0.0
    path = f"{RAW}/spy_1559_db.parquet"
    have = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["d"])
    done = set(pd.to_datetime(have.d).dt.date) if len(have) else set()
    todo = [d for d in days if d not in done and d >= dt.date(2023, 3, 28)]
    print(f"::notice::SPY 15:59 quotes: {len(done)} cached, {len(todo)} to pull (Databento OPRA starts 2023-03-28)", flush=True)
    add = []
    for d in todo:
        s_ = pd.Timestamp(f"{d} 15:59", tz="America/New_York").tz_convert("UTC")
        kw = dict(dataset="OPRA.PILLAR", schema="cbbo-1m", symbols=["SPY.OPT"], stype_in="parent", start=s_.isoformat(), end=(s_ + pd.Timedelta(minutes=1)).isoformat())
        try:
            c = C.metadata.get_cost(**kw)
            if spent + c > cap:
                print(f"::warning::cost cap ${cap} reached after ${spent:.2f}"); break
            df = C.timeseries.get_range(**kw).to_df().reset_index(); spent += c
        except Exception as ex:
            print(f"::warning::{d}: {str(ex)[:120]}"); continue
        m = df.symbol.astype(str).str.extract(r"SPY\s*(\d{6})([CP])(\d{8})")
        df = df.assign(exp=m[0], right=m[1], strike=pd.to_numeric(m[2], errors="coerce") / 1000)
        df = df[df.exp == d.strftime("%y%m%d")]
        add.append(pd.DataFrame({"d": pd.Timestamp(d), "strike": df.strike.astype("float32"), "right": df.right,
                                 "ms": np.int32(ms_of(EXIT)), "bid": df.bid_px_00.astype("float32"), "ask": df.ask_px_00.astype("float32")}))
    if add:
        have = pd.concat([have] + add, ignore_index=True); have.to_parquet(path, index=False)
    print(f"::notice::SPY 15:59: spent ${spent:.2f}; {len(set(pd.to_datetime(have.d))) if len(have) else 0} days cached")
    return have


def main():
    Q0 = pd.read_parquet(f"{RAW}/collision/spy_q5.parquet"); Q0["d"] = pd.to_datetime(Q0.d)
    days = sorted(set(Q0.d.dt.date))
    QX = pull_exit(days); QX["d"] = pd.to_datetime(QX.d)
    Q = pd.concat([Q0, QX], ignore_index=True)
    Q = Q[(Q.ask > 0) & (Q.ask >= Q.bid) & (Q.bid >= 0)]
    b = pd.read_parquet(f"{RD}/results/spy_15m_raw_2016.parquet")
    b["d"] = pd.to_datetime(b.ts.dt.date); cl = b.groupby("d").close.last()
    f5 = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    f5["ts"] = pd.to_datetime(f5.ts); f5["d"] = f5.ts.dt.normalize(); f5["tm"] = f5.ts.dt.strftime("%H:%M")
    f5 = f5[(f5.tm >= "09:30") & (f5.tm < "16:00")]
    g = f5.groupby("d"); D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
    rng20 = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    rr = {et: (lambda pr: (pr.high.max() - pr.low.min()) / D.o / rng20)(f5[f5.tm < et].groupby("d")) for et in SLOTS}
    rows = []
    for d, dq in Q.groupby("d"):
        if d not in cl.index:
            continue
        B = {(int(t), round(float(k), 3), r): (bb, aa) for t, k, r, bb, aa in zip(dq.ms, dq.strike, dq.right, dq.bid, dq.ask)}
        px = lambda t, k, r: B.get((t, round(float(k), 3), r))
        settle = float(cl[d]); xm = ms_of(EXIT)
        for et, (k, cut) in SLOTS.items():
            if not rr[et].get(d, np.nan) < cut:
                continue
            t = ms_of(et)
            ks = sorted({kk for (tt, kk, r) in B if tt == t and (t, kk, "C") in B and (t, kk, "P") in B})
            if not ks:
                continue
            par = [(kk, kk + sum(B[(t, kk, "C")]) / 2 - sum(B[(t, kk, "P")]) / 2) for kk in ks]
            S = min(par, key=lambda x: abs(x[0] - x[1]))[1]
            atm = float(round(S)); c, p = px(t, atm, "C"), px(t, atm, "P")
            if not (c and p):
                continue
            M = sum(c) / 2 + sum(p) / 2
            ps, cs = round(S - k * M), round(S + k * M)
            L = [(ps, "P", -1), (ps - 1, "P", 1), (cs, "C", -1), (cs + 1, "C", 1)]
            qe = [px(t, kk, r) for kk, r, _ in L]; qx = [px(xm, kk, r) for kk, r, _ in L]
            if any(x is None for x in qe) or any(x is None for x in qx):
                continue
            mid_in = sum(-s * sum(x) / 2 for x, (_, _, s) in zip(qe, L))
            if not 0.02 < mid_in < 0.6:
                continue
            cr = mid_in - 0.01
            pay = sum(-s * (max(settle - kk, 0) if r == "C" else max(kk - settle, 0)) for kk, r, s in L)
            rk = 1 - cr
            ks_x = sorted({kk for (tt, kk, r) in B if tt == xm and (xm, kk, "C") in B and (xm, kk, "P") in B})
            if not ks_x:
                continue
            S55 = min(((kk, kk + sum(B[(xm, kk, "C")]) / 2 - sum(B[(xm, kk, "P")]) / 2) for kk in ks_x), key=lambda x: abs(x[0] - x[1]))[1]
            row = dict(d=d, slot=et, hold=max((cr - pay) / rk, -1) - FEE / RISK, cr=cr)
            back_all = sum(-s * sum(x) / 2 for x, (_, _, s) in zip(qx, L)) + 0.01
            row["close_all"] = (cr - max(back_all, 0)) / rk - 2 * FEE / RISK
            sides = {"P": [0, 1], "C": [2, 3]}
            for buf in (0.10, 0.25, 0.50):
                for fill in ("mid", "nat"):
                    cost, fees, pay_left, assigned = 0.0, FEE, 0.0, False
                    for side, ix in sides.items():
                        short_k = L[ix[0]][0]
                        threatened = (S55 <= short_k + buf) if side == "P" else (S55 >= short_k - buf)
                        if threatened:
                            if fill == "mid":
                                cost += sum(-L[i][2] * sum(qx[i]) / 2 for i in ix) + 0.01
                            else:
                                cost += sum((qx[i][1] if L[i][2] < 0 else -qx[i][0]) for i in ix)
                            fees += FEE / 2
                        else:
                            p_side = sum(-L[i][2] * (max(settle - L[i][0], 0) if L[i][1] == "C" else max(L[i][0] - settle, 0)) for i in ix)
                            pay_left += p_side
                            long_k = L[ix[1]][0]       # shares are left over ONLY if the close lands between short and wing
                            if (side == "P" and long_k < settle < short_k) or (side == "C" and short_k < settle < long_k):
                                assigned = True
                    row[f"b{buf}_{fill}"] = max((cr - max(cost, 0) - pay_left) / rk, -1.2) - fees / RISK
                    row[f"b{buf}_assign"] = assigned
            rows.append(row)
    R = pd.DataFrame(rows)
    res = {}
    for per, m in (("2018-23", R.d.dt.year <= 2023), ("2024-26", R.d.dt.year >= 2024)):
        X = R[m]
        print(f"::notice::==== {per}: {len(X)} trades ({X.d.nunique()} days) ====")
        print(f"::notice::{per} reference: HOLD (cash-settled ideal) {X.hold.mean()*100:+.1f}%/trade | CLOSE-ALL at 15:55 {X.close_all.mean()*100:+.1f}%/trade")
        for buf in (0.10, 0.25, 0.50):
            a_ = X[f"b{buf}_assign"].mean() * 100
            print(f"::notice::{per} BUFFER ${buf:.2f}: {X[f'b{buf}_mid'].mean()*100:+.1f}%/trade (mid+0.01 buy-back), {X[f'b{buf}_nat'].mean()*100:+.1f}% (natural) | "
                  f"assignment events {a_:.1f}% of trades")
            res.setdefault(buf, []).append(X[f"b{buf}_mid"].mean() >= 0.03 and a_ <= 1.0)
            for slot in SLOTS:
                Y = X[X.slot == slot]
                print(f"::notice::    {slot} ET n={len(Y)}: {Y[f'b{buf}_mid'].mean()*100:+.1f}%/trade vs hold {Y.hold.mean()*100:+.1f}% | assignment {Y[f'b{buf}_assign'].mean()*100:.1f}%")
    for buf, ok in res.items():
        print(f"::notice::DECISION BUFFER ${buf:.2f}: {'PASSES' if all(ok) else 'fails'} (>= +3%/trade and <= 1% assignment in both periods)")


if __name__ == "__main__":
    main()
