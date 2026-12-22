"""
research/spy_partial_close.py -- SPY condor held to the close, but the THREATENED side bought back at 15:55 ET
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
EXIT = "15:55"
BUDGET_S = float(os.environ.get("TIME_BUDGET_MIN", "300")) * 60
T0 = time.time()


def ms_of(h):
    a, b = map(int, h.split(":")); return (a * 60 + b) * 60000


def _safe(f, x):
    try:
        return f(x)
    except Exception as e:
        return e


def pull_exit(days):  # (from spy_close_early.py; data is already cached)
    import options_theta as OT
    path, ep = f"{RAW}/spy_1555.parquet", f"{RAW}/spy_1555_empty.json"
    have = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["d"])
    done = set(pd.to_datetime(have.d).dt.date) if len(have) else set()
    empty = set(dt.date.fromisoformat(x) for x in json.load(open(ep))) if os.path.exists(ep) else set()
    s0, _ = OT.spot("SPY")
    todo = [d for d in days if d not in done | empty and d in s0.index]
    print(f"::notice::SPY 15:55 quotes: {len(done)} cached, {len(todo)} to pull", flush=True)

    def one(d):
        ds, S = d.strftime("%Y%m%d"), float(s0[d])
        rows = OT.get_v2("/v2/bulk_hist/option/quote", root="SPY", exp=ds, start_date=ds, end_date=ds, ivl=60000,
                         start_time=ms_of(EXIT), end_time=ms_of(EXIT) + 120000, use_csv="false")
        if not rows:
            return None
        df = pd.DataFrame(rows); low = {c.lower(): c for c in df.columns}
        q = pd.DataFrame({"strike": pd.to_numeric(df[low["strike"]], errors="coerce"), "right": df[low["right"]].astype(str).str[0].str.upper(),
                          "ms": pd.to_numeric(df[low["ms_of_day"]], errors="coerce"),
                          "bid": pd.to_numeric(df[low["bid"]], errors="coerce"), "ask": pd.to_numeric(df[low["ask"]], errors="coerce")})
        if q.strike.median() > 5000:
            q["strike"] /= 1000
        q = q[(q.strike >= S * 0.96) & (q.strike <= S * 1.04) & (q.ms == ms_of(EXIT))]
        return q.assign(d=pd.Timestamp(d)).astype({"strike": "float32", "bid": "float32", "ask": "float32", "ms": "int32"})

    bad = 0
    with ThreadPoolExecutor(2) as ex:
        for c0 in range(0, len(todo), 40):
            if time.time() - T0 > BUDGET_S:
                print(f"::warning::time budget reached after {c0} of {len(todo)} days -- cached; re-run to resume"); raise SystemExit(0)
            chunk, add = todo[c0:c0 + 40], []
            for d, r in zip(chunk, list(ex.map(lambda x: _safe(one, x), chunk))):
                if isinstance(r, Exception):
                    bad += 1
                    if bad <= 5:
                        print(f"::warning::SPY {d}: {str(r)[:150]}")
                elif r is not None and len(r):
                    add.append(r)
                else:
                    empty.add(d)
            if add:
                have = pd.concat([have] + add, ignore_index=True); have.to_parquet(path, index=False)
            json.dump(sorted(x.isoformat() for x in empty), open(ep, "w"))
            print(f"  SPY 15:55 {c0 + len(chunk)}/{len(todo)} days ({time.time() - T0:.0f}s)", flush=True)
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
            for buf in (0.25, 0.50, 1.00):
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
        for buf in (0.25, 0.50, 1.00):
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
