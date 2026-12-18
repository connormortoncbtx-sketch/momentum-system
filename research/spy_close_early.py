"""
research/spy_close_early.py -- SPY condor closed at 15:55 ET instead of held to the close (Dec 18, 2026; Connor: "What is
the absolute minimum capital..." -> "Test it"). SPY's options are physically settled: holding a $1 SPY condor through the
close can leave ~100 shares (~$70k) assigned, so a small cash account can only run SPY if every position is bought back
before 4:00. That costs a second bid/ask crossing and a second round of fees, and the last 5 minutes' move is lost.

PRE-REGISTERED (written before any result):
  data      ThetaData SPY same-day quotes: entries at 14:00 / 15:00 ET (cached), exit quotes at 15:55 ET (pulled here),
            2018 - Oct 2026; live rules (k 1.0 / 0.5, range cut 1.4 / 1.5 from SPY's 5-minute bars), $1 wings
  variants  HOLD  = held to the 4:00 close (the tested SPY strategy; reference)
            CLOSE = all 4 legs bought back at 15:55
  fills     entry at mid - 0.01 (your real fills averaged mid - 0.01); exit at mid + 0.01 and, pessimistic, at natural
  fees      $2.21 per condor to open; CLOSE pays another $2.21; risk per condor ~$80
  decision  "SPY closed early is viable at small size" only if CLOSE at the mid+0.01 exit is positive per trade in BOTH
            2018-23 and 2024-Oct 2026, AND the account grows at a 10% stake in both periods. Otherwise not viable.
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


def pull_exit(days):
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
            back_mid = sum(-s * sum(x) / 2 for x, (_, _, s) in zip(qx, L)) + 0.01      # cost to buy the condor back
            back_nat = sum((x[1] if s < 0 else -x[0]) for x, (_, _, s) in zip(qx, L))
            rk = 1 - cr
            rows.append(dict(d=d, slot=et, hold=max((cr - pay) / rk, -1) - FEE / RISK,
                             close_mid=(cr - max(back_mid, 0)) / rk - 2 * FEE / RISK,
                             close_nat=(cr - max(back_nat, 0)) / rk - 2 * FEE / RISK,
                             back_mid=back_mid, back_nat=back_nat, pay=pay, cr=cr))
    R = pd.DataFrame(rows)
    verdict = []
    for per, m in (("2018-23", R.d.dt.year <= 2023), ("2024-26", R.d.dt.year >= 2024)):
        X = R[m]
        for slot in SLOTS:
            Y = X[X.slot == slot]
            print(f"::notice::{per} {slot} ET n={len(Y)}: credit {Y.cr.mean():.3f} | buyback at 15:55 mid+0.01 {Y.back_mid.mean():.3f}, natural {Y.back_nat.mean():.3f} | held: paid {Y.pay.mean():.3f} | "
                  f"RoR/trade HOLD {Y.hold.mean()*100:+.1f}% | CLOSE (mid+0.01) {Y.close_mid.mean()*100:+.1f}% | CLOSE (natural) {Y.close_nat.mean()*100:+.1f}%")
        day = {v: X.pivot_table(index="d", columns="slot", values=v).fillna(0) for v in ("hold", "close_mid", "close_nat")}
        for v, dd in day.items():
            print(f"::notice::{per} {v:9} account growth/yr: " + " | ".join(
                f"stake {st*100:.0f}%: {(np.exp(np.log1p(st/2*dd.sum(axis=1)).mean()*252)-1)*100:+.0f}%" for st in (0.05, 0.10, 0.20, 0.30)))
        g10 = np.exp(np.log1p(0.05 * day["close_mid"].sum(axis=1)).mean() * 252) - 1
        verdict.append(X.close_mid.mean() > 0 and g10 > 0)
    print(f"::notice::DECISION (pre-registered): SPY closed at 15:55 is {'VIABLE' if all(verdict) else 'NOT viable'} at small size")


if __name__ == "__main__":
    main()
