"""
research/xsp_check.py -- the live condor on XSP itself, plus entry delay (Dec 17, 2026; Connor: "why didn't we just test
it on XSP" / "do we need more than the on-the-hour bars, given the slip" -> "add it then").

Data: ThetaData Standard, XSP same-day expiries 2018 - Oct 2026, bid/ask quotes every MINUTE at 14:00-14:05 and
15:00-15:05 ET (raw quotes stay in the private Actions cache; only aggregates are written). Spot = put-call parity at the
ATM strike; settlement = SPY's 16:00 close x (XSP/SPY parity ratio at 15:00) -- an approximation of SPX's official close
/ 10 (a few cents off at most).

PRE-REGISTERED (written before any result):
  rules     live: 14:00 k=1.0 (SPY range cut 1.4), 15:00 k=0.5 (cut 1.5), $1 wings, shorts round(S -/+ k x ATM straddle
            mid), held to the close; fees $2.21 per condor; account 15% per slot of equity at risk
  1 BASE    XSP vs the SPY backtest on the same dates: per-slot mean return on risk, win %, account growth / Sharpe /
            maxDD, dev 2018-23 and holdout 2024-Oct 2026; mid and natural fills. Descriptive (no decision).
  2 COLL    the collision rule on XSP (as research/condor_collision.py): A tested strikes vs B shifted; keep B only if it
            beats A on account growth in BOTH periods at mid fills.
  3 DELAY   same strikes (chosen at :00, as live), credit taken at +0/+1/+2/+5 minutes. Flag "speed up the first
            price" if the +1 or +2 minute account growth is below 75% of the +0 growth in BOTH periods at mid fills.
"""
import os, sys, json, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
FEE, RISK = 2.21, 80.0
SLOTS = {"14:00": (1.0, 1.4), "15:00": (0.5, 1.5)}
DELAYS = (0, 1, 2, 5)
BUDGET_S = float(os.environ.get("TIME_BUDGET_MIN", "300")) * 60
T0 = time.time()


def ms_of(hhmm):
    h, m = map(int, hhmm.split(":")); return (h * 60 + m) * 60000


def hhmm(ms):
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}"


def pull():
    import options_theta as OT
    path, ep = f"{RAW}/xsp_1m.parquet", f"{RAW}/xsp_1m_empty.json"
    have = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["d"])
    done = set(pd.to_datetime(have.d).dt.date) if len(have) else set()
    empty = set(dt.date.fromisoformat(x) for x in json.load(open(ep))) if os.path.exists(ep) else set()
    s0, _ = OT.spot("SPY")
    exps = OT.expirations("XSP")
    days = sorted(d for d in exps if dt.date(2018, 1, 1) <= d <= dt.date(2026, 10, 22) and d in s0.index and d not in done | empty)
    print(f"::notice::XSP: {len(exps)} expiries listed, {len(done)} cached, {len(days)} to pull", flush=True)

    def one(d):
        ds, S = d.strftime("%Y%m%d"), float(s0[d])
        parts = []
        for st in ("14:00", "15:00"):
            rows = OT.get_v2("/v2/bulk_hist/option/quote", root="XSP", exp=ds, start_date=ds, end_date=ds, ivl=60000,
                             start_time=ms_of(st), end_time=ms_of(st) + 5 * 60000, use_csv="false")
            if not rows:
                continue
            df = pd.DataFrame(rows); low = {c.lower(): c for c in df.columns}
            q = pd.DataFrame({"strike": pd.to_numeric(df[low["strike"]], errors="coerce"),
                              "right": df[low["right"]].astype(str).str[0].str.upper(),
                              "ms": pd.to_numeric(df[low["ms_of_day"]], errors="coerce"),
                              "bid": pd.to_numeric(df[low["bid"]], errors="coerce"), "ask": pd.to_numeric(df[low["ask"]], errors="coerce")})
            if q.strike.median() > 5000:
                q["strike"] /= 1000
            parts.append(q[(q.strike >= S * 0.95) & (q.strike <= S * 1.05)])
        if not parts:
            return None
        q = pd.concat(parts)
        return q.assign(d=pd.Timestamp(d)).astype({"strike": "float32", "bid": "float32", "ask": "float32", "ms": "int32"})

    bad = 0
    with ThreadPoolExecutor(2) as ex:
        for c0 in range(0, len(days), 40):
            if time.time() - T0 > BUDGET_S:
                print(f"::warning::time budget reached after {c0} of {len(days)} days -- cached; re-run to resume"); raise SystemExit(0)
            chunk, add = days[c0:c0 + 40], []
            res = list(ex.map(lambda x: _safe(one, x), chunk))
            for d, r in zip(chunk, res):
                if isinstance(r, Exception):
                    bad += 1
                    if bad <= 5:
                        print(f"::warning::XSP {d}: {str(r)[:150]}")
                elif r is not None and len(r):
                    add.append(r)
                else:
                    empty.add(d)
            if add:
                have = pd.concat([have] + add, ignore_index=True); have.to_parquet(path, index=False)
            json.dump(sorted(x.isoformat() for x in empty), open(ep, "w"))
            print(f"  XSP {c0 + len(chunk)}/{len(days)} days ({time.time() - T0:.0f}s)", flush=True)
    print(f"::notice::XSP: {len(empty)} expiry days with no quotes; {bad} failed")
    return have


def _safe(f, x):
    try:
        return f(x)
    except Exception as e:
        return e


def main():
    q = pull()
    q["d"] = pd.to_datetime(q.d)
    q = q[(q.ask > 0) & (q.ask >= q.bid) & (q.bid >= 0)]
    b = pd.read_parquet(f"{RD}/results/spy_15m_raw_2016.parquet")
    b["d"] = pd.to_datetime(b.ts.dt.date); b["tm"] = b.ts.dt.strftime("%H:%M")
    spy_open = b.pivot_table(index="d", columns="tm", values="open"); spy_close = b.groupby("d").close.last()
    f5 = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    f5["ts"] = pd.to_datetime(f5.ts); f5["d"] = f5.ts.dt.normalize(); f5["tm"] = f5.ts.dt.strftime("%H:%M")
    f5 = f5[(f5.tm >= "09:30") & (f5.tm < "16:00")]
    g = f5.groupby("d"); D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
    rng20 = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    rr = {et: (lambda pr: (pr.high.max() - pr.low.min()) / D.o / rng20)(f5[f5.tm < et].groupby("d")) for et in SLOTS}

    rows = []
    for d, dq in q.groupby("d"):
        if d not in spy_close.index or d not in spy_open.index:
            continue
        Q = {(int(t), float(k), r): (bb, aa) for t, k, r, bb, aa in zip(dq.ms, dq.strike.round(3), dq.right, dq.bid, dq.ask)}
        def px(t, k, r):
            return Q.get((t, float(k), r))
        def parity(t):
            ks = sorted({k for (tt, k, r) in Q if tt == t})
            best = None
            for k in ks:
                c, p = px(t, k, "C"), px(t, k, "P")
                if c and p:
                    S = k + (c[0] + c[1]) / 2 - (p[0] + p[1]) / 2
                    if best is None or abs(k - S) < abs(best[0] - best[1]):
                        best = (k, S)
            return best[1] if best else None
        S15 = parity(ms_of("15:00"))
        if S15 is None or "15:00" not in spy_open.columns or not spy_open.at[d, "15:00"] > 0:
            continue
        settle = float(spy_close[d]) * S15 / float(spy_open.at[d, "15:00"])
        def condor(t, ps, cs):
            L = [(ps, "P", -1), (ps - 1, "P", 1), (cs, "C", -1), (cs + 1, "C", 1)]
            qq = [px(t, k, r) for k, r, _ in L]
            if any(x is None for x in qq) or any(x[0] <= 0 for x, (_, _, s) in zip(qq, L) if s < 0):
                return None
            mid = sum(-s * (x[0] + x[1]) / 2 for x, (_, _, s) in zip(qq, L))
            nat = sum((x[0] if s < 0 else -x[1]) for x, (_, _, s) in zip(qq, L))
            pay = sum(-s * (max(settle - k, 0) if r == "C" else max(k - settle, 0)) for k, r, s in L)
            out = {}
            for f, c0 in (("mid", mid), ("nat", nat)):
                if 0.02 < c0 < 0.6:
                    out[f] = max((c0 - pay) / (1 - c0), -1.0) - FEE / RISK
            return out or None
        row = dict(d=d)
        st = {}
        for et, (k, cut) in SLOTS.items():
            t = ms_of(et); S = parity(t)
            if S is None:
                continue
            atm = float(round(S)); c, p = px(t, atm, "C"), px(t, atm, "P")
            if not (c and p):
                continue
            M = (c[0] + c[1]) / 2 + (p[0] + p[1]) / 2
            st[et] = (round(S - k * M), round(S + k * M), rr[et].get(d, np.nan) < cut)
        for et, (ps, cs, ok) in st.items():
            for dl in DELAYS:
                r = condor(ms_of(et) + dl * 60000, ps, cs) if ok else None
                for f in ("mid", "nat"):
                    row[f"{et}_{dl}_{f}"] = (r or {}).get(f, 0.0)
        if len(st) == 2:
            ps1, cs1, ok1 = st["14:00"]; ps2, cs2, ok2 = st["15:00"]
            coll = ok1 and ok2 and row["14:00_0_mid"] != 0 and (ps2 == ps1 - 1 or cs2 == cs1 + 1)
            psB, csB = ps2, cs2
            while coll and psB == ps1 - 1:
                psB -= 1
            while coll and csB == cs1 + 1:
                csB += 1
            rB = condor(ms_of("15:00"), psB, csB) if coll else None
            row["coll"] = bool(coll)
            for f in ("mid", "nat"):
                row[f"B_{f}"] = (rB or {}).get(f, 0.0) if coll else row.get(f"15:00_0_{f}", 0.0)
        rows.append(row)
    T = pd.DataFrame(rows).set_index("d").fillna(0.0)
    if "coll" not in T:
        T["coll"] = False
    T["coll"] = T["coll"].astype(bool)

    # SPY backtest series on the same dates (natural fills, $2 wings: options_series_daily) for reference
    O = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
    O = O[(O.und == "SPY") & (O.struct.astype(str) == "condor") & (O.exit.astype(str) == "hold") & (O.wing == 0)].copy()
    O["d"] = pd.to_datetime(O.d)
    spy = {et: O[(O.entry.astype(str) == et) & (O.k.round(2) == k)].set_index("d").ror for et, (k, _) in SLOTS.items()}

    def acct(r):
        eq = (1 + r).cumprod()
        return ((np.exp(np.log1p(r).mean() * 252) - 1) * 100, r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
                (eq / eq.cummax() - 1).min() * 100)
    out = []
    for per, m in (("dev 2018-23", T.index.year <= 2023), ("holdout 2024-26", T.index.year >= 2024)):
        X = T[m]
        print(f"::notice::==== {per}: {len(X)} XSP expiry days ({X.index.min():%Y-%m-%d} to {X.index.max():%Y-%m-%d}) ====")
        for f in ("mid", "nat"):
            a = 0.15 * X[f"14:00_0_{f}"] + 0.15 * X[f"15:00_0_{f}"]
            g_, s_, dd_ = acct(a)
            w1 = (X[f"14:00_0_{f}"][X[f"14:00_0_{f}"] != 0] > 0).mean() * 100; w2 = (X[f"15:00_0_{f}"][X[f"15:00_0_{f}"] != 0] > 0).mean() * 100
            print(f"::notice::1 BASE [{f}] XSP: 2pm-ET slot {X[f'14:00_0_{f}'].mean()*100:+.1f}%/day of risk (wins {w1:.0f}%), 3pm {X[f'15:00_0_{f}'].mean()*100:+.1f}% (wins {w2:.0f}%) | "
                  f"account growth/yr {g_:.0f}%, Sharpe {s_:.2f}, maxDD {dd_:.0f}%")
            out.append(dict(test="base", period=per, fill=f, growth=g_, sharpe=s_, mdd=dd_))
        sp = 0.15 * spy["14:00"].reindex(X.index).fillna(0) + 0.15 * spy["15:00"].reindex(X.index).fillna(0)
        g_, s_, dd_ = acct(sp)
        print(f"::notice::1 BASE SPY backtest, same dates (natural, $2 wings): account growth/yr {g_:.0f}%, Sharpe {s_:.2f}, maxDD {dd_:.0f}%")
        C = X[X.coll]
        for f in ("mid", "nat"):
            aA = 0.15 * X[f"14:00_0_{f}"] + 0.15 * X[f"15:00_0_{f}"]; aB = 0.15 * X[f"14:00_0_{f}"] + 0.15 * X[f"B_{f}"]
            gA, gB = acct(aA)[0], acct(aB)[0]
            print(f"::notice::2 COLL [{f}]: {len(C)} collision days ({len(C)/max(len(X),1)*100:.0f}%); 3pm slot on them A {C[f'15:00_0_{f}'].mean()*100:+.1f}% vs B {C[f'B_{f}'].mean()*100:+.1f}%; "
                  f"both win A {((C[f'15:00_0_{f}']>0)&(C[f'14:00_0_{f}']>0)).mean()*100:.0f}% vs B {((C[f'B_{f}']>0)&(C[f'14:00_0_{f}']>0)).mean()*100:.0f}% | account growth A {gA:.0f}% vs B {gB:.0f}%")
            out.append(dict(test="coll", period=per, fill=f, growth_A=gA, growth_B=gB, days=len(C)))
            gs = {}
            for dl in DELAYS:
                gs[dl] = acct(0.15 * X[f"14:00_{dl}_{f}"] + 0.15 * X[f"15:00_{dl}_{f}"])[0]
            print(f"::notice::3 DELAY [{f}]: account growth/yr by entry delay: " + ", ".join(f"+{dl} min {gs[dl]:.0f}%" for dl in DELAYS)
                  + " | 3pm slot mean: " + ", ".join(f"+{dl} {X[f'15:00_{dl}_{f}'].mean()*100:+.1f}%" for dl in DELAYS))
            out.append(dict(test="delay", period=per, fill=f, **{f"g{dl}": gs[dl] for dl in DELAYS}))
    R = pd.DataFrame(out)
    os.makedirs(f"{RD}/results", exist_ok=True); R.to_csv(f"{RD}/results/xsp_check.csv", index=False)
    c = R[(R.test == "coll") & (R.fill == "mid")]
    print(f"::notice::DECISION 2 COLL (mid): {'keep B (shift out)' if (c.growth_B > c.growth_A).all() else 'switch to A (tested strikes) when sizes match'}")
    dlt = R[(R.test == "delay") & (R.fill == "mid")]
    flag = ((dlt.g1 < 0.75 * dlt.g0) | (dlt.g2 < 0.75 * dlt.g0)).all()
    print(f"::notice::DECISION 3 DELAY (mid): {'FLAG -- speed up the first price' if flag else 'no flag -- a 1-2 minute slip costs little'}")


if __name__ == "__main__":
    main()
