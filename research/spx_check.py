"""
research/spx_check.py -- the live condor on SPX (SPXW same-day) vs SPY, same days (Dec 17, 2026). xsp_check found XSP
options priced ~10-13% cheaper than SPY's with 3-5x wider spreads, and the condor losing there. Question: does SPX (same
index and cash settlement as XSP, but the deepest options market) price like SPY -- i.e. is the edge reachable at SPX
size? Connor: "Let's get some more data here, I'm still skeptical."

ThetaData SPXW quotes, 15-minute grid 14:00-15:00 ET (14:00 and 15:00 used), 2019 - Oct 2026, strikes within 3% of spot.
Spot = put-call parity; implied move = ATM straddle interpolated at spot (SPX strikes are 5 points apart); shorts =
spot -/+ k x move rounded to 5 points; wings 10 points (= XSP's $1) and 5 points; settlement = SPY close x SPX/SPY at 15:00
(approximation). Fees ~$6 per SPX condor (~$1.50/leg, conservative). SPY side from the cached SPY quotes, $1 wings.
Descriptive comparison (no decision rule): implied move, credit, spread, payout, win %, return on risk, stake growth.
"""
import os, sys, json, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
SLOTS = {"14:00": 1.0, "15:00": 0.5}
BUDGET_S = float(os.environ.get("TIME_BUDGET_MIN", "300")) * 60
T0 = time.time()


def ms_of(h):
    a, b = map(int, h.split(":")); return (a * 60 + b) * 60000


def _safe(f, x):
    try:
        return f(x)
    except Exception as e:
        return e


def pull():
    import options_theta as OT
    path, ep = f"{RAW}/spxw_q.parquet", f"{RAW}/spxw_empty.json"
    have = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["d"])
    done = set(pd.to_datetime(have.d).dt.date) if len(have) else set()
    empty = set(dt.date.fromisoformat(x) for x in json.load(open(ep))) if os.path.exists(ep) else set()
    s0, _ = OT.spot("SPY")
    spy_days = set(pd.to_datetime(pd.read_parquet(f"{RAW}/collision/spy_q5.parquet", columns=["d"]).d).dt.date)
    exps = OT.expirations("SPXW")
    days = sorted(d for d in exps if dt.date(2019, 1, 1) <= d <= dt.date(2026, 10, 22) and d in s0.index and d in spy_days
                  and d not in done | empty)
    print(f"::notice::SPXW: {len(exps)} expiries listed, {len(done)} cached, {len(days)} to pull (days with SPY quotes)", flush=True)

    def one(d):
        ds, S = d.strftime("%Y%m%d"), float(s0[d]) * 10.0
        rows = OT.get_v2("/v2/bulk_hist/option/quote", root="SPXW", exp=ds, start_date=ds, end_date=ds, ivl=900000,
                         start_time=ms_of("14:00"), end_time=ms_of("15:00"), use_csv="false")
        if not rows:
            return None
        df = pd.DataFrame(rows); low = {c.lower(): c for c in df.columns}
        q = pd.DataFrame({"strike": pd.to_numeric(df[low["strike"]], errors="coerce"),
                          "right": df[low["right"]].astype(str).str[0].str.upper(),
                          "ms": pd.to_numeric(df[low["ms_of_day"]], errors="coerce"),
                          "bid": pd.to_numeric(df[low["bid"]], errors="coerce"), "ask": pd.to_numeric(df[low["ask"]], errors="coerce")})
        if q.strike.median() > 50000:
            q["strike"] /= 1000
        q = q[(q.strike >= S * 0.97) & (q.strike <= S * 1.03) & q.ms.isin([ms_of(t) for t in SLOTS])]
        return q.assign(d=pd.Timestamp(d)).astype({"strike": "float32", "bid": "float32", "ask": "float32", "ms": "int32"})

    bad = 0
    with ThreadPoolExecutor(2) as ex:
        for c0 in range(0, len(days), 40):
            if time.time() - T0 > BUDGET_S:
                print(f"::warning::time budget reached after {c0} of {len(days)} days -- cached; re-run to resume"); raise SystemExit(0)
            chunk, add = days[c0:c0 + 40], []
            for d, r in zip(chunk, list(ex.map(lambda x: _safe(one, x), chunk))):
                if isinstance(r, Exception):
                    bad += 1
                    if bad <= 5:
                        print(f"::warning::SPXW {d}: {str(r)[:150]}")
                elif r is not None and len(r):
                    add.append(r)
                else:
                    empty.add(d)
            if add:
                have = pd.concat([have] + add, ignore_index=True); have.to_parquet(path, index=False)
            json.dump(sorted(x.isoformat() for x in empty), open(ep, "w"))
            print(f"  SPXW {c0 + len(chunk)}/{len(days)} days ({time.time() - T0:.0f}s)", flush=True)
    print(f"::notice::SPXW: {len(empty)} days no quotes; {bad} failed")
    return have


def book(Q, t):
    return {(k, r): (b, a) for (tt, k, r), (b, a) in Q.items() if tt == t}


def analyse(und, Q, t, k, settle_fn, wing, step):
    B = book(Q, t)
    ks = sorted({kk for (kk, r) in B})
    par = [(kk, kk + (B[(kk, "C")][0] + B[(kk, "C")][1]) / 2 - (B[(kk, "P")][0] + B[(kk, "P")][1]) / 2)
           for kk in ks if (kk, "C") in B and (kk, "P") in B]
    if not par:
        return None
    S = min(par, key=lambda x: abs(x[0] - x[1]))[1]
    st = {kk: (B[(kk, "C")][0] + B[(kk, "C")][1]) / 2 + (B[(kk, "P")][0] + B[(kk, "P")][1]) / 2 for kk, _ in par}
    lo = max([kk for kk in st if kk <= S], default=None); hi = min([kk for kk in st if kk >= S], default=None)
    if lo is None or hi is None:
        return None
    M = st[lo] if hi == lo else st[lo] + (st[hi] - st[lo]) * (S - lo) / (hi - lo)
    ps, cs = step * round((S - k * M) / step), step * round((S + k * M) / step)
    L = [(ps, "P", -1), (ps - wing, "P", 1), (cs, "C", -1), (cs + wing, "C", 1)]
    qq = [B.get((float(kk), r)) for kk, r, _ in L]
    if any(x is None for x in qq):
        return None
    mid = sum(-s * (x[0] + x[1]) / 2 for x, (_, _, s) in zip(qq, L))
    nat = sum((x[0] if s < 0 else -x[1]) for x, (_, _, s) in zip(qq, L))
    settle = settle_fn(S)
    pay = sum(-s * (max(settle - kk, 0) if r == "C" else max(kk - settle, 0)) for kk, r, s in L)
    return dict(S=S, M_pct=M / S * 100, mid=mid / wing, nat=nat / wing, spread=sum(x[1] - x[0] for x in qq) / wing, pay=pay / wing)


def main():
    X = pull(); X["d"] = pd.to_datetime(X.d)
    Y = pd.read_parquet(f"{RAW}/collision/spy_q5.parquet"); Y["d"] = pd.to_datetime(Y.d)
    b = pd.read_parquet(f"{RD}/results/spy_15m_raw_2016.parquet")
    b["d"] = pd.to_datetime(b.ts.dt.date); b["tm"] = b.ts.dt.strftime("%H:%M")
    op = b.pivot_table(index="d", columns="tm", values="open"); cl = b.groupby("d").close.last()
    xg, yg = dict(tuple(X.groupby("d"))), dict(tuple(Y.groupby("d")))
    rows = []
    for d in sorted(set(xg) & set(yg) & set(cl.index)):
        if "15:00" not in op.columns or not op.at[d, "15:00"] > 0:
            continue
        for und, dq in (("SPX", xg[d]), ("SPY", yg[d])):
            dq = dq[(dq.ask > 0) & (dq.ask >= dq.bid) & (dq.bid >= 0)]
            Q = {(int(t), float(kk), r): (bb, aa) for t, kk, r, bb, aa in zip(dq.ms, dq.strike.round(3), dq.right, dq.bid, dq.ask)}
            # settlement: SPY close scaled by the underlying/SPY ratio at 15:00
            r15 = analyse(und, Q, ms_of("15:00"), 0.5, lambda S: S, 10 if und == "SPX" else 1, 5 if und == "SPX" else 1)
            if r15 is None:
                continue
            ratio = r15["S"] / float(op.at[d, "15:00"])
            settle = float(cl[d]) * ratio
            for et, k in SLOTS.items():
                for wing, step in ((10, 5), (5, 5)) if und == "SPX" else ((1, 1),):
                    r = analyse(und, Q, ms_of(et), k, lambda S: settle, wing, step)
                    if r and 0.02 < r["mid"] < 0.6:
                        rows.append(dict(d=d, und=und if und == "SPY" else f"SPX w{wing}", slot=et, **r))
    R = pd.DataFrame(rows)
    fee = {"SPY": 2.21 / 100, "SPX w10": 6.0 / 1000, "SPX w5": 6.0 / 500}          # per condor, as a share of the width
    R["fee"] = R.und.map(fee)
    R["ror_mid"] = (R.mid - R.pay) / (1 - R.mid) - R.fee / (1 - R.mid)
    R["ror_nat"] = (R.nat - R.pay) / (1 - R.nat) - R.fee / (1 - R.nat)
    for per, m in (("2019-23", R.d.dt.year <= 2023), ("2024-26", R.d.dt.year >= 2024)):
        for slot in SLOTS:
            for und in ("SPY", "SPX w10", "SPX w5"):
                g = R[m & (R.slot == slot) & (R.und == und)]
                if len(g):
                    print(f"::notice::{per} {slot} {und:7} n={len(g)}: implied move {g.M_pct.mean():.3f}% | credit/width mid {g.mid.mean():.3f} nat {g.nat.mean():.3f} "
                          f"(spread {g.spread.mean():.3f}) | paid {g.pay.mean():.3f} | wins {(g.pay < g.mid).mean()*100:.0f}% | RoR net mid {g.ror_mid.mean()*100:+.1f}% nat {g.ror_nat.mean()*100:+.1f}%")
    P = R[R.und.isin(["SPY", "SPX w10"])].pivot_table(index=["d", "slot"], columns="und", values="M_pct").dropna()
    print(f"::notice::paired slots {len(P)}: implied move SPX - SPY {(P['SPX w10'] - P['SPY']).mean():+.4f} pts (XSP was -0.03)")
    for und in ("SPX w10", "SPX w5"):
        day = R[R.und == und].pivot_table(index="d", columns="slot", values="ror_mid").fillna(0)
        for per, m in (("2019-23", day.index.year <= 2023), ("2024-26", day.index.year >= 2024)):
            s = " | ".join(f"{st*100:.0f}%: {(np.exp(np.log1p(st/2*day[m].sum(axis=1)).mean()*252)-1)*100:+.0f}%/yr" for st in (0.05, 0.10, 0.20, 0.30))
            print(f"::notice::{und} stake growth {per} (mid): {s}")


if __name__ == "__main__":
    main()
