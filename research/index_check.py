"""
research/index_check.py -- the live condor on the OTHER small cash-settled index options (Dec 18, 2026; Connor: "Do we
need to check the other indices that settle on cash?"). XSP's options price a ~13% smaller move than SPY's and its $2.21
fees eat the rest; SPY can't be held to the close in a small account. The other XSP-sized, cash-settled, European index
options might price differently: XND (Nasdaq-100 / 100), MRUT (Russell 2000 mini, RUT / 10), DJX (Dow / 100).

PRE-REGISTERED (written before any result):
  data      ThetaData same-day expiries for XND, MRUT, DJX (and XSP as the reference), 2019 - Oct 2026 where they exist;
            1-minute quotes at 14:00, 15:00 and 15:59 ET
  rules     live: 14:00 k=1.0, 15:00 k=0.5 (SPY range skip 1.4 / 1.5, same as live), wing = the product's smallest
            strike step >= $1 (the XSP-sized trade), shorts = nearest listed strikes to spot -/+ k x ATM straddle
  settle    the official close where FRED has it (XSP: SP500/10, XND: NASDAQ100/100, DJX: DJIA/100); otherwise
            put-call parity at 15:59 (MRUT)
  fills     entry at mid - 0.01 (Connor's real XSP fills averaged mid - 0.01); fees $2.21 per condor
  metric    return on risk per trade and win %, per slot; account growth at 5/10/20% stake; 2019-23 and 2024-Oct 2026
  decision  a product "has an edge at small size" only if BOTH slots combined are positive per trade after fees in EVERY
            period with >= 100 trades, and the 10% stake grows the account in each. Otherwise no.
Aggregates only (raw quotes stay in the private Actions cache).
"""
import os, sys, io, json, time, urllib.request, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
FEE, RISK = 2.21, 80.0
SLOTS = {"14:00": (1.0, 1.4), "15:00": (0.5, 1.5)}
TIMES = ("14:00", "15:00", "15:59")
ROOTS = ("XND", "MRUT", "DJX")
FRED = {"XSP": ("SP500", 10.0), "XND": ("NASDAQ100", 100.0), "DJX": ("DJIA", 100.0)}
BUDGET_S = float(os.environ.get("TIME_BUDGET_MIN", "300")) * 60
T0 = time.time()


def ms_of(h):
    a, b = map(int, h.split(":")); return (a * 60 + b) * 60000


def _safe(f, x):
    try:
        return f(x)
    except Exception as e:
        return e


def pull(root):
    import options_theta as OT
    path, ep = f"{RAW}/idx_{root.lower()}.parquet", f"{RAW}/idx_{root.lower()}_empty.json"
    have = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["d"])
    done = set(pd.to_datetime(have.d).dt.date) if len(have) else set()
    empty = set(dt.date.fromisoformat(x) for x in json.load(open(ep))) if os.path.exists(ep) else set()
    try:
        exps = OT.expirations(root)
    except Exception as e:
        print(f"::warning::{root}: no expirations ({str(e)[:120]})"); return have
    days = sorted(d for d in exps if dt.date(2019, 1, 1) <= d <= dt.date(2026, 10, 22) and d.weekday() < 5 and d not in done | empty)
    print(f"::notice::{root}: {len(exps)} expiries listed, {len(done)} cached, {len(days)} to pull", flush=True)

    def one(d):
        ds, parts = d.strftime("%Y%m%d"), []
        for t in TIMES:
            rows = OT.get_v2("/v2/bulk_hist/option/quote", root=root, exp=ds, start_date=ds, end_date=ds, ivl=60000,
                             start_time=ms_of(t), end_time=ms_of(t) + 120000, use_csv="false")
            if not rows:
                continue
            df = pd.DataFrame(rows); low = {c.lower(): c for c in df.columns}
            q = pd.DataFrame({"strike": pd.to_numeric(df[low["strike"]], errors="coerce"), "right": df[low["right"]].astype(str).str[0].str.upper(),
                              "ms": pd.to_numeric(df[low["ms_of_day"]], errors="coerce"),
                              "bid": pd.to_numeric(df[low["bid"]], errors="coerce"), "ask": pd.to_numeric(df[low["ask"]], errors="coerce")})
            q = q[q.ms == ms_of(t)]
            if len(q) and q.strike.median() > 20000:
                q["strike"] /= 1000
            if len(q):                                   # keep strikes within 5% of the at-the-money strike
                q2 = q[(q.ask > 0) & (q.bid > 0)]
                if len(q2):
                    piv = q2.pivot_table(index="strike", columns="right", values="ask")
                    if {"C", "P"} <= set(piv.columns):
                        atm = (piv.C - piv.P).abs().idxmin()
                        q = q[(q.strike >= atm * 0.95) & (q.strike <= atm * 1.05)]
            parts.append(q)
        if not parts:
            return None
        return pd.concat(parts).assign(d=pd.Timestamp(d)).astype({"strike": "float32", "bid": "float32", "ask": "float32", "ms": "int32"})

    bad = 0
    with ThreadPoolExecutor(2) as ex:
        for c0 in range(0, len(days), 40):
            if time.time() - T0 > BUDGET_S:
                print(f"::warning::time budget reached ({root} {c0}/{len(days)}) -- cached; re-run to resume"); raise SystemExit(0)
            chunk, add = days[c0:c0 + 40], []
            for d, r in zip(chunk, list(ex.map(lambda x: _safe(one, x), chunk))):
                if isinstance(r, Exception):
                    bad += 1
                    if bad <= 3:
                        print(f"::warning::{root} {d}: {str(r)[:150]}")
                elif r is not None and len(r):
                    add.append(r)
                else:
                    empty.add(d)
            if add:
                have = pd.concat([have] + add, ignore_index=True); have.to_parquet(path, index=False)
            json.dump(sorted(x.isoformat() for x in empty), open(ep, "w"))
            print(f"  {root} {c0 + len(chunk)}/{len(days)} days ({time.time() - T0:.0f}s)", flush=True)
    return have


def fred(series):
    raw = urllib.request.urlopen(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}", timeout=60).read()
    f = pd.read_csv(io.BytesIO(raw)); f.columns = ["d", "v"]; f["d"] = pd.to_datetime(f.d)
    return pd.to_numeric(f.v, errors="coerce").groupby(f.d).last().dropna()


def score(root, Q, rr):
    Q = Q[(Q.ask > 0) & (Q.ask >= Q.bid) & (Q.bid >= 0)].copy(); Q["d"] = pd.to_datetime(Q.d)
    off = None
    if root in FRED:
        try:
            s, div = FRED[root]; off = fred(s) / div
        except Exception as e:
            print(f"::warning::FRED {root}: {e}")
    rows, nsettle = [], {"official": 0, "parity": 0}
    for d, dq in Q.groupby("d"):
        B = {(int(t), round(float(k), 3), r): (b, a) for t, k, r, b, a in zip(dq.ms, dq.strike, dq.right, dq.bid, dq.ask)}
        def spot(t):
            ks = sorted({k for (tt, k, r) in B if tt == t and (t, k, "C") in B and (t, k, "P") in B})
            par = [(k, k + sum(B[(t, k, "C")]) / 2 - sum(B[(t, k, "P")]) / 2) for k in ks]
            return (min(par, key=lambda x: abs(x[0] - x[1]))[1], ks) if par else (None, ks)
        if off is not None and d in off.index:
            settle = float(off[d]); nsettle["official"] += 1
        else:
            settle, _ = spot(ms_of("15:59"))
            if settle is None:
                continue
            nsettle["parity"] += 1
        for et, (k, cut) in SLOTS.items():
            if not rr[et].get(d, np.nan) < cut:
                continue
            t = ms_of(et); S, ks = spot(t)
            if S is None:
                continue
            steps = np.diff(ks); step = float(np.median(steps[steps > 0])) if len(steps) else 1.0
            wing = max(1.0, step)
            atm = min(ks, key=lambda x: abs(x - S)); M = sum(B[(t, atm, "C")]) / 2 + sum(B[(t, atm, "P")]) / 2
            puts = [x for x in ks if x < S]; calls = [x for x in ks if x > S]
            if not puts or not calls:
                continue
            ps = min(puts, key=lambda x: abs(x - (S - k * M))); cs = min(calls, key=lambda x: abs(x - (S + k * M)))
            L = [(ps, "P", -1), (round(ps - wing, 3), "P", 1), (cs, "C", -1), (round(cs + wing, 3), "C", 1)]
            qq = [B.get((t, round(float(kk), 3), r)) for kk, r, _ in L]
            if any(x is None for x in qq):
                continue
            mid = sum(-s * sum(x) / 2 for x, (_, _, s) in zip(qq, L))
            if not 0.02 * wing < mid < 0.6 * wing:
                continue
            cr = mid - 0.01
            pay = sum(-s * (max(settle - kk, 0) if r == "C" else max(kk - settle, 0)) for kk, r, s in L)
            risk = wing - cr
            rows.append(dict(d=d, slot=et, ror=max((cr - pay) / risk, -1) - FEE / (risk * 100), win=pay < cr,
                             move=M / S * 100, spread=sum(x[1] - x[0] for x in qq) / wing, wing=wing))
    return pd.DataFrame(rows), nsettle


def main():
    f5 = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    f5["ts"] = pd.to_datetime(f5.ts); f5["d"] = f5.ts.dt.normalize(); f5["tm"] = f5.ts.dt.strftime("%H:%M")
    f5 = f5[(f5.tm >= "09:30") & (f5.tm < "16:00")]
    g = f5.groupby("d"); D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
    rng20 = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    rr = {et: (lambda pr: (pr.high.max() - pr.low.min()) / D.o / rng20)(f5[f5.tm < et].groupby("d")) for et in SLOTS}
    data = {r: pull(r) for r in ROOTS}
    xsp = pd.read_parquet(f"{RAW}/xsp_1m.parquet") if os.path.exists(f"{RAW}/xsp_1m.parquet") else None
    if xsp is not None:
        data = {"XSP": xsp, **data}
    for root, Q in data.items():
        if Q is None or not len(Q):
            print(f"::notice::{root}: no data"); continue
        R, ns = score(root, Q, rr)
        if not len(R):
            print(f"::notice::{root}: no scorable trades"); continue
        print(f"::notice::==== {root}: {R.d.nunique()} days {R.d.min():%Y-%m-%d}..{R.d.max():%Y-%m-%d}, wing {R.wing.median():g}, "
              f"settlement official {ns['official']} / parity-at-15:59 {ns['parity']} ====")
        ok = []
        for per, m in (("2019-23", R.d.dt.year <= 2023), ("2024-26", R.d.dt.year >= 2024)):
            X = R[m]
            if not len(X):
                continue
            for slot in SLOTS:
                Y = X[X.slot == slot]
                if len(Y):
                    print(f"::notice::{root} {per} {slot} ET n={len(Y)}: implied move {Y.move.mean():.3f}% | 4-leg spread {Y.spread.mean():.3f} of wing | "
                          f"wins {Y.win.mean()*100:.0f}% | RoR/trade after fees {Y.ror.mean()*100:+.1f}%")
            day = X.pivot_table(index="d", columns="slot", values="ror").fillna(0)
            gs = {st: np.exp(np.log1p(st / 2 * day.sum(axis=1)).mean() * 252) - 1 for st in (0.05, 0.10, 0.20)}
            print(f"::notice::{root} {per} both slots n={len(X)}: RoR/trade {X.ror.mean()*100:+.1f}% | account growth/yr "
                  + " | ".join(f"stake {int(st*100)}%: {v*100:+.0f}%" for st, v in gs.items()))
            if len(X) >= 100:
                ok.append(X.ror.mean() > 0 and gs[0.10] > 0)
        print(f"::notice::{root} DECISION (pre-registered): {'EDGE at small size' if ok and all(ok) else 'no edge' if ok else 'too few trades to judge'}")


if __name__ == "__main__":
    main()
