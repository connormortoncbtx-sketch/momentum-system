"""
research/index_condor.py -- the live 1pm condor rule on full-size cash-settled index options: SPX (complete data),
NDX and RUT (Dec 22, 2026; Connor: "Do it"). Goal: (a) confirm SPX on complete data, (b) find more INDEPENDENT
same-day trades for when the account reaches SPX size.

PRE-REGISTERED (written before any result; rules NOT tuned -- copied from live XSP 1pm):
  data      Databento OPRA.PILLAR cbbo-1m at 14:00 ET, same-day expiries of SPXW, NDXP, RUTW, 2023-03-28 .. 2026-12-18
            (Databento's OPRA history starts 2023-03-28). Raw quotes cached privately (Actions cache), never published.
  rule      14:00 ET; spot = put-call parity forward; M = ATM straddle; shorts = listed strikes nearest spot -/+ 0.5 x M;
            wings = smallest listed-step multiple >= 0.27% of spot (XSP's $2 at ~733); skip if the ETF's (SPY / QQQ / IWM)
            9:30-14:00 range >= 1.4 x its 20-day average range (live rule); quote guard: mid credit 2.5%..40% of wing.
  fills     primary: mid - 0.25 x (mid - natural); reference: mid. Fees $1.20 per leg ($4.80 per condor).
  settle    ETF 16:00 close x (index forward / ETF price) at 14:00 (same method as spx_check.py).
  periods   P1 = 2023-03-28 .. 2024-12-31, P2 = 2025-01-01 .. 2026-12-18.
  decision  an index PASSES if return on risk per trade (primary fills, after fees) >= +3% in BOTH periods, n >= 100 each.
            Also reported: daily correlation between indices (independence) and combined growth at a 15% total stake.
MODE=estimate prints the Databento cost only (free); MODE=run pulls (cap IDX_CAP, default $55) and analyses.
Aggregates only.
"""
import os, re, json, time, threading, urllib.request, urllib.parse, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
MODE = (os.environ.get("MODE") or "estimate").lower()
CAP = float(os.environ.get("IDX_CAP") or 55)   # Connor approved the full ~$49 run (Dec 22)
ROOTS = {"SPXW": "SPY", "NDXP": "QQQ", "RUTW": "IWM"}
K, CUT, WPCT, FEE_LEG = 0.5, 1.4, 0.0027, 1.20
START, END = dt.date(2023, 3, 28), dt.date(2026, 12, 18)
P2 = pd.Timestamp("2025-01-01")
OSI = re.compile(r"^(\w+?)\s*(\d{6})([CP])(\d{8})$")
lock = threading.Lock(); spent = [0.0]


def days():
    import pandas.tseries.offsets as o
    return [d.date() for d in pd.bdate_range(START, END)]


def kw(root, d):
    s = pd.Timestamp(f"{d} 14:00", tz="America/New_York").tz_convert("UTC")
    return dict(dataset="OPRA.PILLAR", schema="cbbo-1m", symbols=[f"{root}.OPT"], stype_in="parent",
                start=s.isoformat(), end=(s + pd.Timedelta(minutes=1)).isoformat())


def estimate(C):
    tot = 0.0
    for root in ROOTS:
        ds = days(); smp = ds[:: max(1, len(ds) // 8)][:8]; c = []
        for d in smp:
            try:
                c.append(C.metadata.get_cost(**kw(root, d)))
            except Exception as ex:
                print(f"::notice::{root} {d}: {str(ex)[:100]}")
        est = np.mean(c) * len(ds) if c else float("nan"); tot += est if est == est else 0
        print(f"::notice::{root}: ~${np.mean(c) if c else float('nan'):.4f}/day x {len(ds)} days = ~${est:.2f}")
    print(f"::notice::ESTIMATE total ~${tot:.2f} (cap ${CAP:.0f})")
    return tot


def pull(C, root):
    path = f"{RAW}/idx_{root.lower()}_1400.parquet"; ep = f"{RAW}/idx_{root.lower()}_1400_empty.json"
    have = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["d"])
    done = set(pd.to_datetime(have.d).dt.date) if len(have) else set()
    empty = set(json.load(open(ep))) if os.path.exists(ep) else set()
    todo = [d for d in days() if d not in done and str(d) not in empty]
    print(f"::notice::{root}: {len(done)} cached, {len(empty)} known-empty, {len(todo)} to pull", flush=True)
    add, emp = [], set(empty)

    def one(d):
        if spent[0] > CAP:
            return None
        try:
            c = C.metadata.get_cost(**kw(root, d))
            with lock:
                if spent[0] + c > CAP:
                    spent[0] = CAP + 1; return None
                spent[0] += c
            for a in range(3):
                try:
                    df = C.timeseries.get_range(**kw(root, d)).to_df().reset_index(); break
                except Exception as ex:
                    if a == 2 or "5" not in str(ex)[:4]:
                        raise
                    time.sleep(5)
        except Exception as ex:
            return ("err", d, str(ex)[:100])
        m = df.symbol.astype(str).str.strip().str.extract(OSI)
        df = df.assign(exp=m[1], right=m[2], strike=pd.to_numeric(m[3], errors="coerce") / 1000)
        df = df[df.exp == d.strftime("%y%m%d")]
        if not len(df):
            return ("empty", d, "")
        return pd.DataFrame({"d": pd.Timestamp(d), "strike": df.strike.astype("float32"), "right": df.right,
                             "bid": df.bid_px_00.astype("float32"), "ask": df.ask_px_00.astype("float32")})

    with ThreadPoolExecutor(8) as ex:
        for i, r in enumerate(ex.map(one, todo)):
            if r is None:
                continue
            if isinstance(r, tuple):
                if r[0] == "empty":
                    emp.add(str(r[1]))
                elif i < 5 or i % 100 == 0:
                    print(f"::notice::{root} {r[1]}: {r[2]}")
                continue
            add.append(r)
            if len(add) % 150 == 0:
                pd.concat([have] + add, ignore_index=True).to_parquet(path, index=False); json.dump(sorted(emp), open(ep, "w"))
    have = pd.concat([have] + add, ignore_index=True) if add else have
    have.to_parquet(path, index=False); json.dump(sorted(emp), open(ep, "w"))
    print(f"::notice::{root}: {len(set(pd.to_datetime(have.d)))} days with same-day quotes; spent so far ${spent[0]:.2f}", flush=True)
    return have


def etf_bars(sym):
    f = pd.read_parquet(f"{RD}/intraday_liquid/5m_{sym}.parquet"); f["ts"] = pd.to_datetime(f.ts)
    key, sec = os.environ.get("ALPACA_LIVE_KEY") or os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_LIVE_SECRET") or os.environ.get("ALPACA_API_SECRET")
    if key:
        rows, tok = [], None
        start = (f.ts.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        while True:
            q = dict(symbols=sym, timeframe="5Min", start=start, end=f"{END}T23:59:00Z", feed="sip", adjustment="raw", limit=10000)
            if tok:
                q["page_token"] = tok
            req = urllib.request.Request("https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(q),
                                         headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec})
            try:
                j = json.load(urllib.request.urlopen(req, timeout=30))
            except Exception as ex:
                print(f"::warning::{sym} bars: {str(ex)[:100]}"); break
            rows += j.get("bars", {}).get(sym, []); tok = j.get("next_page_token")
            if not tok:
                break
        if rows:
            b = pd.DataFrame(rows); b["ts"] = pd.to_datetime(b.t).dt.tz_convert("America/New_York").dt.tz_localize(None)
            f = pd.concat([f, b.rename(columns=dict(o="open", h="high", l="low", c="close"))[["ts", "open", "high", "low", "close"]]], ignore_index=True)
    f["d"] = f.ts.dt.normalize(); f["tm"] = f.ts.dt.strftime("%H:%M")
    f = f[(f.tm >= "09:30") & (f.tm < "16:00")].drop_duplicates("ts").sort_values("ts")
    g = f.groupby("d"); D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min(), "c": g.close.last()})
    rng20 = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    pre = f[f.tm < "14:00"].groupby("d"); rr = (pre.high.max() - pre.low.min()) / D.o / rng20
    p14 = f[f.tm == "14:00"].set_index("d").open
    print(f"::notice::{sym} bars through {f.ts.max():%Y-%m-%d}")
    return D.c, rr, p14


def trades(Q, etf):
    cl, rr, p14 = etf_bars(etf); out = []
    Q = Q[(Q.ask > 0) & (Q.ask >= Q.bid) & (Q.bid >= 0)]
    for d, q in Q.groupby(pd.to_datetime(Q.d)):
        if d not in cl.index or d not in p14.index or not rr.get(d, np.nan) < CUT:
            continue
        B = {(round(float(k), 3), r): (b, a) for k, r, b, a in zip(q.strike, q.right, q.bid, q.ask)}
        ks = sorted({k for k, r in B if (k, "C") in B and (k, "P") in B})
        if len(ks) < 5:
            continue
        mid = lambda k, r: sum(B[(k, r)]) / 2
        S = min(((k, k + mid(k, "C") - mid(k, "P")) for k in ks), key=lambda x: abs(x[0] - x[1]))[1]
        atm = min(ks, key=lambda k: abs(k - S)); M = mid(atm, "C") + mid(atm, "P")
        pk = sorted(k for k, r in B if r == "P"); ck = sorted(k for k, r in B if r == "C")
        ps = min(pk, key=lambda k: abs(k - (S - K * M))); cs = min(ck, key=lambda k: abs(k - (S + K * M)))
        near = [k for k in ks if abs(k - S) < 0.01 * S]
        step = min(np.diff(sorted(near))) if len(near) > 2 else 5.0
        w = step * np.ceil(WPCT * S / step - 1e-9)
        L = [(ps, "P", -1), (ps - w, "P", 1), (cs, "C", -1), (cs + w, "C", 1)]
        if any((round(k, 3), r) not in B for k, r, _ in L) or cs <= ps:
            continue
        qs = [B[(round(k, 3), r)] for k, r, _ in L]
        m_cr = sum(-s * (b + a) / 2 for (b, a), (_, _, s) in zip(qs, L))
        nat = sum((b if s < 0 else -a) for (b, a), (_, _, s) in zip(qs, L))
        if not 0.025 * w <= m_cr <= 0.40 * w:
            continue
        settle = float(cl[d]) * S / float(p14[d])
        pay = sum(-s * (max(settle - k, 0) if r == "C" else max(k - settle, 0)) for k, r, s in L)
        fee = 4 * FEE_LEG / 100
        for lab, cr in (("q", m_cr - 0.25 * (m_cr - nat)), ("mid", m_cr)):
            out.append(dict(d=d, fill=lab, r=(cr - pay - fee) / (w - cr), w=w, wpct=w / S, crpct=cr / w))
    return pd.DataFrame(out)


def growth(r, f=0.15):
    g = np.log1p(f * r.clip(lower=-1)).sum(); yrs = max((r.index.max() - r.index.min()).days / 365.25, 0.1)
    return np.expm1(g / yrs)


def main():
    import databento as dbn
    C = dbn.Historical(os.environ["DATABENTO_API_KEY"])
    est = estimate(C)
    if MODE != "run":
        return
    if est > CAP:
        print(f"::warning::estimate ${est:.2f} exceeds cap ${CAP:.0f}; pulling until the cap, in root order")
    res = {}
    for root, etf in ROOTS.items():
        T = trades(pull(C, root), etf)
        if not len(T):
            print(f"::notice::{root}: no trades"); continue
        res[root] = T
        print(f"::notice::==== {root} ({etf} skip) wing median {T.wpct.median():.2%} of spot, credit {T.crpct.median():.0%} of wing ====")
        ok = True
        for pl, sel in (("P1 2023-24", T.d < P2), ("P2 2025-26", T.d >= P2)):
            for fl in ("q", "mid"):
                x = T[sel & (T.fill == fl)].r
                if not len(x):
                    continue
                t = x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 else float("nan")
                print(f"::notice::{root} {pl} [{'quarter-spread' if fl == 'q' else 'mid'}]: n {len(x)}, win {(x > 0).mean():.0%}, "
                      f"{x.mean():+.1%}/trade (t {t:.1f}), 15% stake {growth(x.set_axis(T[sel & (T.fill == fl)].d)):+.0%}/yr")
                if fl == "q":
                    ok &= len(x) >= 100 and x.mean() >= 0.03
        print(f"::notice::DECISION {root}: {'PASSES' if ok else 'fails'} (>= +3%/trade after fees at quarter-spread fills, both periods, n >= 100)")
    if len(res) > 1:
        W = pd.DataFrame({k: v[v.fill == "q"].set_index("d").r for k, v in res.items()})
        print(f"::notice::daily correlation (common days):\n{W.corr().round(2).to_string()}")
        for combo in (["SPXW"], ["SPXW", "NDXP"], ["SPXW", "RUTW"], list(res)):
            if not all(c in W for c in combo):
                continue
            X = W[combo].dropna(); comb = X.mean(axis=1)    # 15% total stake split evenly across the indices
            print(f"::notice::combined {'+'.join(combo)} on {len(X)} common days: {comb.mean():+.1%}/day on risk, "
                  f"15% total stake {growth(comb):+.0%}/yr; P2 only {growth(comb[comb.index >= P2]):+.0%}/yr")


if __name__ == "__main__":
    main()
