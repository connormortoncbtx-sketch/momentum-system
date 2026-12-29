"""
research/weekly_condor.py -- weekly iron condors on XSP, SPX and SPY (Dec 29, 2026; Connor: "Ready set go").

PRE-REGISTERED (written before any data was bought):
  data      Databento OPRA cbbo-1m snapshots: Monday 14:00 ET (entry; Tuesday if Monday is closed) and 15:30 ET on the
            week's last expiry day (Friday, or Thursday if Friday is a holiday). Whole parent chain pulled, only that
            week's expiry kept. Apr 2023 - Dec 2026. Cost cap $25 (estimate ~$21). Raw quotes cached privately.
  trade     M = ATM straddle for the week's expiry at entry (the week's expected move). Shorts at the listed strikes
            nearest spot -/+ k x M, wings w x M beyond (rounded to the strike step, >= 1 step). Variants k in {0.5, 1.0},
            w in {0.5, 1.0} -> 4 per instrument. Entry fill mid - 0.25 x (mid - natural). Quote guard: credit 5-60% of wing.
  exits     XSP / SPX: hold to the cash settlement (Friday close): settle = index forward at Fri 15:30 (put-call parity of
            the expiring options) x SPY close / SPY at 15:30.
            SPY: (a) CLOSE the whole condor Friday 15:30 at mid + 0.25 x (natural - mid) -> no assignment possible;
                 (b) shown for reference only: hold to the SPY close (ignores assignment).
            SPY also SKIPS quarterly dividend weeks (week containing the 3rd Friday of Mar/Jun/Sep/Dec) -> avoids the
            pre-dividend early exercise of short calls.
  fees      XSP $0.5525/leg (Alpaca), SPX $1.20/leg, SPY $0.10/leg each way.
  periods   P1 2023-04..2024-12 (pick the best variant per instrument by growth at a 15% stake); P2 2025-26 held out.
  pass      the P1-picked variant makes >= +3% of risk per trade in BOTH periods (n >= 40 each) after fees.
  report    every variant (transparency), win rate, growth at 15%/week, Kelly, worst week, and the stake each needs.
Aggregates only.
"""
import os, re, json, sys, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw"); RD = os.environ.get("RESEARCH_DATA", "research_data")
CAP = float(os.environ.get("WK_CAP") or 25)
OSI = re.compile(r"^(\w+?)\s*(\d{6})([CP])(\d{8})$")
ROOTS = {"XSP": dict(step=1.0, fee=0.5525, cash=True), "SPXW": dict(step=5.0, fee=1.20, cash=True), "SPY": dict(step=1.0, fee=0.10, cash=False)}
P2 = pd.Timestamp("2025-01-01")
lock = threading.Lock(); spent = [0.0]


def snap(C, root, day, hhmm):
    s = pd.Timestamp(f"{day:%Y-%m-%d} {hhmm}", tz="America/New_York").tz_convert("UTC")
    kw = dict(dataset="OPRA.PILLAR", schema="cbbo-1m", symbols=[f"{root}.OPT"], stype_in="parent", start=s.isoformat(), end=(s + pd.Timedelta(minutes=1)).isoformat())
    try:
        c = C.metadata.get_cost(**kw)
        with lock:
            if spent[0] + c > CAP:
                return "cap"
            spent[0] += c
        df = C.timeseries.get_range(**kw).to_df().reset_index()
    except Exception as ex:
        return "err:" + str(ex)[:80]
    if not len(df):
        return None
    m = df.symbol.astype(str).str.strip().str.extract(OSI)
    return pd.DataFrame({"exp": pd.to_datetime(m[1], format="%y%m%d", errors="coerce"), "right": m[2],
                         "strike": pd.to_numeric(m[3], errors="coerce") / 1000, "bid": df.bid_px_00.astype(float), "ask": df.ask_px_00.astype(float)})


def pull(C, root):
    path = f"{RAW}/wk_{root.lower()}.parquet"
    have = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["week"])
    done = set(pd.to_datetime(have.week)) if len(have) else set()
    weeks = [w for w in pd.date_range("2023-04-03", "2026-12-21", freq="W-MON") if w not in done]
    print(f"::notice::{root}: {len(done)} weeks cached, {len(weeks)} to pull", flush=True)

    def one(w):
        for e in (w, w + pd.Timedelta(days=1)):                      # Monday, else Tuesday
            q = snap(C, root, e, "14:00")
            if isinstance(q, str):
                return q
            if q is not None and len(q):
                break
        else:
            return None
        fri = w + pd.Timedelta(days=4); thu = w + pd.Timedelta(days=3)
        exps = sorted(x for x in q.exp.dropna().unique() if thu <= x <= fri)
        if not exps:
            return None
        ex = exps[-1]; q = q[q.exp == ex]
        z = snap(C, root, ex, "15:30")
        if isinstance(z, str) or z is None:
            return z if isinstance(z, str) else None
        z = z[z.exp == ex]
        return pd.concat([q.assign(snap="entry", when=e), z.assign(snap="exit", when=ex)]).assign(week=w)

    add = []
    with ThreadPoolExecutor(8) as exr:
        for r in exr.map(one, weeks):
            if isinstance(r, pd.DataFrame):
                add.append(r)
            elif isinstance(r, str) and r != "cap" and len(add) < 3:
                print(f"::notice::{root}: {r}")
    if add:
        have = pd.concat([have] + add, ignore_index=True); have.to_parquet(path, index=False)
    print(f"::notice::{root}: {have.week.nunique() if len(have) else 0} weeks; spent so far ${spent[0]:.2f}", flush=True)
    return have


def spy_bars():
    import index_condor as IC
    f = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet"); f["ts"] = pd.to_datetime(f.ts)
    _ = IC.etf_bars  # ensure module import works
    key, sec = os.environ.get("ALPACA_LIVE_KEY") or os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_LIVE_SECRET") or os.environ.get("ALPACA_SECRET_KEY")
    if key:
        import urllib.request, urllib.parse
        rows, tok = [], None
        while True:
            qq = dict(symbols="SPY", timeframe="5Min", start=(f.ts.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), end="2026-12-27T00:00:00Z", feed="sip", adjustment="raw", limit=10000)
            if tok:
                qq["page_token"] = tok
            try:
                j = json.load(urllib.request.urlopen(urllib.request.Request("https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(qq), headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec}), timeout=30))
            except Exception as ex:
                print(f"::warning::SPY bars: {str(ex)[:80]}"); break
            rows += j.get("bars", {}).get("SPY", []); tok = j.get("next_page_token")
            if not tok:
                break
        if rows:
            b = pd.DataFrame(rows); b["ts"] = pd.to_datetime(b.t).dt.tz_convert("America/New_York").dt.tz_localize(None)
            f = pd.concat([f, b.rename(columns=dict(o="open", h="high", l="low", c="close"))[["ts", "open", "high", "low", "close"]]], ignore_index=True)
    f = f.drop_duplicates("ts").sort_values("ts"); f["d"] = f.ts.dt.normalize(); f["tm"] = f.ts.dt.strftime("%H:%M")
    f = f[(f.tm >= "09:30") & (f.tm < "16:00")]
    close = f.groupby("d").close.last(); p1530 = f[f.tm == "15:30"].set_index("d").open
    return close, p1530


def book(q):
    q = q[(q.ask > 0) & (q.ask >= q.bid) & (q.bid >= 0)]
    return {(round(float(k), 3), r): (float(b), float(a)) for k, r, b, a in zip(q.strike, q.right, q.bid, q.ask)}


def fwd(B):
    ks = sorted({k for k, r in B if (k, "C") in B and (k, "P") in B})
    if len(ks) < 5:
        return None, None
    mid = lambda k, r: sum(B[(k, r)]) / 2
    S = min(((k, k + mid(k, "C") - mid(k, "P")) for k in ks), key=lambda x: abs(x[0] - x[1]))[1]
    atm = min(ks, key=lambda k: abs(k - S))
    return S, mid(atm, "C") + mid(atm, "P")


def dividend_week(w):
    if w.month not in (3, 6, 9, 12):
        return False
    first = pd.Timestamp(w.year, w.month, 1); fr3 = first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)
    return w <= fr3 <= w + pd.Timedelta(days=4)


def trades(D, root, close, p1530):
    cfg = ROOTS[root]; out = []
    for w, g in D.groupby(pd.to_datetime(D.week)):
        E = book(g[g.snap == "entry"]); X = book(g[g.snap == "exit"]); ex = pd.Timestamp(g.exp.iloc[0]).normalize()
        S, M = fwd(E)
        if S is None or M <= 0:
            continue
        if cfg["cash"]:
            Sx, _ = fwd(X)
            if Sx is None or ex not in close.index or ex not in p1530.index:
                continue
            settle = Sx * float(close[ex]) / float(p1530[ex])
        else:
            if ex not in close.index:
                continue
            settle = float(close[ex])
        st = cfg["step"]
        for k in (0.5, 1.0):
            for wm in (0.5, 1.0):
                ps = round((S - k * M) / st) * st; cs = round((S + k * M) / st) * st; wd = max(st, round(wm * M / st) * st)
                L = [(ps, "P", -1), (ps - wd, "P", 1), (cs, "C", -1), (cs + wd, "C", 1)]
                if cs <= ps or any((round(x, 3), r) not in E for x, r, _ in L):
                    continue
                qs = [E[(round(x, 3), r)] for x, r, _ in L]
                mid = sum(-s * (b + a) / 2 for (b, a), (_, _, s) in zip(qs, L)); nat = sum((b if s < 0 else -a) for (b, a), (_, _, s) in zip(qs, L))
                if not 0.05 * wd <= mid <= 0.60 * wd:
                    continue
                cr = mid - 0.25 * (mid - nat); risk = wd - cr
                pay = sum(-s * (max(settle - x, 0) if r == "C" else max(x - settle, 0)) for x, r, s in L)
                fee = 4 * cfg["fee"] / 100
                rec = dict(week=w, k=k, wm=wm, wd=wd, wpct=wd / S, risk_pct=risk / S, hold=(cr - pay - fee) / risk, div=dividend_week(w))
                if not cfg["cash"]:
                    if all((round(x, 3), r) in X for x, r, _ in L):
                        xq = [X[(round(x, 3), r)] for x, r, _ in L]
                        xmid = sum(-s * (b + a) / 2 for (b, a), (_, _, s) in zip(xq, L)); xnat = sum((a if s < 0 else -b) for (b, a), (_, _, s) in zip(xq, L))
                        cost = xmid + 0.25 * (xnat - xmid)                  # buy back the condor at Fri 15:30
                        rec["close1530"] = (cr - cost - 2 * fee) / risk
                    else:
                        rec["close1530"] = np.nan
                out.append(rec)
    return pd.DataFrame(out)


def growth(x, f=0.15):
    x = x.dropna().clip(lower=-1)
    return np.expm1(np.log1p(f * x).mean() * 52) if len(x) else float("nan")


def kelly(x):
    x = x.dropna().clip(lower=-1); grid = np.arange(0.01, 0.61, 0.01)
    return grid[int(np.argmax([np.log1p(f * x).sum() for f in grid]))] if len(x) else float("nan")


def main():
    import databento as dbn
    C = dbn.Historical(os.environ["DATABENTO_API_KEY"])
    close, p1530 = spy_bars()
    for root in ROOTS:
        D = pull(C, root)
        if not len(D):
            continue
        T = trades(D, root, close, p1530)
        if not len(T):
            print(f"::notice::{root}: no trades"); continue
        col = "hold" if ROOTS[root]["cash"] else "close1530"
        if not ROOTS[root]["cash"]:
            T = T[~T["div"]]
        best, bg = None, -9
        for (k, wm), g in T.groupby(["k", "wm"]):
            p1 = g[g.week < P2][col]; p2 = g[g.week >= P2][col]
            line = (f"::notice::{root} k {k} wings {wm}xM ({g.wpct.median():.2%} of spot, risk {g.risk_pct.median():.2%}): "
                    f"P1 n {p1.count()}, win {(p1 > 0).mean():.0%}, {p1.mean()*100:+.1f}%/trade, 15% {growth(p1)*100:+.0f}%/yr, Kelly {kelly(p1)*100:.0f}% | "
                    f"P2 n {p2.count()}, win {(p2 > 0).mean():.0%}, {p2.mean()*100:+.1f}%/trade, 15% {growth(p2)*100:+.0f}%/yr, Kelly {kelly(p2)*100:.0f}%, worst {p2.min()*100:.0f}%")
            if not ROOTS[root]["cash"]:
                line += f" | hold-to-close (ignores assignment) P1 {g[g.week < P2].hold.mean()*100:+.1f}% / P2 {g[g.week >= P2].hold.mean()*100:+.1f}%"
            print(line)
            if growth(p1) > bg:
                best, bg = (k, wm), growth(p1)
        g = T[(T.k == best[0]) & (T.wm == best[1])]; p1 = g[g.week < P2][col]; p2 = g[g.week >= P2][col]
        ok = p1.count() >= 40 and p2.count() >= 40 and p1.mean() >= 0.03 and p2.mean() >= 0.03
        print(f"::notice::DECISION {root}: P1-picked k {best[0]} wings {best[1]}xM -> P1 {p1.mean()*100:+.1f}% / P2 (held out) {p2.mean()*100:+.1f}%/trade -> {'PASSES' if ok else 'fails'}"
              f"; one contract risks ~{g.risk_pct.median():.2%} of the index level")
    print(f"::notice::Databento spent ${spent[0]:.2f}")


if __name__ == "__main__":
    main()
