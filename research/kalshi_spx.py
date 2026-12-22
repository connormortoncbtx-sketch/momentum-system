"""
research/kalshi_spx.py -- are Kalshi's same-day S&P 500 markets mispriced vs outcomes / vs the options market?
(Dec 22, 2026; Connor: "dig deep ... get us to 300% a year"). Public Kalshi API only (no scraping, no keys).
MODE=calib (PRE-REGISTERED Dec 22, before any result):
  markets   KXINXU daily-close events (H1600), Nov 4 - Dec 18 2026 (days with both Kalshi history and cached SPXW quotes);
            strikes within 3% of the 14:00 options forward.
  prices    Kalshi yes bid / ask from the 1-minute candle ending at 14:00-14:01 ET.
  fair      options-implied P(close >= K) at 14:00 ET from SPXW same-day quotes (OTM side: call or put vertical slope).
  trade     buy YES at the ask if fair - ask - fee >= 0.05; buy NO at (1 - bid) if bid - fair - fee >= 0.05.
            Fee = ceil-to-cent(0.07 x p x (1 - p)) per contract (Kalshi's general taker fee; 0.035 also reported).
  metric    profit per $ risked, pooled; t-stat over DAYS (day = one bet cluster); halves Nov / Dec.
  decision  "edge" only if profit per $ > 0 with day t >= 2 in the pooled data AND > 0 in both halves. Otherwise no.
            Also: calibration table (Kalshi mid bucket vs realised frequency vs options fair) and traded volume per market.
MODE=probe: list the S&P series that exist, how many settled markets, date range, volume, sample fields, and whether
candlesticks are public. Aggregates only.
"""
import os, json, time, urllib.request, urllib.parse
BASE = "https://api.elections.kalshi.com/trade-api/v2"
MODE = (os.environ.get("MODE") or "probe").lower()


def get(path, **q):
    url = f"{BASE}{path}" + ("?" + urllib.parse.urlencode(q) if q else "")
    for a in range(4):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "momentum-research"}), timeout=30))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(2 + 2 * a); continue
            return {"_error": f"{e.code} {e.read()[:200]!r}"}
        except Exception as e:
            time.sleep(2); err = str(e)
    return {"_error": err}


def markets(series, status="settled", cap=20000):
    out, cur = [], None
    while len(out) < cap:
        q = dict(series_ticker=series, status=status, limit=1000)
        if cur:
            q["cursor"] = cur
        j = get("/markets", **q)
        if "_error" in j:
            print(f"::notice::{series}: {j['_error']}"); break
        out += j.get("markets", []); cur = j.get("cursor")
        if not cur or not j.get("markets"):
            break
    return out


def probe():
    j = get("/series", category="Financials")
    sers = [s.get("ticker") for s in j.get("series", [])] if "_error" not in j else []
    print(f"::notice::Financials series: {len(sers)}; S&P-like: {[s for s in sers if 'INX' in s or 'SPX' in s or 'SP5' in s][:30]}")
    for s in sorted(set(["KXINX", "KXINXU", "INX", "INXD", "INXU", "INXZ"] + [x for x in sers if "INX" in x])):
        m = markets(s)
        if not m:
            print(f"::notice::{s}: 0 settled markets"); continue
        ct = sorted(x.get("close_time", "") for x in m); ev = {x.get("event_ticker") for x in m}
        vol = sum(int(x.get("volume") or 0) for x in m)
        print(f"::notice::{s}: {len(m)} settled markets in {len(ev)} events, {ct[0][:10]}..{ct[-1][:10]}, total volume {vol:,} contracts, "
              f"median per market {sorted(int(x.get('volume') or 0) for x in m)[len(m)//2]:,}")
        x = m[-1]
        print(f"::notice::  sample {x.get('ticker')}: " + json.dumps({k: x.get(k) for k in ('strike_type', 'floor_strike', 'cap_strike', 'result', 'last_price', 'close_time', 'open_time', 'volume', 'expiration_value')})[:400])
        t = x.get("ticker"); c = x.get("close_time")
        import datetime as dt
        end = int(dt.datetime.fromisoformat(c.replace("Z", "+00:00")).timestamp()); st = end - 6 * 3600
        cj = get(f"/series/{s}/markets/{t}/candlesticks", start_ts=st, end_ts=end, period_interval=1)
        n = len(cj.get("candlesticks", [])) if "_error" not in cj else 0
        print(f"::notice::  candlesticks (1-min, last 6h): {cj.get('_error') or f'{n} bars'}" + (f"; sample {json.dumps(cj['candlesticks'][n//2])[:300]}" if n else ""))
        tj = get("/markets/trades", ticker=t, limit=5)
        print(f"::notice::  trades endpoint: {tj.get('_error') or str(len(tj.get('trades', []))) + ' trades returned'}")


def calib():
    import math, datetime as dt
    import numpy as np, pandas as pd
    RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
    Q = pd.read_parquet(f"{RAW}/idx_spxw_1400.parquet"); Q["d"] = pd.to_datetime(Q.d)
    Q = Q[(Q.ask > 0) & (Q.ask >= Q.bid) & (Q.bid >= 0)]
    fair, fwd = {}, {}
    for d, q in Q[Q.d >= "2026-11-01"].groupby("d"):
        B = {(float(k), r): (b + a) / 2 for k, r, b, a in zip(q.strike, q.right, q.bid, q.ask)}
        ks = sorted({k for k, r in B if (k, "C") in B and (k, "P") in B})
        if len(ks) < 10:
            continue
        F = min(((k, k + B[(k, "C")] - B[(k, "P")]) for k in ks), key=lambda x: abs(x[0] - x[1]))[1]
        fwd[d.date()] = F
        def P_above(K, B=B, ks=ks, F=F):        # Dec 22 fix: bind this day's book (closure late-binding bug)
            side = "C" if K >= F else "P"; kk = [k for k in ks if (k, side) in B]
            lo = max([k for k in kk if k <= K], default=None); hi = min([k for k in kk if k > K], default=None)
            if lo is None or hi is None:
                return None
            sl = (B[(lo, side)] - B[(hi, side)]) / (hi - lo)          # call: -dC/dK = P(S>K); put: dP/dK = P(S<K)
            return min(max(sl if side == "C" else 1 + sl, 0), 1)
        fair[d.date()] = P_above
    print(f"::notice::options fair odds available for {len(fair)} days ({min(fair)}..{max(fair)})")
    ms = [m for m in markets("KXINXU", cap=200000) if str(m.get("event_ticker", "")).endswith("H1600")]
    rows = []
    for m in ms:
        ct = dt.datetime.fromisoformat(m["close_time"].replace("Z", "+00:00"))
        d = pd.Timestamp(ct).tz_convert("America/New_York").date()
        K = m.get("floor_strike")
        if d not in fair or K is None or m.get("result") not in ("yes", "no") or abs(K / fwd[d] - 1) > 0.03:
            continue
        t14 = int(pd.Timestamp(f"{d} 14:00", tz="America/New_York").timestamp())
        cj = get(f"/series/KXINXU/markets/{m['ticker']}/candlesticks", start_ts=t14 - 300, end_ts=int(ct.timestamp()), period_interval=1)
        bars = cj.get("candlesticks", []) if "_error" not in cj else []
        pre = [b for b in bars if b["end_period_ts"] <= t14 + 60]
        if not pre:
            continue
        b0 = pre[-1]; kb = float(b0.get("yes_bid", {}).get("close_dollars") or 0); ka = float(b0.get("yes_ask", {}).get("close_dollars") or 0)
        vol = sum(float(b.get("volume_fp") or 0) for b in bars)
        fp = fair[d](K)
        if fp is None:
            continue
        rows.append(dict(d=d, K=K, y=1 if m["result"] == "yes" else 0, kb=kb, ka=ka, fair=fp, vol=vol))
        time.sleep(0.05)
    D = pd.DataFrame(rows)
    print(f"::notice::{len(D)} Kalshi daily-close markets scored on {D.d.nunique()} days; median traded after 14:00 per market {D.vol.median():.0f} contracts")
    D["mid"] = np.where((D.ka > 0) & (D.kb > 0), (D.ka + D.kb) / 2, np.nan)
    D["bkt"] = pd.cut(D.mid, [0, .05, .15, .35, .65, .85, .95, 1.0])
    for b, g in D.dropna(subset=["mid"]).groupby("bkt", observed=True):
        print(f"::notice::  calib Kalshi mid {b}: n {len(g)}, Kalshi {g.mid.mean():.3f}, options fair {g.fair.mean():.3f}, actual {g.y.mean():.3f}, spread {(g.ka - g.kb).mean():.3f}")
    for mult in (0.07, 0.035):
        fee = lambda p: math.ceil(mult * p * (1 - p) * 100 - 1e-9) / 100
        T = []
        for r in D.itertuples():
            if 0 < r.ka < 1 and r.fair - r.ka - fee(r.ka) >= 0.05:
                T.append(dict(d=r.d, side="yes", risk=r.ka + fee(r.ka), pnl=r.y - r.ka - fee(r.ka)))
            if 0 < r.kb < 1 and r.kb - r.fair - fee(1 - r.kb) >= 0.05:
                T.append(dict(d=r.d, side="no", risk=1 - r.kb + fee(1 - r.kb), pnl=(1 - r.y) - (1 - r.kb) - fee(1 - r.kb)))
        T = pd.DataFrame(T)
        if not len(T):
            print(f"::notice::fee x{mult}: no trades pass the 5-cent threshold"); continue
        def summ(x):
            g = x.groupby("d").agg(p=("pnl", "sum"), r=("risk", "sum")); dr = g.p / g.r
            t = dr.mean() / dr.std() * np.sqrt(len(dr)) if len(dr) > 2 else float("nan")
            return x.pnl.sum() / x.risk.sum(), t, len(x), len(g)
        a, ta, n, nd = summ(T)
        h1 = summ(T[pd.to_datetime(T.d) < "2026-12-01"]); h2 = summ(T[pd.to_datetime(T.d) >= "2026-12-01"])
        by = T.groupby("side").apply(lambda x: f"{x.pnl.sum() / x.risk.sum():+.1%} (n {len(x)})").to_dict()
        print(f"::notice::fee x{mult}: {n} trades on {nd} days, {a:+.1%} per $ risked (day t {ta:.1f}); Nov {h1[0]:+.1%} (n {h1[2]}), Dec {h2[0]:+.1%} (n {h2[2]}); by side {by}")
        if mult == 0.07:
            ok = a > 0 and ta >= 2 and h1[0] > 0 and h2[0] > 0
            print(f"::notice::DECISION (fee x0.07): {'EDGE' if ok else 'no edge shown'}")


if __name__ == "__main__":
    calib() if MODE == "calib" else probe()
