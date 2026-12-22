"""
research/kalshi_spx.py -- are Kalshi's same-day S&P 500 markets mispriced vs outcomes / vs the options market?
(Dec 22, 2026; Connor: "dig deep ... get us to 300% a year"). Public Kalshi API only (no scraping, no keys).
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


if __name__ == "__main__":
    probe()
