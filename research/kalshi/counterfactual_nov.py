"""
research/kalshi/counterfactual_nov.py -- what would the Kalshi weather market maker have done if it had kept running
after Connor stopped it on Nov 12, 2026? (Connor, Nov 30: "pull the api data and see what would've happened based on
the logic we'd have used if things were running normally")

Replays the bot's logic at the time it stopped on Kalshi's public data (no keys):
  cities      the 11 live series (ATL AUS BOS CHI DAL DEN LAX LV MIA NY PHIL)
  quotes      post-only bids OFFSET 2c behind the best bid on both sides (best bid/ask = the previous 1-minute candle's
              close), SIZE 5, only the favourite side (price paid >= 50c), no new exposure in minutes :45-:59 (quiet),
              markets 1-48 h before close, per-market |position| <= 25, city-day cap 15 contracts
  fills       a resting bid at q fills when a taker trade prints at q or through it (YES bid: taker sold YES at <= q;
              NO bid: taker bought YES at >= 100 - q), up to SIZE per side per market per minute, re-quoted next minute
  P&L         held to settlement, makers pay no fee on these series
Calibration: the same replay over the live window (Oct 27 - Nov 12) is compared with the bot's ACTUAL results in
kmm-reports (5,757 contracts, -1.04c per contract, CURRENT logic) -- the replay's fill model is only as good as that
match. Then the counterfactual window Nov 13 - Nov 29.
Output: research_data/results/kalshi_counterfactual_{fills,daily}.csv + printed summary.
"""
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

RD = os.environ.get("RESEARCH_DATA", "research_data")
API = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = ["KXHIGHTATL", "KXHIGHAUS", "KXHIGHTBOS", "KXHIGHCHI", "KXHIGHTDAL", "KXHIGHDEN", "KXHIGHLAX", "KXHIGHTLV",
          "KXHIGHMIA", "KXHIGHNY", "KXHIGHPHIL"]
OFFSET, SIZE, FAV_MIN, INV_CAP, CITY_CAP = 2, 5, 50, 25, 15
QUIET = (45, 59)
MIN_H, MAX_H = 1, 48
WINDOWS = {"live (calibration) Oct 27 - Nov 12": ("2026-10-27", "2026-11-12"),
           "counterfactual Nov 13 - Nov 29": ("2026-11-13", "2026-11-29")}


def get(path, **q):
    url = f"{API}{path}?{urllib.parse.urlencode(q)}"
    for i in range(6):
        time.sleep(0.09)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {}
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    return {}


def markets(series, a, b):
    lo = int(pd.Timestamp(a, tz="UTC").timestamp()); hi = int((pd.Timestamp(b, tz="UTC") + pd.Timedelta(days=2)).timestamp())
    out, cur = [], None
    while True:
        q = dict(series_ticker=series, min_close_ts=lo, max_close_ts=hi, limit=1000)
        if cur:
            q["cursor"] = cur
        d = get("/markets", **q)
        out += d.get("markets", [])
        cur = d.get("cursor")
        if not cur or not d.get("markets"):
            return out


def trades(ticker):
    out, cur = [], None
    for _ in range(50):
        q = dict(ticker=ticker, limit=1000)
        if cur:
            q["cursor"] = cur
        d = get("/markets/trades", **q)
        out += d.get("trades", [])
        cur = d.get("cursor")
        if not cur or not d.get("trades"):
            break
    return out


def candles(series, ticker, close_ts):
    d = get(f"/series/{series}/markets/{ticker}/candlesticks", start_ts=close_ts - (MAX_H + 2) * 3600, end_ts=close_ts,
            period_interval=1)
    rows = {}
    for c in d.get("candlesticks", []):
        bid, ask = c.get("yes_bid") or {}, c.get("yes_ask") or {}
        b = bid.get("close") if bid.get("close") is not None else (float(bid["close_dollars"]) * 100 if bid.get("close_dollars") else None)
        a_ = ask.get("close") if ask.get("close") is not None else (float(ask["close_dollars"]) * 100 if ask.get("close_dollars") else None)
        rows[int(c["end_period_ts"])] = (b, a_)
    return rows


def price_c(t):
    if t.get("yes_price") is not None:
        return float(t["yes_price"])
    return float(t["yes_price_dollars"]) * 100


def simulate_event(ms, series):
    """ms: markets of one city-day. Returns fills [(ticker, side, price_c, n, ts)]."""
    info = {}
    allt = []
    for m in ms:
        if m.get("result") not in ("yes", "no"):
            continue
        close_ts = int(pd.Timestamp(m["close_time"]).timestamp())
        cs = candles(series, m["ticker"], close_ts)
        if not cs:
            continue
        info[m["ticker"]] = dict(close=close_ts, cs=cs, keys=sorted(cs), R=1 if m["result"] == "yes" else 0)
        for t in trades(m["ticker"]):
            ts = int(pd.Timestamp(t["created_time"]).timestamp())
            allt.append((ts, m["ticker"], t.get("taker_side"), price_c(t), int(float(t.get("count") or t.get("count_fp") or 1))))
    allt.sort()
    pos, total, used, fills = {}, 0, set(), []
    import bisect
    for ts, tk, taker, p, n in allt:
        I = info.get(tk)
        if not I:
            continue
        h = (I["close"] - ts) / 3600
        if not (MIN_H <= h <= MAX_H):
            continue
        minute = dt.datetime.fromtimestamp(ts, dt.timezone.utc).minute
        if QUIET[0] <= minute <= QUIET[1]:
            continue
        k = bisect.bisect_left(I["keys"], ts - ts % 60) - 1          # last candle closed before this minute
        if k < 0:
            continue
        b, a = I["cs"][I["keys"][k]]
        if b is None or a is None:
            continue
        side = qp = None
        if taker == "no" and b - OFFSET >= FAV_MIN and p <= b - OFFSET:       # taker sold YES into our YES bid
            side, qp = "yes", b - OFFSET
        elif taker == "yes" and (100 - a) - OFFSET >= FAV_MIN and p >= 100 - ((100 - a) - OFFSET):   # into our NO bid
            side, qp = "no", (100 - a) - OFFSET
        if side is None:
            continue
        key = (tk, side, ts // 60)
        if key in used:
            continue
        cur = pos.get(tk, 0)
        adds = (side == "yes" and cur >= 0) or (side == "no" and cur <= 0)
        room = min(INV_CAP - abs(cur), CITY_CAP - total) if adds else SIZE
        q = min(SIZE, n, max(room, 0))
        if q <= 0:
            continue
        used.add(key)
        pos[tk] = cur + (q if side == "yes" else -q)
        total += q if adds else -q
        pnl = q * ((I["R"] - qp / 100) if side == "yes" else ((1 - I["R"]) - qp / 100))
        fills.append(dict(ticker=tk, series=series, side=side, price_c=qp, n=q, ts=ts, pnl=pnl))
    return fills


def main():
    os.makedirs(f"{RD}/results", exist_ok=True)
    out = []
    a0, b0 = min(v[0] for v in WINDOWS.values()), max(v[1] for v in WINDOWS.values())
    for s in SERIES:
        ms = markets(s, a0, b0)
        ev = {}
        for m in ms:
            ev.setdefault(m["event_ticker"], []).append(m)
        print(f"{s}: {len(ms)} markets, {len(ev)} city-days", flush=True)
        for e, group in ev.items():
            for f in simulate_event(group, s):
                f["event"] = e
                out.append(f)
    F = pd.DataFrame(out)
    if F.empty:
        print("no fills -- check the API response format"); return
    F["day"] = pd.to_datetime(F.ts, unit="s", utc=True).dt.tz_convert("America/Chicago").dt.date.astype(str)
    F.to_csv(f"{RD}/results/kalshi_counterfactual_fills.csv", index=False)
    D = F.groupby("day").agg(contracts=("n", "sum"), pnl=("pnl", "sum")).reset_index()
    D.to_csv(f"{RD}/results/kalshi_counterfactual_daily.csv", index=False)
    for lab, (a, b) in WINDOWS.items():
        x = F[(F.day >= a) & (F.day <= b)]
        d = D[(D.day >= a) & (D.day <= b)]
        cpc = x.pnl.sum() / x.n.sum() * 100 if len(x) else float("nan")
        se = d.pnl.std() / max(d.contracts.mean(), 1) * 100 / max(len(d), 1) ** 0.5 if len(d) > 1 else float("nan")
        print(f"\n== {lab}: {x.event.nunique()} city-days, {int(x.n.sum()):,} contracts, P&L ${x.pnl.sum():,.2f}, "
              f"{cpc:+.2f}c/contract (~±{2 * se:.1f}c), losing days {(d.pnl < 0).sum()}/{len(d)}, "
              f"worst day ${d.pnl.min():,.2f}, best day ${d.pnl.max():,.2f}")
        print(x.groupby("series").agg(contracts=("n", "sum"), pnl=("pnl", "sum")).round(2).to_string())
    print("\nACTUAL bot, live window (kmm-reports Nov 29, CURRENT logic): 5,757 contracts, -1.04c/contract")


if __name__ == "__main__":
    main()
