"""Dec 16 probe: what Alpaca's intraday portfolio history returns for today (the dashboard's 1D chart).
Public log: times, value / current equity (ratio), and flags only -- no dollar amounts."""
import json, os, urllib.request, urllib.parse, datetime as dt
from zoneinfo import ZoneInfo
H = {"APCA-API-KEY-ID": os.environ["ALPACA_LIVE_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_LIVE_SECRET"]}
get = lambda p, **q: json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets" + p + "?" + urllib.parse.urlencode(q), headers=H), timeout=30).read())
eq = float(get("/v2/account")["equity"])
for label, q in (("dashboard query", dict(period="1W", timeframe="5Min", intraday_reporting="market_hours")),
                 ("1D extended", dict(period="1D", timeframe="5Min", intraday_reporting="extended_hours"))):
    h = get("/v2/account/portfolio/history", **q)
    print(f"::notice::{label}: keys {sorted(h.keys())}; base_value is a round number: {float(h.get('base_value') or 0) % 1 == 0}; "
          f"base_value / equity {float(h.get('base_value') or 0) / eq:.4f}")
    today = dt.datetime.now(ZoneInfo("America/New_York")).date()
    pts = [(dt.datetime.fromtimestamp(t, ZoneInfo("America/New_York")), e) for t, e in zip(h["timestamp"], h["equity"])]
    pts = [(t, e) for t, e in pts if t.date() == today]
    flat = [(t, e) for t, e in pts if e is not None and float(e) % 1 == 0]
    print(f"::notice::{label}: {len(pts)} points today; exact whole-dollar values: {len(flat)}; nulls: {sum(e is None for _, e in pts)}")
    jumps = [(pts[i][0], float(pts[i-1][1]) / eq, float(pts[i][1]) / eq) for i in range(1, len(pts))
             if pts[i][1] and pts[i-1][1] and abs(float(pts[i][1]) / float(pts[i-1][1]) - 1) > 0.02]
    for t, a, b in jumps:
        print(f"::notice::  JUMP at {t:%H:%M} ET: value/equity {a:.4f} -> {b:.4f}")
    for t, e in pts[:2] + pts[-2:]:
        print(f"::notice::  {t:%H:%M} ET  value/equity {('null' if e is None else format(float(e) / eq, '.4f'))}  whole-dollar {e is not None and float(e) % 1 == 0}")
