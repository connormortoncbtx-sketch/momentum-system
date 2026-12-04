"""Dec 2 last 15 minutes: % move of SPY vs sector ETFs and megacaps (1-minute bars)."""
import json, os, urllib.request, urllib.parse
H = {"APCA-API-KEY-ID": os.environ["K"], "APCA-API-SECRET-KEY": os.environ["S"]}
syms = "SPY,QQQ,RSP,SMH,XLK,XLV,XLF,XLE,XLY,IWM,NVDA,MSFT,AAPL,AMZN,GOOGL,META,AVGO,TSLA"
js = json.loads(urllib.request.urlopen(urllib.request.Request("https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(dict(
    symbols=syms, timeframe="1Min", start="2026-12-02T20:44:00Z", end="2026-12-02T21:01:00Z", feed="sip", limit=10000)), headers=H), timeout=30).read())
for s, b in js["bars"].items():
    b = sorted(b, key=lambda x: x["t"])
    p = {x["t"][11:16]: x["c"] for x in b}
    a = p.get("20:50") or b[0]["c"]
    path = " ".join(f"{t[3:]}:{(c / a - 1) * 100:+.2f}" for t, c in p.items() if t >= "20:50")
    vol = sum(x["v"] for x in b if x["t"][11:16] >= "20:55") / max(1, sum(x["v"] for x in b if "20:44" <= x["t"][11:16] < "20:50"))
    print(f"::notice::{s:5s} 20:50->close {(b[-1]['c'] / a - 1) * 100:+.2f}% | last-5-min vol vs 20:44-49 {vol:.1f}x | {path}")
