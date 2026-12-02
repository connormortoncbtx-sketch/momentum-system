import json, os, urllib.request, urllib.parse
H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
def get(path, **q):
    return json.loads(urllib.request.urlopen(urllib.request.Request("https://data.alpaca.markets" + path + "?" + urllib.parse.urlencode(q), headers=H), timeout=30).read())
for feed in ("sip", "iex"):
    try:
        b = get("/v2/stocks/bars", symbols="SPY", timeframe="1Min", start="2026-12-02T20:45:00Z", end="2026-12-02T21:05:00Z", feed=feed, limit=100)["bars"].get("SPY", [])
        print(f"::notice::SPY 1-min ({feed}) " + " | ".join(f"{x['t'][11:16]} c {x['c']}" for x in b[-12:]))
        break
    except Exception as e:
        print("err", feed, str(e)[:100])
for feed in ("indicative",):
    try:
        s = get("/v1beta1/options/snapshots/XSP", feed=feed, expiration_date="2026-12-02", limit=1000)["snapshots"]
        pick = {k: v.get("latestQuote") for k, v in s.items() if any(t in k for t in ("P00741000", "P00739000", "C00743000", "C00744000", "P00740000"))}
        print("::notice::XSP legs: " + " | ".join(f"{k[-9:]} bid {q.get('bp')} ask {q.get('ap')} t {str(q.get('t'))[11:19]}" for k, q in sorted(pick.items()) if q))
    except Exception as e:
        print("err opt", str(e)[:120])
