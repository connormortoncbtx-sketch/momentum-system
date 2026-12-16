import json, os, urllib.request, urllib.parse
H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
def get(p, **q):
    try:
        r = urllib.request.urlopen(urllib.request.Request("https://data.alpaca.markets" + p + "?" + urllib.parse.urlencode(q), headers=H), timeout=30)
        return json.loads(r.read())
    except Exception as e:
        return {"ERROR": str(e)[:200], "body": getattr(e, "read", lambda: b"")().decode()[:300]}
syms = "XSP261216C00698000,XSP261216P00698000"
for q in (dict(symbols=syms, timeframe="1Min", start="2026-12-16T18:58:00Z", limit=20),
          dict(symbols=syms, timeframe="1Min", start="2026-12-16T18:58:00Z", end="2026-12-16T19:10:00Z"),
          dict(symbols=syms, timeframe="1Min", start="2026-12-16T18:00:00Z", end="2026-12-16T21:00:00Z", limit=1000)):
    js = get("/v1beta1/options/bars", **q)
    b = js.get("bars") if isinstance(js, dict) else None
    print(f"::notice::{ {k: v for k, v in q.items() if k != 'symbols'} } -> " + (json.dumps(js)[:300] if b is None else
          "; ".join(f"{s[-9:]}: {len(v)} bars, first {v[0]['t'][11:16] if v else '-'} c={v[0]['c'] if v else '-'}" for s, v in b.items()) + f"; next_page_token={js.get('next_page_token')}"))
js = get("/v1beta1/options/trades", symbols=syms, start="2026-12-16T18:58:00Z", end="2026-12-16T19:10:00Z", limit=50)
print("::notice::trades -> " + json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in (js.get("trades") or js).items()})[:300])
