"""One-off (Dec 4, Connor): cancel the pick-10 PAPER account's queued pre-open sell orders so the normal Friday
2:45pm CT exit closes the week. Paper account only."""
import json, os, urllib.request
base = "https://paper-api.alpaca.markets"
H = {"APCA-API-KEY-ID": os.environ["KP"], "APCA-API-SECRET-KEY": os.environ["SP"]}
req = lambda m, p: urllib.request.urlopen(urllib.request.Request(base + p, headers=H, method=m), timeout=30)
o = json.loads(req("GET", "/v2/orders?status=open&limit=100").read())
n = 0
for x in o:
    if x.get("side") == "sell" and x.get("type") == "market":
        req("DELETE", f"/v2/orders/{x['id']}"); n += 1
        print(f"::notice::cancelled sell {x.get('symbol')} submitted {str(x.get('submitted_at'))[11:19]}Z")
print(f"::notice::cancelled {n} queued market sells; {len(o) - n} other open orders left")
