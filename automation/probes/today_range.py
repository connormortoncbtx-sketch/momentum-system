"""Today's XSP condor legs and credit -- printed to the run log, which is deleted right after reading."""
import datetime as dt, json, os, urllib.request, urllib.parse
H = {"APCA-API-KEY-ID": os.environ["KL"], "APCA-API-SECRET-KEY": os.environ["SL"]}
get = lambda p, **q: json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets" + p + ("?" + urllib.parse.urlencode(q) if q else ""), headers=H), timeout=30).read())
d = dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date()
tag = "XSP" + d.strftime("%y%m%d")
pos = [(p["symbol"][len(tag)], float(p["symbol"][-8:]) / 1000, float(p["qty"])) for p in get("/v2/positions") if p["symbol"].startswith(tag)]
fills = [f for f in get("/v2/account/activities/FILL", date=d.isoformat()) if str(f.get("symbol", "")).startswith(tag)]
credit = sum((1 if f["side"].startswith("sell") else -1) * float(f["price"]) * float(f["qty"]) * 100 for f in fills)
print("LEGS", sorted(pos, key=lambda x: x[1]), "CREDIT", round(credit, 2))
