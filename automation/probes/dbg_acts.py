import os, re, json, urllib.request, urllib.parse
K, S = os.environ["ALPACA_LIVE_KEY"], os.environ["ALPACA_LIVE_SECRET"]
def api(path, **q):
    return json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets" + path + ("?" + urllib.parse.urlencode(q) if q else ""),
                      headers={"APCA-API-KEY-ID": K, "APCA-API-SECRET-KEY": S}), timeout=60).read())
for typ in ("OPCSH", "OPASN", "OPEXC", "OPEXP"):
    p = api(f"/v2/account/activities/{typ}", after="2026-11-25", page_size=5) or []
    print(f"::notice::{typ}: {len(p)} records; keys {sorted(p[0].keys()) if p else []}")
    for a in p[:3]:
        desc = re.sub(r"\*\s*\d+(\.\d+)?\s*$", "*<qty>", str(a.get("description", "")))
        print(f"::notice::  {typ} symbol {a.get('symbol')} date {a.get('date')} desc '{desc[:120]}'")
