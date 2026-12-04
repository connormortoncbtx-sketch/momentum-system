"""One-off: headlines in a window (default Dec 2, 15:30-16:10 ET). Printed to the run log, which is deleted after reading."""
import json, os, urllib.request, urllib.parse
H = {"APCA-API-KEY-ID": os.environ["K"], "APCA-API-SECRET-KEY": os.environ["S"]}
q = dict(start=os.environ.get("T0", "2026-12-02T20:30:00Z"), end=os.environ.get("T1", "2026-12-02T21:10:00Z"),
         limit=50, include_content="false", sort="asc")
tok, n = None, 0
while True:
    if tok: q["page_token"] = tok
    js = json.loads(urllib.request.urlopen(urllib.request.Request("https://data.alpaca.markets/v1beta1/news?" + urllib.parse.urlencode(q), headers=H), timeout=30).read())
    for x in js.get("news") or []:
        n += 1
        print(f"{x.get('created_at','')[11:19]}Z upd {x.get('updated_at','')[11:19]} [{','.join((x.get('symbols') or [])[:6])}] {x.get('headline','')[:150]}")
    tok = js.get("next_page_token")
    if not tok: break
print("total", n)
