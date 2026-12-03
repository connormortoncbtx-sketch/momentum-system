"""When/how was a symbol ordered today in each account? Public log: account, time, side, type, status only."""
import json, os, urllib.request, urllib.parse
SYM = os.environ.get("SYM", "SIGA")
for name, base, k, s in (("live", "https://api.alpaca.markets", "KL", "SL"), ("paper-pick10", "https://paper-api.alpaca.markets", "KP", "SP")):
    if not os.environ.get(k):
        continue
    H = {"APCA-API-KEY-ID": os.environ[k], "APCA-API-SECRET-KEY": os.environ[s]}
    try:
        o = json.loads(urllib.request.urlopen(urllib.request.Request(base + "/v2/orders?" + urllib.parse.urlencode(
            dict(status="all", after="2026-12-03T13:00:00Z", symbols=SYM, limit=50)), headers=H), timeout=30).read())
    except Exception as e:
        print(f"::notice::{name}: error {str(e)[:80]}"); continue
    if not o:
        print(f"::notice::{name}: no {SYM} orders today")
    for x in o:
        print(f"::notice::{name}: {x.get('side')} {x.get('type')} tif {x.get('time_in_force')} submitted {str(x.get('submitted_at'))[11:19]}Z "
              f"filled {str(x.get('filled_at'))[11:19]}Z status {x.get('status')} client {str(x.get('client_order_id'))[:20]}")
