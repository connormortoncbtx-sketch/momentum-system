"""Today's XSP orders in the live account. Public log: times, status, order class only; details to the phone."""
import datetime as dt, json, os, sys, urllib.request, urllib.parse
sys.path.insert(0, ".")
from automation.notifier import notify_success
H = {"APCA-API-KEY-ID": os.environ["KL"], "APCA-API-SECRET-KEY": os.environ["SL"]}
get = lambda p, **q: json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets" + p + "?" + urllib.parse.urlencode(q), headers=H), timeout=30).read())
o = get("/v2/orders", status="all", after="2026-12-03T13:00:00Z", limit=100, nested="true")
lines = []
for x in o:
    legs = x.get("legs") or []
    syms = [l.get("symbol") for l in legs] or [x.get("symbol")]
    if not any("XSP" in str(s) for s in syms):
        continue
    t = lambda k: str(x.get(k))[11:19]
    print(f"::notice::{x.get('order_class') or 'simple'} {x.get('type')} submitted {t('submitted_at')} filled {t('filled_at')} "
          f"status {x.get('status')} client {str(x.get('client_order_id'))[:12]}")
    lines.append(f"{t('submitted_at')}Z->{t('filled_at')}Z {x.get('status')} " + ", ".join(
        f"{l.get('side')} {l.get('symbol')[-9:]} {l.get('position_intent') or ''}" for l in legs) + f" lim {x.get('limit_price')} fill {x.get('filled_avg_price')}")
a = get("/v2/account/activities/FILL", date="2026-12-03")
for f in a:
    if "XSP" in str(f.get("symbol")):
        print(f"::notice::fill {str(f.get('transaction_time'))[11:19]} {f.get('side')} type {f.get('type')}")
        lines.append(f"fill {str(f.get('transaction_time'))[11:19]}Z {f.get('side')} {f.get('symbol')[-9:]} @ {f.get('price')}")
notify_success("XSP orders today", "\n".join(lines) or "none")
