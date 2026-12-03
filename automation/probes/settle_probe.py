"""How does Alpaca book an in-the-money XSP expiry? Lists the live account's non-fill activities Dec 2-4 (type, dates,
symbol, sign of the cash amount) -- NO amounts or quantities in the public log."""
import json, os, urllib.request, urllib.parse
H = {"APCA-API-KEY-ID": os.environ["KL"], "APCA-API-SECRET-KEY": os.environ["SL"]}
get = lambda p, **q: json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets" + p + "?" + urllib.parse.urlencode(q), headers=H), timeout=30).read())
acts = get("/v2/account/activities", after="2026-12-02T00:00:00Z", page_size=100,
          activity_types="OPEXP,OPASN,OPEXC,OPTRD,OPCSH,OPCA,CSD,CSW,MISC,JNLC,DIV,INT,REORG,SC,SSO,SSP,CIL,FEE,FILL".replace(",FEE", "").replace(",FILL", ""))
for a in acts:
    if a.get("activity_type") in ("FILL", "FEE"):
        continue
    na = float(a.get("net_amount") or 0)
    keys = sorted(k for k in a if k not in ("net_amount", "qty", "price", "per_share_amount", "cum_qty", "leaves_qty", "id", "order_id"))
    print(f"::notice::{a.get('activity_type')} date {a.get('date')} tt {str(a.get('transaction_time'))[:19]} sym {a.get('symbol')} "
          f"sign {'+' if na > 0 else '-' if na < 0 else '0'} desc {str(a.get('description'))[:60]} keys {keys}")
