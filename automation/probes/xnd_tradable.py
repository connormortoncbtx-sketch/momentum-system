"""Is XND (Nasdaq-100 micro index option) tradable in the live account? Public log: counts and flags only."""
import json, os, urllib.request, urllib.parse
H = {"APCA-API-KEY-ID": os.environ["KL"], "APCA-API-SECRET-KEY": os.environ["SL"]}
for und in ("XND", "NDX", "DJX", "XSP"):
    try:
        js = json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets/v2/options/contracts?" + urllib.parse.urlencode(
            dict(underlying_symbols=und, expiration_date="2026-12-07", limit=500)), headers=H), timeout=30).read())
        c = js.get("option_contracts") or []
        print(f"::notice::{und}: {len(c)} contracts Dec 7-8; tradable {sum(1 for x in c if x.get('tradable'))}; "
              f"style {sorted({x.get('style') for x in c})}; root {sorted({x.get('root_symbol') for x in c})[:3]}; exp {sorted({x.get('expiration_date') for x in c})}")
    except Exception as e:
        print(f"::notice::{und}: error {str(e)[:60]} {getattr(e, 'read', lambda: b'')().decode()[:160]}")
