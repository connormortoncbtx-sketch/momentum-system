"""Why was options buying power short? Account cash fields to the phone; public log shows only shares of equity."""
import json, os, sys, urllib.request, urllib.parse
sys.path.insert(0, ".")
from automation.notifier import notify_success
H = {"APCA-API-KEY-ID": os.environ["KL"], "APCA-API-SECRET-KEY": os.environ["SL"]}
get = lambda p, **q: json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets" + p + ("?" + urllib.parse.urlencode(q) if q else ""), headers=H), timeout=30).read())
a = get("/v2/account")
eq = float(a["equity"])
keys = ["cash", "cash_withdrawable", "options_buying_power", "buying_power", "non_marginable_buying_power", "regt_buying_power",
        "settled_cash", "unsettled_cash", "pending_transfer_in", "long_market_value"]
for k in keys:
    if a.get(k) is not None:
        print(f"::notice::{k}: {float(a[k]) / eq * 100:.1f}% of equity")
pos = get("/v2/positions")
om = sum(float(p["market_value"]) for p in pos if p.get("asset_class") == "us_option")
print(f"::notice::options mark: {om / eq * 100:.2f}% of equity")
notify_success("Account cash fields", "\n".join(f"{k}: {a.get(k)}" for k in keys + ["equity"] if a.get(k) is not None)
               + "\n" + "\n".join(f"{p['symbol']}: {p['market_value']}" for p in get("/v2/positions")))
