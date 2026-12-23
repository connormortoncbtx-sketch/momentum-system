"""research/tradier_oi_probe.py -- can we get same-day SPXW open interest live, for the pin/gamma skip? (Dec 22)
Tradier sandbox market data (OI is a once-a-day number, so the sandbox's 15-min delay doesn't matter). Read-only."""
import os, json, urllib.request, urllib.parse
tok = os.environ.get("TRADIER_SANDBOX_TOKEN")
def get(path, **q):
    r = urllib.request.Request("https://sandbox.tradier.com/v1" + path + "?" + urllib.parse.urlencode(q), headers={"Authorization": f"Bearer {tok}", "Accept": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=30))
if not tok:
    print("::notice::TRADIER_SANDBOX_TOKEN not available to this workflow"); raise SystemExit
ex = get("/markets/options/expirations", symbol="SPX", includeAllRoots="true").get("expirations", {}).get("date", [])
print(f"::notice::SPX expirations listed: {len(ex)}; next: {ex[:3]}")
for e in ex[:2]:
    o = (get("/markets/options/chains", symbol="SPX", expiration=e, greeks="true").get("options") or {}).get("option") or []
    roots = {x.get("root_symbol") for x in o}; oi = [x for x in o if (x.get("open_interest") or 0) > 0]
    tot = sum(x.get("open_interest") or 0 for x in o)
    g = sum(1 for x in o if (x.get("greeks") or {}).get("gamma") is not None)
    print(f"::notice::{e}: {len(o)} contracts, roots {sorted(r for r in roots if r)}, {len(oi)} with OI > 0, total OI {tot:,}, greeks on {g}")
    if o:
        x = max(o, key=lambda z: z.get("open_interest") or 0)
        print(f"::notice::  largest OI: {x.get('symbol')} {x.get('open_interest'):,}; fields: {sorted(x.keys())[:30]}")
