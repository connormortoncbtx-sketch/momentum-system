"""Dec 16 probe: P&L since the account opened, split stock side (Contract-10 + SGOV) vs XSP condor side.
Public log: percentages only. Dollar figures go to Connor's phone (ntfy)."""
import json, os, sys, urllib.request, urllib.parse
sys.path.insert(0, ".")
H = {"APCA-API-KEY-ID": os.environ["ALPACA_LIVE_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_LIVE_SECRET"]}
def get(p, **q):
    return json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets" + p + ("?" + urllib.parse.urlencode(q) if q else ""), headers=H), timeout=30).read())
def acts(t):
    out, tok = [], None
    for _ in range(50):
        page = get(f"/v2/account/activities/{t}", page_size=100, **({"page_token": tok} if tok else {}))
        out += page
        if len(page) < 100: break
        tok = page[-1]["id"]
    return out
fills = acts("FILL")
opt = lambda s: len(s) > 12 and s[:3] == "XSP"
cash = {"stock": 0.0, "SGOV": 0.0, "condor": 0.0}
for f in fills:
    v = float(f["price"]) * float(f["qty"]) * (100 if opt(f["symbol"]) else 1) * (1 if str(f["side"]).startswith("sell") else -1)
    cash["condor" if opt(f["symbol"]) else ("SGOV" if f["symbol"] == "SGOV" else "stock")] += v
for t in ("OPCSH", "OPEXP", "OPASN", "OPEXC"):
    for a in acts(t):
        cash["condor"] += float(a.get("net_amount") or 0)
fees = sum(float(a.get("net_amount") or 0) for a in acts("FEE"))
div = sum(float(a.get("net_amount") or 0) for t in ("DIV", "DIVCGL", "DIVCGS", "DIVNRA", "DIVROC") for a in acts(t))
mv = {"stock": 0.0, "SGOV": 0.0, "condor": 0.0}
for p in get("/v2/positions"):
    k = "condor" if opt(p["symbol"]) else ("SGOV" if p["symbol"] == "SGOV" else "stock")
    mv[k] += float(p["market_value"])
pnl = {k: cash[k] + mv[k] for k in cash}; pnl["SGOV"] += div
eq = float(get("/v2/account")["equity"])
lines = [f"{k}: P&L {pnl[k]:+.2f}" for k in ("stock", "SGOV", "condor")] + [f"fees {fees:+.2f}", f"condor after fees {pnl['condor'] + fees:+.2f}"]
for k in ("stock", "SGOV"):
    print(f"::notice::{k}: P&L = {pnl[k] / eq * 100:+.1f}% of current equity")
print(f"::notice::condor: P&L before fees = {pnl['condor'] / eq * 100:+.1f}% of current equity; fees = {fees / eq * 100:+.1f}%; after fees {(pnl['condor'] + fees) / eq * 100:+.1f}%")
print(f"::notice::(open condor legs included at the current mark)")
from automation.notifier import notify_success
notify_success("Book split since the start", "\n".join(lines))
