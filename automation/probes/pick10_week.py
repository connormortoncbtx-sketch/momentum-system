"""Paper pick-10 account, this week: each position's return vs entry, its stop/trail, phase-2 partial sells (paper)."""
import json, os, urllib.request, urllib.parse, datetime as dt
H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
B = "https://paper-api.alpaca.markets"
get = lambda p, **q: json.loads(urllib.request.urlopen(urllib.request.Request(B + p + ("?" + urllib.parse.urlencode(q) if q else ""), headers=H), timeout=30).read())
acct = get("/v2/account")
pos = get("/v2/positions")
orders = get("/v2/orders", status="open", limit=200)
st = json.load(open("data/alpaca_state.json")) if os.path.exists("data/alpaca_state.json") else {}
wk0 = st.get("week_open_value")
eq = float(acct["equity"])
print(f"::notice::equity {eq:,.0f}; week open {wk0}; week change {((eq / float(wk0) - 1) * 100) if wk0 else float('nan'):+.2f}%")
mon = (dt.date.today() - dt.timedelta(days=dt.date.today().weekday())).isoformat()
fills = get("/v2/account/activities", activity_types="FILL", after=mon + "T00:00:00Z")
sold = {}
for f in fills:
    if f.get("side", "").startswith("sell"):
        s = sold.setdefault(f["symbol"], [0, 0.0]); s[0] += float(f["qty"]); s[1] += float(f["qty"]) * float(f["price"])
tot_pl = 0.0
lines = []
for p in sorted(pos, key=lambda x: float(x["unrealized_plpc"])):
    sym = p["symbol"]; e = float(p["avg_entry_price"]); c = float(p["current_price"]); mv = float(p["market_value"])
    od = [o for o in orders if o["symbol"] == sym]
    stop = next((o for o in od if o["type"] in ("stop", "stop_limit")), None)
    trail = next((o for o in od if o["type"] == "trailing_stop"), None)
    ph = "PHASE 2 (trail %s%%, hwm %s)" % (trail.get("trail_percent"), trail.get("hwm")) if trail else ("phase 1 stop %.1f%% below entry" % ((1 - float(stop["stop_price"]) / e) * 100) if stop else "no stop order")
    s = sold.get(sym)
    ps = f"; sold {s[0]:g} sh this week @ avg {s[1] / s[0]:.2f} ({(s[1] / s[0] / e - 1) * 100:+.1f}% vs entry)" if s else ""
    tot_pl += float(p["unrealized_pl"])
    lines.append(f"{sym}: {float(p['unrealized_plpc']) * 100:+.1f}% vs entry, weight {mv / eq * 100:.1f}%, {ph}{ps}")
for l in lines:
    print("::notice::" + l)
gone = [k for k in sold if k not in {p["symbol"] for p in pos}]
if gone:
    print("::notice::fully sold this week: " + ", ".join(f"{k} ({sold[k][0]:g} sh @ {sold[k][1] / sold[k][0]:.2f})" for k in gone))
print(f"::notice::cash {float(acct['cash']):,.0f}; unrealized P&L on open positions {tot_pl:,.0f}")
