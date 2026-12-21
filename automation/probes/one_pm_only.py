"""Probe (Dec 21): Connor's live XSP condor record if ONLY the 1pm-CT (14:00 ET) trade had run since the start.
Exact, from the live account: every filled multi-leg XSP order (legs, fill prices, quantities), classified by fill time;
settlement from Alpaca's own cash-settlement records ("assign ((strike)-(XSP price))") -- no settlement in a day's
records means every leg expired worthless. Fees $2.21 per condor per contract. Public log: ratios and % only; the
dollar summary goes to Connor's phone (ntfy)."""
import os, re, json, datetime as dt, urllib.request, urllib.parse
from zoneinfo import ZoneInfo
ET = ZoneInfo("America/New_York")
K, S = os.environ["ALPACA_LIVE_KEY"], os.environ["ALPACA_LIVE_SECRET"]
def api(path, **q):
    return json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets" + path + ("?" + urllib.parse.urlencode(q) if q else ""),
                      headers={"APCA-API-KEY-ID": K, "APCA-API-SECRET-KEY": S}), timeout=60).read())
orders = api("/v2/orders", status="closed", after="2026-11-25T00:00:00Z", limit=500, nested="true", direction="asc")
OSI = re.compile(r"XSP(\d{6})([CP])(\d{8})")
trades = []
for o in orders:
    if o.get("order_class") != "mleg" or not o.get("filled_at") or not float(o.get("filled_qty") or 0):
        continue
    t = dt.datetime.fromisoformat(o["filled_at"].replace("Z", "+00:00")).astimezone(ET)
    legs = []
    for l in o.get("legs") or []:
        m = OSI.match(l["symbol"]); legs.append((m.group(2), int(m.group(3)) / 1000, l["side"], float(l.get("filled_avg_price") or 0)))
    cr = sum(p if sd == "sell" else -p for _, _, sd, p in legs) or abs(float(o.get("filled_avg_price") or 0))
    trades.append(dict(day=t.date(), hour=t.hour, legs=legs, credit=cr, qty=float(o["filled_qty"])))
# settlement prices from cash-settlement activity descriptions
settle = {}
for typ in ("OPCSH", "OPASN", "OPEXC"):
    tok = None
    for _ in range(20):
        q = dict(after="2026-11-25", page_size=100, **({"page_token": tok} if tok else {}))
        page = api(f"/v2/account/activities/{typ}", **q) or []
        for a in page:
            m = re.search(r"XSP_px=([\d.]+)", str(a.get("description", "")))
            s_ = OSI.match(str(a.get("symbol", "")))
            if m and s_:
                d = dt.datetime.strptime(s_.group(1), "%y%m%d").date()
                settle[d] = float(m.group(1))
        if len(page) < 100:
            break
        tok = page[-1].get("id")
days = sorted({t["day"] for t in trades})
eq = api("/v2/account/portfolio/history", period="3M", timeframe="1D")
eqd = {dt.datetime.fromtimestamp(ts, ET).date(): v for ts, v in zip(eq.get("timestamp", []), eq.get("equity", [])) if v}
start_eq = next((eqd[d] for d in sorted(eqd) if d >= days[0]), None) if days else None
tot = {"1pm only": 0.0, "actual (both)": 0.0}; lines = []
for d in days:
    for slot_name, hours in (("1pm", (14,)), ("2pm", (15,))):
        for t in [x for x in trades if x["day"] == d and x["hour"] in hours]:
            s = settle.get(d)
            pay = 0.0 if s is None else sum((1 if sd == "sell" else -1) * (max(s - k, 0) if r == "C" else max(k - s, 0)) for r, k, sd, _ in t["legs"])
            width = max(abs(a[1] - b[1]) for a in t["legs"] for b in t["legs"] if a[0] == b[0] and a[2] != b[2])
            pnl = (t["credit"] - pay) * 100 * t["qty"] - 2.21 * t["qty"]
            tot["actual (both)"] += pnl
            if slot_name == "1pm":
                tot["1pm only"] += pnl
            lines.append((d, slot_name, t["credit"], pay, (t["credit"] - pay - 0.0221) / (width - t["credit"]), pnl, s))
for d, sl, cr, pay, ror, pnl, s in lines:
    print(f"::notice::{d} {sl}: credit {cr:.2f}, paid {pay:.2f} (settle {s if s else 'all expired worthless'}) -> {ror*100:+.0f}% of risk")
one = [x for x in lines if x[1] == "1pm"]
print(f"::notice::1pm trades {len(one)}: wins {sum(x[5] > 0 for x in one)}, avg {sum(x[4] for x in one)/max(len(one),1)*100:+.1f}% of risk per trade")
if start_eq:
    for k_, v in tot.items():
        print(f"::notice::{k_}: {v / start_eq * 100:+.1f}% of the starting account (condor P&L incl. fees, before the stock side)")
    msg = ("CORRECTED (ignore the earlier message): " + f"Condor since {days[0]}: 1pm-only would be {tot['1pm only']:+.2f} USD ({tot['1pm only']/start_eq*100:+.1f}%), "
           f"actual both slots {tot['actual (both)']:+.2f} USD ({tot['actual (both)']/start_eq*100:+.1f}%) -- incl. fees, condor only")
    ch = os.environ.get("NTFY_CHANNEL")
    print(f"::notice::settlement prices found for {len(settle)} days: " + ", ".join(f"{d}: {v}" for d, v in sorted(settle.items())))
    if ch and len(settle) >= 3:
        urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{ch}", data=msg.encode(), method="POST"), timeout=30)
        print("::notice::dollar summary sent to your phone")
