"""Deposit-adjusted daily returns of the live account (percentages only in the public log; dollars to the phone)."""
import json, os, urllib.request, urllib.parse
H = {"APCA-API-KEY-ID": os.environ["KL"], "APCA-API-SECRET-KEY": os.environ["SL"]}
B = "https://api.alpaca.markets"
get = lambda p, **q: json.loads(urllib.request.urlopen(urllib.request.Request(B + p + ("?" + urllib.parse.urlencode(q) if q else ""), headers=H), timeout=30).read())
h = get("/v2/account/portfolio/history", period="1M", timeframe="1D")
import datetime as dt
days = [dt.datetime.fromtimestamp(t, dt.timezone.utc).date().isoformat() for t in h["timestamp"]]
eq = h["equity"]
acts = get("/v2/account/activities", activity_types="CSD,CSW,JNLC", after=(dt.date.today() - dt.timedelta(days=20)).isoformat() + "T00:00:00Z")
flow = {}
for a in acts:
    d = (a.get("date") or a.get("transaction_time", "")[:10])
    flow[d] = flow.get(d, 0.0) + float(a.get("net_amount") or 0)
rows, lines = [], []
for i in range(1, len(days)):
    if not eq[i - 1] or not eq[i]:
        continue
    f = flow.get(days[i], 0.0)
    r = (eq[i] - eq[i - 1] - f) / eq[i - 1] if eq[i - 1] else 0
    rows.append((days[i], r)); lines.append(f"{days[i]}: equity ${eq[i]:,.2f}, deposits ${f:,.2f}, return {r * 100:+.2f}%")
base = eq[-1] or 1
print("::notice::series: " + " | ".join(f"{d} {(e or 0) / base:.3f}" for d, e in zip(days, eq)) + " || ts " + str(h["timestamp"][-3:]))
print("::notice::flow dates: " + ", ".join(f"{k} {'in' if v > 0 else 'out'}" for k, v in sorted(flow.items())) + " | activity date fields: " + str([(a.get('date'), a.get('transaction_time', '')[:19], a.get('activity_type')) for a in acts][:4]))
for d, r in rows[-6:]:
    print(f"::notice::{d}: deposit-adjusted return {r * 100:+.2f}%")
try:
    import sys; sys.path.insert(0, "."); from automation.notifier import notify_success
    notify_success("Account returns (deposit-adjusted)", "\n".join(lines[-6:]))
except Exception as e:
    print("notify failed", e)
