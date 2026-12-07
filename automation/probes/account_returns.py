"""Deposit-adjusted daily returns of the live account (percentages only in the public log; dollars to the phone).
Alpaca's daily portfolio history stamps each close at 00:00 ET of the NEXT calendar day, so each point is relabelled
to the previous trading day; today's return uses the live account equity."""
import datetime as dt, json, os, sys, urllib.request, urllib.parse
H = {"APCA-API-KEY-ID": os.environ["KL"], "APCA-API-SECRET-KEY": os.environ["SL"]}
B = "https://api.alpaca.markets"
get = lambda p, **q: json.loads(urllib.request.urlopen(urllib.request.Request(B + p + ("?" + urllib.parse.urlencode(q) if q else ""), headers=H), timeout=30).read())
sys.path.insert(0, ".")
from automation.fed_calendar import NYSE_HOLIDAYS
def prev_td(d):
    d -= dt.timedelta(days=1)
    while d.weekday() >= 5 or d in NYSE_HOLIDAYS:
        d -= dt.timedelta(days=1)
    return d
h = get("/v2/account/portfolio/history", period=os.environ.get("PERIOD", "1M"), timeframe="1D")
ser = {}
for t, e in zip(h["timestamp"], h["equity"]):
    if e:
        ser[prev_td(dt.datetime.fromtimestamp(t + 3600, dt.timezone.utc).date())] = float(e)   # close of that trading day
today = dt.date.today()
ser[today] = float(get("/v2/account")["equity"])
acts = get("/v2/account/activities", activity_types="CSD,CSW,JNLC", page_size=100)
flow = {}
for a in acts:
    d = dt.date.fromisoformat((a.get("date") or a.get("transaction_time", ""))[:10])
    flow[d] = flow.get(d, 0.0) + float(a.get("net_amount") or 0)
days = sorted(ser)
lines, cum = [], 1.0
for a, b in zip(days[:-1], days[1:]):
    f = sum(v for k, v in flow.items() if a < k <= b)
    r = (ser[b] - ser[a] - f) / ser[a]
    lines.append((b, r, ser[b], f))
for b, r, e, f in lines[-8:]:
    print(f"::notice::{b}: deposit-adjusted return {r * 100:+.2f}%")
cum, cum_c = 1.0, 1.0
for b, r, *_ in lines:
    cum *= 1 + r
    if b >= dt.date(2026, 11, 30):
        cum_c *= 1 + r
print(f"::notice::since {lines[0][0] if lines else '?'}: {(cum - 1) * 100:+.2f}% | since the condor started (Nov 30): {(cum_c - 1) * 100:+.2f}% (deposit-adjusted; today uses live equity)")
two = 1.0
for b, r, *_ in lines[-2:]:
    two *= 1 + r
print(f"::notice::last two trading days combined: {(two - 1) * 100:+.2f}%")
try:
    from automation.notifier import notify_success
    notify_success("Account returns (deposit-adjusted)", "\n".join(f"{b}: equity ${e:,.2f}, deposits ${f:,.2f}, return {r * 100:+.2f}%" for b, r, e, f in lines[-6:]))
except Exception as ex:
    print("notify failed", ex)
