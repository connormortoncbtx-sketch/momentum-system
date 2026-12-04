"""Fees charged in the live account since Nov 30, by day and description. Details to the phone; public log: counts only."""
import collections, json, os, sys, urllib.request, urllib.parse
sys.path.insert(0, ".")
from automation.notifier import notify_success
H = {"APCA-API-KEY-ID": os.environ["KL"], "APCA-API-SECRET-KEY": os.environ["SL"]}
get = lambda p, **q: json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets" + p + "?" + urllib.parse.urlencode(q), headers=H), timeout=30).read())
fees = get("/v2/account/activities/FEE", after="2026-11-29", page_size=100)
by = collections.defaultdict(float)
for f in fees:
    by[(str(f.get("date"))[:10], str(f.get("description", ""))[:40])] += float(f.get("net_amount") or 0)
fills = get("/v2/account/activities/FILL", after="2026-11-29", page_size=100)
legs = collections.Counter(str(f.get("transaction_time"))[:10] for f in fills if "XSP" in str(f.get("symbol")))
print(f"::notice::{len(fees)} fee records, {sum(legs.values())} XSP leg fills")
day = collections.defaultdict(float)
for (d, _), v in by.items():
    day[d] += v
msg = "\n".join(f"{d} {desc}: {v:.2f}" for (d, desc), v in sorted(by.items()))
msg += "\n\nper day: " + ", ".join(f"{d} {v:.2f} ({legs.get(d, 0)} XSP legs)" for d, v in sorted(day.items()))
msg += f"\nTOTAL {sum(day.values()):.2f} over {sum(legs.values())} XSP leg fills"
notify_success("Live account fees since Nov 30", msg)
