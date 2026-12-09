"""Treasury coupon auction dates 2017-2026 (TreasuryDirect public API). Notes/bonds/TIPS/FRNs results post at 1:00 pm
ET -- inside the condor window. Writes data/events/treasury_auctions.csv (public data)."""
import csv, json, os, urllib.request
os.makedirs("data/events", exist_ok=True)
rows, seen = [], set()
for t in ("Note", "Bond", "TIPS", "FRN"):
    url = f"https://www.treasurydirect.gov/TA_WS/securities/search?format=json&type={t}&dateFieldName=auctionDate&startDate=01/01/2017&endDate=12/31/2026"
    js = json.loads(urllib.request.urlopen(url, timeout=60).read())
    print(t, type(js).__name__, len(js), str(js[:1])[:200] if isinstance(js, list) else str(js)[:200])
    for x in js:
        d = str(x.get("auctionDate", ""))[:10]
        key = (d, x.get("securityTerm"), t)
        if d and key not in seen:
            seen.add(key); rows.append(dict(date=d, type=t, term=x.get("securityTerm"), closing_time=x.get("closingTimeCompetitive")))
if not rows:
    raise SystemExit("no rows")
rows.sort(key=lambda r: r["date"])
with open("data/events/treasury_auctions.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["date", "type", "term", "closing_time"]); w.writeheader(); w.writerows(rows)
print(f"::notice::treasury auctions: {len(rows)} ({rows[0]['date']} .. {rows[-1]['date']}); sample closing times {sorted({r['closing_time'] for r in rows})[:6]}")
