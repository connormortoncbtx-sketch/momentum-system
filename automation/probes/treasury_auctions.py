"""Treasury coupon auction dates 2017-2026 (Treasury Fiscal Data public API, auctions_query). Notes/bonds/TIPS/FRN
results post at 1:00 pm ET -- inside the condor window. Writes data/events/treasury_auctions.csv (public data)."""
import csv, json, os, urllib.request, urllib.parse
os.makedirs("data/events", exist_ok=True)
base = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
rows, page = [], 1
while True:
    q = {"filter": "auction_date:gte:2017-01-01,security_type:in:(Note,Bond,TIPS,FRN)",
         "fields": "auction_date,security_type,security_term,closing_time_comp", "page[size]": "1000", "page[number]": str(page)}
    js = json.loads(urllib.request.urlopen(base + "?" + urllib.parse.urlencode(q, safe=":,()"), timeout=60).read())
    data = js.get("data") or []
    rows += [dict(date=x["auction_date"], type=x["security_type"], term=x["security_term"], closing_time=x.get("closing_time_comp")) for x in data]
    if page >= int(js.get("meta", {}).get("total-pages", 1)):
        break
    page += 1
if not rows:
    raise SystemExit("no rows")
rows = sorted({(r["date"], r["type"], r["term"]): r for r in rows}.values(), key=lambda r: r["date"])
with open("data/events/treasury_auctions.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["date", "type", "term", "closing_time"]); w.writeheader(); w.writerows(rows)
print(f"::notice::treasury auctions: {len(rows)} ({rows[0]['date']} .. {rows[-1]['date']}); closing times {sorted({str(r['closing_time']) for r in rows})[:6]}")
