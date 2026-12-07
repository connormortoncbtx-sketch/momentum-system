"""XSP at the close (put-call parity on today's 0DTE chain) and today's credit -- log deleted after reading."""
import datetime as dt, json, os, statistics, urllib.request, urllib.parse
H = {"APCA-API-KEY-ID": os.environ["KL"], "APCA-API-SECRET-KEY": os.environ["SL"]}
g = lambda base, p, **q: json.loads(urllib.request.urlopen(urllib.request.Request(base + p + "?" + urllib.parse.urlencode(q), headers=H), timeout=30).read())
d = dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date(); tag = "XSP" + d.strftime("%y%m%d")
s = g("https://data.alpaca.markets", "/v1beta1/options/snapshots/XSP", feed="indicative", expiration_date=d.isoformat(), limit=1000)["snapshots"]
q = {}
for k, v in s.items():
    lq = v.get("latestQuote") or {}; q[(k[-9], int(k[-8:]) / 1000)] = ((lq.get("bp") or 0) + (lq.get("ap") or 0)) / 2
ks = sorted({k for (t, k) in q if ("C", k) in q and ("P", k) in q}, key=lambda k: abs(q[("C", k)] - q[("P", k)]))[:4]
print("XSP_PARITY", round(statistics.median(k + q[("C", k)] - q[("P", k)] for k in ks), 2))
f = [x for x in g("https://api.alpaca.markets", "/v2/account/activities/FILL", date=d.isoformat()) if str(x.get("symbol", "")).startswith(tag)]
print("CREDIT", round(sum((1 if x["side"].startswith("sell") else -1) * float(x["price"]) * float(x["qty"]) * 100 for x in f), 2))
