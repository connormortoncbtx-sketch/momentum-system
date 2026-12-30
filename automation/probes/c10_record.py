"""automation/probes/c10_record.py -- live Contract-10 record (Dec 29, 2026; Connor: "categorical failure?").
Every stock round trip in the live account since Dec 1 from Alpaca fills (FIFO), plus open positions; % only in the
public log (no dollars). Excludes options, SGOV and the core ETFs. Compares each holding with SPY and IWM over the same days."""
import os, json, urllib.request, urllib.parse, collections
K, S = os.environ["ALPACA_LIVE_KEY"], os.environ["ALPACA_LIVE_SECRET"]
def get(url):
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"APCA-API-KEY-ID": K, "APCA-API-SECRET-KEY": S}), timeout=60).read())
acts, tok = [], None
while True:
    q = dict(activity_types="FILL", after="2026-11-30T00:00:00Z", direction="asc", page_size=100)
    if tok:
        q["page_token"] = tok
    a = get("https://api.alpaca.markets/v2/account/activities?" + urllib.parse.urlencode(q))
    if not a:
        break
    acts += a; tok = a[-1]["id"]
    if len(a) < 100:
        break
SKIP = {"SGOV", "VOO", "GLDM", "SPY", "GLD"}
fills = [x for x in acts if len(x["symbol"]) <= 5 and x["symbol"] not in SKIP]
lots = collections.defaultdict(list); trips = []
for x in fills:
    sym, qty, px, d = x["symbol"], float(x["qty"]), float(x["price"]), x["transaction_time"][:10]
    if x["side"] == "buy":
        lots[sym].append([qty, px, d])
    else:
        while qty > 1e-9 and lots[sym]:
            l = lots[sym][0]; m = min(qty, l[0])
            trips.append(dict(sym=sym, d0=l[2], d1=d, ret=px / l[1] - 1, w=m * l[1]))
            l[0] -= m; qty -= m
            if l[0] <= 1e-9:
                lots[sym].pop(0)
def bench(sym, d0, d1):
    try:
        b = get(f"https://data.alpaca.markets/v2/stocks/{sym}/bars?" + urllib.parse.urlencode(dict(timeframe="1Day", start=d0, end=d1, feed="sip", adjustment="all")))["bars"]
        return b[-1]["c"] / b[0]["o"] - 1 if len(b) >= 1 else None
    except Exception:
        return None
agg = collections.defaultdict(lambda: dict(w=0, wr=0, d0=None, d1=None))
for t in trips:
    a = agg[(t["sym"], t["d0"])]; a["w"] += t["w"]; a["wr"] += t["w"] * t["ret"]; a["d0"] = t["d0"]; a["d1"] = t["d1"]
rows = []
for (sym, d0), a in agg.items():
    r = a["wr"] / a["w"]; spy, iwm = bench("SPY", d0, a["d1"]), bench("IWM", d0, a["d1"])
    rows.append((d0, sym, a["d1"], r, spy, iwm))
for d0, sym, d1, r, spy, iwm in sorted(rows):
    print(f"::notice::closed {sym:6} {d0}..{d1}: {r*100:+.1f}%  (SPY {spy*100:+.1f}%, IWM {iwm*100:+.1f}%)" if spy is not None else f"::notice::closed {sym} {d0}..{d1}: {r*100:+.1f}%")
pos = [p for p in get("https://api.alpaca.markets/v2/positions") if p.get("asset_class") == "us_equity" and p["symbol"] not in SKIP]
for p in pos:
    print(f"::notice::open   {p['symbol']:6} unrealised {float(p['unrealized_plpc'])*100:+.1f}%")
if rows:
    rs = [r for _, _, _, r, _, _ in rows]; sp = [s for *_, s, _ in rows if s is not None]; iw = [i for *_, i in rows if i is not None]
    print(f"::notice::SUMMARY {len(rows)} closed holdings: {sum(r > 0 for r in rs)} profitable, average {sum(rs)/len(rs)*100:+.2f}% "
          f"(SPY over the same windows {sum(sp)/max(len(sp),1)*100:+.2f}%, IWM {sum(iw)/max(len(iw),1)*100:+.2f}%); {len(pos)} open")
