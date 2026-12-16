"""Market snapshot on demand (Dec 16): SPY day stats vs normal, XSP 0DTE chain (implied move, IV, Greeks, skew),
VIX family (Cboe delayed). Market data only -- no account data."""
import json, os, sys, math, statistics, datetime as dt, urllib.request, urllib.parse
from zoneinfo import ZoneInfo
ET = ZoneInfo("America/New_York"); now = dt.datetime.now(ET)
H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
def get(url, **q):
    return json.loads(urllib.request.urlopen(urllib.request.Request(url + ("?" + urllib.parse.urlencode(q) if q else ""), headers=H), timeout=30).read())
D = "https://data.alpaca.markets"
out = [f"as of {now:%H:%M} ET"]
# SPY: today's bars + 20-day normal range
bars = get(f"{D}/v2/stocks/SPY/bars", timeframe="1Day", start=(now - dt.timedelta(days=45)).date().isoformat(), limit=60, feed="iex", adjustment="raw")["bars"]
rng = [(b["h"] - b["l"]) / b["o"] for b in bars[:-1]][-20:]
t = bars[-1]; prev = bars[-2]["c"]
snap = get(f"{D}/v2/stocks/SPY/snapshot", feed="iex"); last = snap["latestTrade"]["p"]
day_rng = (t["h"] - t["l"]) / t["o"]
out.append(f"SPY {last:.2f} ({(last/prev-1)*100:+.2f}% vs yesterday {prev:.2f}); open {t['o']:.2f} high {t['h']:.2f} low {t['l']:.2f}; "
           f"range so far {day_rng*100:.2f}% = {day_rng/statistics.mean(rng):.2f}x its 20-day mean ({statistics.mean(rng)*100:.2f}%)")
closes = [b["c"] for b in bars]; ma20 = statistics.mean(closes[-21:-1])
r = [math.log(b/a) for a, b in zip(closes[-21:-1], closes[-20:])]
out.append(f"20-day avg {ma20:.2f} (SPY {(last/ma20-1)*100:+.1f}% vs it); 20-day realised vol {statistics.pstdev(r)*math.sqrt(252)*100:.1f}%")
# XSP 0DTE chain
exp = now.date().isoformat(); snaps = {}; tok = None
while True:
    q = dict(feed="indicative", limit=1000, expiration_date=exp); q.update({"page_token": tok} if tok else {})
    js = get(f"{D}/v1beta1/options/snapshots/XSP", **q); snaps.update(js.get("snapshots") or {}); tok = js.get("next_page_token")
    if not tok: break
ch = {}
for sym, s in snaps.items():
    typ = sym[-9]; k = int(sym[-8:]) / 1000; lq = s.get("latestQuote") or {}
    if lq.get("ap"): ch[(typ, k)] = dict(b=lq.get("bp") or 0, a=lq["ap"], iv=s.get("impliedVolatility"), g=s.get("greeks") or {})
ks = sorted({k for (ty, k) in ch if ("C", k) in ch and ("P", k) in ch})
mid = lambda ty, k: (ch[(ty, k)]["b"] + ch[(ty, k)]["a"]) / 2
k0 = min(ks, key=lambda k: abs(mid("C", k) - mid("P", k)))
spot = statistics.median(k + mid("C", k) - mid("P", k) for k in sorted(ks, key=lambda k: abs(k - k0))[:4])
atm = min(ks, key=lambda k: abs(k - spot)); strad = mid("C", atm) + mid("P", atm)
mins_left = max(1, (dt.datetime.combine(now.date(), dt.time(16, 0), ET) - now).total_seconds() / 60)
out.append(f"XSP {spot:.2f} (parity); 0DTE ATM {atm:g} straddle {strad:.2f} = expected move to the close +/-{strad:.2f} "
           f"({strad/spot*100:.2f}%), {mins_left:.0f} min left")
c, p = ch[("C", atm)], ch[("P", atm)]
fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
out.append(f"ATM greeks (call / put): IV {fmt(c['iv'])} / {fmt(p['iv'])}; delta {fmt(c['g'].get('delta'))} / {fmt(p['g'].get('delta'))}; "
           f"gamma {fmt(c['g'].get('gamma'))}; theta {fmt(c['g'].get('theta'))} / {fmt(p['g'].get('theta'))} per day; vega {fmt(c['g'].get('vega'))}")
def by_delta(ty, target):
    cands = [(k, v) for (t2, k), v in ch.items() if t2 == ty and v["g"].get("delta") is not None]
    if not cands: return None
    k, v = min(cands, key=lambda kv: abs(abs(kv[1]["g"]["delta"]) - target)); return k, v["iv"]
p25, c25 = by_delta("P", 0.25), by_delta("C", 0.25)
if p25 and c25 and p25[1] and c25[1]:
    out.append(f"skew: 25-delta put {p25[0]:g} IV {p25[1]:.3f} vs 25-delta call {c25[0]:g} IV {c25[1]:.3f} -> put premium {(p25[1]-c25[1])*100:+.1f} vol pts")
# condor preview with live rules (k=1 / $1 wings) at current prices
ps = min((k for k in ks if k < spot), key=lambda k: abs(k - (spot - strad))); cs = min((k for k in ks if k > spot), key=lambda k: abs(k - (spot + strad)))
if ("P", ps - 1) in ch and ("C", cs + 1) in ch:
    m = mid("P", ps) + mid("C", cs) - mid("P", ps - 1) - mid("C", cs + 1)
    out.append(f"if the 1pm-CT condor were placed now: sell {ps:g}/{cs:g}, buy {ps-1:g}/{cs+1:g}, mid credit {m:.2f}")
# VIX family (Cboe delayed ~15 min)
vix = []
for s in ("_VIX1D", "_VIX9D", "_VIX", "_VIX3M"):
    try:
        d = json.loads(urllib.request.urlopen(f"https://cdn.cboe.com/api/global/delayed_quotes/quotes/{s}.json", timeout=20).read())["data"]
        vix.append(f"{s[1:]} {d['current_price']:.2f} ({d.get('price_change_percent', 0):+.1f}%)")
    except Exception as e:
        vix.append(f"{s[1:]} n/a")
out.append("vol indexes (15-min delayed): " + ", ".join(vix))
for line in out:
    print(f"::notice::{line}")
