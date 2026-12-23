"""Probe (Dec 18): how each live account's XSP condors did today. Reads today's filled multi-leg orders (main, friend 1,
friend 2), the official S&P 500 close if FRED has it, else an estimate (SPY close x XSP/SPY ratio at XSP_REF_TIME).
Public log: strikes, credits per contract, result as % of the wing and of risk -- no contract counts, no dollars."""
import os, re, json, io, datetime as dt, urllib.request, urllib.parse
DATA = "https://data.alpaca.markets"
FEED = "sip"


def get(url, k, s):
    try:
        return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s}), timeout=60).read())
    except urllib.error.HTTPError as e:      # Dec 23: SIP bars from the last 15 minutes are refused on the free plan -> IEX
        if e.code == 403 and "feed=sip" in url:
            return get(url.replace("feed=sip", "feed=iex"), k, s)
        raise
day = os.environ.get("DAY") or dt.date.today().isoformat()
mk, ms = os.environ["MAIN_K"], os.environ["MAIN_S"]
# settlement
settle, src = None, ""
try:
    raw = urllib.request.urlopen("https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500", timeout=60).read().decode()
    for line in raw.splitlines()[1:]:
        d, v = line.split(",")
        if d == day and v not in (".", ""):
            settle, src = float(v) / 10, "official S&P close (FRED)"
except Exception:
    pass
if settle is None:
    b = get(f"{DATA}/v2/stocks/SPY/bars?" + urllib.parse.urlencode(dict(timeframe="1Min", start=f"{day}T13:30:00Z", end=f"{day}T21:00:00Z", limit=10000, feed=FEED)), mk, ms)["bars"]
    spy_close = [x["c"] for x in b if x["t"][11:16] <= "20:59"][-1]
    if os.environ.get("XSP_REF"):
        ref_t = os.environ.get("XSP_REF_TIME", "19:00"); ref_x = float(os.environ["XSP_REF"])
        spy_ref = next(x["c"] for x in b if x["t"][11:16] == ref_t)
        settle, src = spy_close * ref_x / spy_ref, f"estimate: SPY close {spy_close:.2f} x XSP/SPY at {ref_t} UTC"
    else:   # Dec 22: no reference given -> use the previous day's official settlement / SPY close ratio
        pd_, px = os.environ["PREV_DAY"], float(os.environ["PREV_SETTLE"])
        bp = get(f"{DATA}/v2/stocks/SPY/bars?" + urllib.parse.urlencode(dict(timeframe="1Min", start=f"{pd_}T13:30:00Z", end=f"{pd_}T21:00:00Z", limit=10000, feed=FEED)), mk, ms)["bars"]
        spy_prev = [x["c"] for x in bp if x["t"][11:16] <= "20:59"][-1]
        settle, src = spy_close * px / spy_prev, f"estimate: SPY close {spy_close:.2f} x ({pd_} XSP settle / SPY close)"
print(f"::notice::{day} XSP settlement {settle:.2f} ({src})")
accts = [("you", mk, ms), ("friend 1", os.environ.get("F1_K"), os.environ.get("F1_S")), ("friend 2", os.environ.get("F2_K"), os.environ.get("F2_S"))]
for who, k, s in accts:
    if not k:
        continue
    orders = get("https://api.alpaca.markets/v2/orders?" + urllib.parse.urlencode(dict(status="closed", after=f"{day}T00:00:00Z", nested="true", limit=100)), k, s)
    tot_w = tot_r = 0.0; n = 0
    for o in orders:
        legs = o.get("legs") or []
        if o.get("order_class") != "mleg" or not o.get("filled_at") or not float(o.get("filled_qty") or 0):
            continue
        L = []
        for l in legs:
            m = re.match(r"XSP(\d{6})([CP])(\d{8})", l["symbol"]); L.append((m.group(2), int(m.group(3)) / 1000, l["side"], float(l.get("filled_avg_price") or 0)))
        cr = sum(p if sd == "sell" else -p for _, _, sd, p in L) or abs(float(o.get("filled_avg_price") or 0))
        pay = sum((1 if sd == "sell" else -1) * (max(settle - K, 0) if r == "C" else max(K - settle, 0)) for r, K, sd, _ in L)
        width = max(abs(a[1] - b[1]) for a in L for b in L if a[0] == b[0] and a[2] != b[2]) if L else 1
        t = o["filled_at"][11:16]
        shorts = sorted(K for r, K, sd, _ in L if sd == "sell"); longs = sorted(K for r, K, sd, _ in L if sd == "buy")
        res = cr - pay; rr = res / (width - cr) if width > cr else float("nan")
        print(f"::notice::{who}: filled {t} UTC, sell {shorts} buy {longs}, credit {cr:.2f}/contract, paid at settlement {pay:.2f} -> "
              f"{'+' if res >= 0 else ''}{res:.2f} per $1 of wing ({rr*100:+.0f}% of risk, before fees)")
        n += 1
    if not n:
        print(f"::notice::{who}: no filled condor today")

# Dec 22: account snapshot -- percentages in the public log, dollars to Connor's phone only
snap = []
for who, k, s_ in accts:
    if not k:
        continue
    a = get("https://api.alpaca.markets/v2/account", k, s_); pos = get("https://api.alpaca.markets/v2/positions", k, s_)
    eq, le = float(a["equity"]), float(a["last_equity"])
    print(f"::notice::{who}: equity {(eq / le - 1) * 100:+.2f}% vs yesterday's close; {len(pos)} open positions")
    snap.append(f"{who}: ${eq:,.2f} (today {eq - le:+,.2f}, {(eq / le - 1) * 100:+.2f}%), cash ${float(a['cash']):,.2f}; "
                + (", ".join(f"{p['symbol']} {p['qty']} ${float(p['market_value']):,.2f}" for p in pos) or "no positions"))
ch = os.environ.get("NTFY")
if ch and snap:
    urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{ch}", data=("Account snapshot " + day + "\n" + "\n".join(snap)).encode(),
                                                  headers={"Title": "Snapshot: all 3 accounts"}, method="POST"), timeout=30)
    print("::notice::dollar snapshot sent to Connor's phone (ntfy)")
