"""research/fill_check.py -- a live fill vs the REAL market (Databento OPRA cbbo-1m) at the minutes the order was working
(Dec 21, 2026; Connor: "So was it a good fill" -> "Sure"). Reads the main account's filled XSP multi-leg orders for
DAY (default today), pulls the 4 legs' best bid/offer per minute from submit to fill (+2 min), and prints the real
condor mid / natural each minute next to the fill. Ratios only (credit per $1); cost a few cents."""
import os, re, json, datetime as dt, urllib.request, urllib.parse
import pandas as pd
import databento as db
from zoneinfo import ZoneInfo
ET = ZoneInfo("America/New_York")
DAY = os.environ.get("LIMIT") or dt.date.today().isoformat()
K, S = os.environ["ALPACA_LIVE_KEY"], os.environ["ALPACA_LIVE_SECRET"]
def api(path, **q):
    return json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets" + path + "?" + urllib.parse.urlencode(q),
                      headers={"APCA-API-KEY-ID": K, "APCA-API-SECRET-KEY": S}), timeout=60).read())
C = db.Historical(os.environ["DATABENTO_API_KEY"])
orders = api("/v2/orders", status="closed", after=f"{DAY}T00:00:00Z", until=f"{DAY}T23:59:59Z", nested="true", limit=100)
for o in orders:
    if o.get("order_class") != "mleg" or not o.get("filled_at"):
        continue
    legs = [(l["symbol"], l["side"], float(l.get("filled_avg_price") or 0)) for l in o.get("legs") or []]
    fill = sum(p if sd == "sell" else -p for _, sd, p in legs) or abs(float(o.get("filled_avg_price") or 0))
    sub = pd.Timestamp(o["submitted_at"]).floor("min"); fil = pd.Timestamp(o["filled_at"]).ceil("min")
    syms = [re.sub(r"^XSP", "XSP   ", s) for s, _, _ in legs]                 # OCC raw symbol (root padded to 6)
    kw = dict(dataset="OPRA.PILLAR", schema="cbbo-1m", symbols=syms, stype_in="raw_symbol",
              start=(sub - pd.Timedelta(minutes=1)).isoformat(), end=(fil + pd.Timedelta(minutes=2)).isoformat())
    cost = C.metadata.get_cost(**kw)
    df = C.timeseries.get_range(**kw).to_df().reset_index()
    df["t"] = pd.to_datetime(df.ts_recv, utc=True).dt.tz_convert(ET).dt.strftime("%H:%M")
    side = {re.sub(r"^XSP", "XSP   ", s): sd for s, sd, _ in legs}
    print(f"::notice::order filled {pd.Timestamp(o['filled_at']).tz_convert(ET):%H:%M:%S} ET at credit {fill:.2f} (submitted {pd.Timestamp(o['submitted_at']).tz_convert(ET):%H:%M:%S}); data cost ${cost:.3f}")
    for t, g in df.groupby("t"):
        q = {r.symbol: (r.bid_px_00, r.ask_px_00) for r in g.itertuples()}
        if len(q) < 4:
            continue
        mid = sum(((b + a) / 2) * (1 if side[s] == "sell" else -1) for s, (b, a) in q.items())
        nat = sum((b if side[s] == "sell" else -a) for s, (b, a) in q.items())
        print(f"::notice::  {t} ET real condor: mid {mid:.3f}, natural (sell into bids) {nat:.3f} | fill {fill:.2f} = mid {fill - mid:+.3f}")
