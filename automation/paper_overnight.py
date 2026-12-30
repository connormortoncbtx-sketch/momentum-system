"""
automation/paper_overnight.py -- Paper 3 (ALPACA_PAPER3_*): overnight momentum with WHOLE shares in the closing and
opening auctions (Dec 30, 2026; Connor: switch the paper SPY strategies to the suggested ones).

Same basket as shadow #8 (automation/shadow_overnight.py: the live-proxy top 10 from the latest formation Friday,
entered from the Monday close after formation). Equal weight, whole shares, ~95% of paper equity.
  MODE=buy   (daytime, before 15:50 ET): first reconciles last night, then submits market-on-close BUYS (tif cls).
  MODE=sell  (evening / before 09:28 ET): submits market-on-open SELLS (tif opg) for every stock position held.
Ledger data/paper_overnight_ledger.jsonl, one row per night: the paper fills vs the official close / open prints
(the question this account answers: do auction orders really get the clean prints the strategy needs?). Paper only;
percent / basis points only in the public ledger.
"""
import os, sys, json, datetime as dt, urllib.request, urllib.parse, pathlib
from zoneinfo import ZoneInfo
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "automation"))
ET = ZoneInfo("America/New_York")
BASE, DATA = "https://paper-api.alpaca.markets", "https://data.alpaca.markets"
K, S = os.environ.get("ALPACA_PAPER3_KEY"), os.environ.get("ALPACA_PAPER3_SECRET")
LEDGER = ROOT / "data/paper_overnight_ledger.jsonl"; STATE = ROOT / "data/paper_overnight_state.json"
MODE = (os.environ.get("MODE") or "buy").lower()


def api(method, path, body=None, base=BASE, **q):
    url = base + path + ("?" + urllib.parse.urlencode(q) if q else "")
    r = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                               headers={"APCA-API-KEY-ID": K, "APCA-API-SECRET-KEY": S, "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=30) as f:
        t = f.read()
        return json.loads(t) if t else {}


def notify(title, msg):
    ch = os.environ.get("NTFY_CHANNEL")
    if ch:
        try:
            urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{ch}", data=msg.encode(), headers={"Title": title}, method="POST"), timeout=20)
        except Exception:
            pass


def basket(today):
    import shadow_overnight as SO
    st = json.loads((ROOT / "data/shadow_overnight_state.json").read_text())
    fri = SO.form_friday(today)
    first_entry = fri + dt.timedelta(days=3)                      # Monday close after formation
    if today < first_entry:
        fri = SO.form_friday(fri)
    key = fri.isoformat()
    names = st.get("picks", {}).get(key)
    if not names:
        names = SO.picks_for(fri, st)                             # computes from scores; state not written back here
    return list(names), key


def official(sym, day):
    q = dict(timeframe="1Day", start=day, end=day, feed="sip", adjustment="raw")
    b = api("GET", f"/v2/stocks/{sym}/bars", base=DATA, **q).get("bars") or []
    return (b[0]["o"], b[0]["c"]) if b else (None, None)


def reconcile():
    """Pair the latest filled MOC buys with the following MOO sells; one ledger row per night."""
    st = json.loads(STATE.read_text()) if STATE.exists() else {"done": []}
    orders = api("GET", "/v2/orders", status="closed", limit=500, direction="desc", after=(dt.date.today() - dt.timedelta(days=10)).isoformat())
    fills = [o for o in orders if o.get("status") == "filled" and o.get("time_in_force") in ("cls", "opg")]
    buys = {}; rows = []
    for o in sorted(fills, key=lambda o: o["filled_at"]):
        d = dt.datetime.fromisoformat(o["filled_at"].replace("Z", "+00:00")).astimezone(ET).date().isoformat()
        if o["side"] == "buy":
            buys[o["symbol"]] = (d, float(o["filled_avg_price"]), float(o["filled_qty"]))
        elif o["symbol"] in buys:
            d0, pb, q = buys.pop(o["symbol"]); ps = float(o["filled_avg_price"])
            rows.append(dict(sym=o["symbol"], d0=d0, d1=d, pb=pb, ps=ps, q=q))
    by_night = {}
    for r in rows:
        by_night.setdefault((r["d0"], r["d1"]), []).append(r)
    out = []
    for (d0, d1), rs in sorted(by_night.items()):
        if f"{d0}>{d1}" in st["done"]:
            continue
        cost = sum(r["pb"] * r["q"] for r in rs); val = sum(r["ps"] * r["q"] for r in rs)
        slip_b, slip_s, n_off = [], [], 0
        for r in rs:
            _, c0 = official(r["sym"], d0); o1, _ = official(r["sym"], d1)
            if c0 and o1:
                slip_b.append((r["pb"] / c0 - 1) * 1e4); slip_s.append((o1 / r["ps"] - 1) * 1e4)
            else:
                n_off += 1
        row = dict(entry_close=d0, open_date=d1, names=len(rs), night_bp=round((val / cost - 1) * 1e4, 1),
                   buy_vs_official_close_bp=round(sum(slip_b) / len(slip_b), 2) if slip_b else None,
                   sell_vs_official_open_bp=round(sum(slip_s) / len(slip_s), 2) if slip_s else None, unmatched=n_off)
        out.append(row); st["done"].append(f"{d0}>{d1}")
    if out:
        with open(LEDGER, "a") as fh:
            for r in out:
                fh.write(json.dumps(r) + "\n")
        st["done"] = st["done"][-200:]; STATE.write_text(json.dumps(st, indent=1))
        last = out[-1]
        notify("PAPER overnight (auctions)", f"night {last['entry_close']} -> {last['open_date']}: {last['night_bp']:+.1f} bp on {last['names']} names; "
               f"fills vs official prints: buy {last['buy_vs_official_close_bp']} bp, sell {last['sell_vs_official_open_bp']} bp (paper fills are simulated)")
    print(f"::notice::reconciled {len(out)} night(s)")


def main():
    if not K:
        print("::notice::no ALPACA_PAPER3_KEY -- skipped"); return
    now = dt.datetime.now(ET); today = now.date()
    clock = api("GET", "/v2/clock")
    if MODE == "sell":
        if any(o.get("time_in_force") == "opg" and o["side"] == "sell" for o in api("GET", "/v2/orders", status="open", limit=200)):
            print("::notice::MOO sells already queued"); return
        pos = [p for p in api("GET", "/v2/positions") if p.get("asset_class") == "us_equity" and float(p["qty"]) > 0]
        for p in pos:
            api("POST", "/v2/orders", dict(symbol=p["symbol"], qty=str(int(float(p["qty"]))), side="sell", type="market", time_in_force="opg"))
        print(f"::notice::queued {len(pos)} market-on-open sells"); return
    reconcile()
    if not clock.get("is_open"):
        print("::notice::market closed today -- no buys"); return
    if now.time() >= dt.time(15, 45):
        print("::warning::too late for market-on-close orders (cutoff 15:50 ET)"); return
    if any(o.get("time_in_force") == "cls" and o["side"] == "buy" for o in api("GET", "/v2/orders", status="open", limit=200)):
        print("::notice::MOC buys already queued today"); return
    if [p for p in api("GET", "/v2/positions") if p.get("asset_class") == "us_equity"]:
        print("::warning::positions still open (last night's MOO sells did not fill?) -- not adding more"); return
    names, form = basket(today)
    eq = float(api("GET", "/v2/account")["equity"]); per = 0.95 * eq / len(names); placed = 0
    for sym in names:
        try:
            t = api("GET", f"/v2/stocks/{sym}/trades/latest", base=DATA, feed="iex")["trade"]["p"]
            q = int(per // float(t))
            if q >= 1:
                api("POST", "/v2/orders", dict(symbol=sym, qty=str(q), side="buy", type="market", time_in_force="cls")); placed += 1
        except Exception as ex:
            print(f"::warning::{sym}: {str(ex)[:120]}")
    print(f"::notice::formation {form}: queued {placed}/{len(names)} market-on-close buys")


if __name__ == "__main__":
    main()
