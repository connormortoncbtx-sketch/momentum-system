"""
research/live_fills.py -- Connor's real XSP fills vs the real market at that minute (Dec 17, 2026). xsp_check used
ThetaData's quotes at mid / natural; live fills have sometimes looked better than Alpaca's indicative mid. This reads the
live account's filled multi-leg XSP orders since Nov 30 (Alpaca), rebuilds each condor's legs, pulls ThetaData's real
quotes for those 4 contracts at the fill minute, and compares: fill credit vs real mid / natural, all as fractions of the
wing width. Prints ratios only -- no contract counts, no dollar amounts (public repo).
"""
import os, sys, json, re, urllib.request, urllib.parse, datetime as dt
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import options_theta as OT

H = {"APCA-API-KEY-ID": os.environ["ALPACA_LIVE_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_LIVE_SECRET"]}


def alp(path, **q):
    return json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets" + path + "?" + urllib.parse.urlencode(q),
                                                                    headers=H), timeout=60).read())


def parse(sym):
    m = re.match(r"([A-Z]+)(\d{6})([CP])(\d{8})", sym)
    return m.group(1), dt.datetime.strptime(m.group(2), "%y%m%d").date(), m.group(3), int(m.group(4)) / 1000


def main():
    orders = alp("/v2/orders", status="closed", after="2026-11-29T00:00:00Z", limit=500, nested="true", direction="asc")
    rows = []
    for o in orders:
        legs = o.get("legs") or []
        if o.get("order_class") != "mleg" or len(legs) != 4 or not o.get("filled_at"):
            continue
        L = [(parse(l["symbol"]), l["side"], float(l.get("filled_avg_price") or 0)) for l in legs]
        if any(p[0] != "XSP" for p, _, _ in L) or not float(o.get("filled_qty") or 0):
            continue
        ft = pd.Timestamp(o["filled_at"]).tz_convert("America/New_York")
        st = pd.Timestamp(o["submitted_at"]).tz_convert("America/New_York")
        day = ft.date()
        if any(p[1] != day for p, _, _ in L):
            continue
        credit = sum((px if side == "sell" else -px) for _, side, px in L)
        if not any(px for _, _, px in L):
            credit = abs(float(o.get("filled_avg_price") or 0))
        width = max(abs(L[i][0][3] - L[j][0][3]) for i in range(4) for j in range(4) if L[i][0][2] == L[j][0][2])
        ds = day.strftime("%Y%m%d"); mins = {}
        for tag, t in (("submit", st), ("fill", ft)):
            ms = (t.hour * 60 + t.minute) * 60000
            q4 = []
            for (root, exp, right, k), side, _ in L:
                r = OT.get_v2("/v2/hist/option/quote", root="XSP", exp=ds, strike=int(round(k * 1000)), right=right,
                              start_date=ds, end_date=ds, ivl=60000, start_time=ms, end_time=ms + 120000, use_csv="false")
                if not r:
                    q4 = None; break
                df = pd.DataFrame(r); low = {c.lower(): c for c in df.columns}
                b, a = float(df[low["bid"]].iloc[0]), float(df[low["ask"]].iloc[0])     # the bar at the fill minute
                q4.append((side, b, a))
            if q4:
                mid = sum(((b + a) / 2) * (1 if s == "sell" else -1) for s, b, a in q4)
                nat = sum((b if s == "sell" else -a) for s, b, a in q4)
                mins[tag] = (mid / width, nat / width)
        rows.append(dict(date=str(day), et=ft.strftime("%H:%M:%S"), secs_to_fill=(ft - st).total_seconds(), fill=credit / width,
                         **{f"{tag}_{n}": v[i] for tag, v in mins.items() for i, n in enumerate(("mid", "nat"))}))
    R = pd.DataFrame(rows)
    led = [json.loads(l) for l in open("data/live_condor_ledger.jsonl")]
    for _, r in R.iterrows():
        slot = 14 if r.et < "14:45" else 15
        lg = next((x for x in led if x.get("date") == r.date and x.get("slot") == slot and x.get("credit_frac") is not None), {})
        print(f"::notice::{r.date} {r.et} ET (filled {r.secs_to_fill:.0f}s after submit): fill {r.fill:.3f} | real mid at fill {r.get('fill_mid', float('nan')):.3f}, "
              f"natural {r.get('fill_nat', float('nan')):.3f} | real mid at submit {r.get('submit_mid', float('nan')):.3f} | Alpaca indicative mid {lg.get('credit_frac_mid', float('nan'))}")
    if len(R):
        e = R.fill - R.fill_mid
        print(f"::notice::{len(R)} fills: average fill minus real mid {e.mean():+.3f} of width (median {e.median():+.3f}); "
              f"fills at/above real mid {(e >= -0.005).mean()*100:.0f}%; average fill minus real natural {(R.fill - R.fill_nat).mean():+.3f}")
        print("::notice::For scale: xsp_check scored at the real mid; each +0.01 of width is +1 point of return on a $1 condor's credit side.")


if __name__ == "__main__":
    main()
