"""
research/dec_gap.py -- SPY vs XSP same-minute pricing in December 2026 (Dec 18; Connor: "it's counterintuitive... these
should have more liquidity recently" -> "Do it"). Every trading day Dec 1-17, at 14:00 and 15:00 ET (the live entry
minutes): real ThetaData quotes for the same-day SPY and XSP chains. Per day: implied move (ATM straddle at spot, as % of
spot), the live-rule condor's credit / 4-leg spread, payout at the close and result. If XSP's ~12-15% lower implied
move has closed with this year's liquidity, the 2019-26 conclusion is stale. Aggregates and per-day ratios only.
"""
import os, sys, io, json, urllib.request, urllib.parse, datetime as dt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import options_theta as OT

SLOTS = {"14:00": 1.0, "15:00": 0.5}
DAYS = [d.date() for d in pd.bdate_range("2026-12-01", "2026-12-17")]


def ms_of(h):
    a, b = map(int, h.split(":")); return (a * 60 + b) * 60000


def chain(root, d, et):
    ds = d.strftime("%Y%m%d"); m = ms_of(et)
    rows = OT.get_v2("/v2/bulk_hist/option/quote", root=root, exp=ds, start_date=ds, end_date=ds, ivl=60000,
                     start_time=m, end_time=m + 120000, use_csv="false")
    if not rows:
        return {}
    df = pd.DataFrame(rows); low = {c.lower(): c for c in df.columns}
    q = pd.DataFrame({"k": pd.to_numeric(df[low["strike"]], errors="coerce"), "r": df[low["right"]].astype(str).str[0].str.upper(),
                      "ms": pd.to_numeric(df[low["ms_of_day"]], errors="coerce"),
                      "b": pd.to_numeric(df[low["bid"]], errors="coerce"), "a": pd.to_numeric(df[low["ask"]], errors="coerce")})
    if q.k.median() > 5000:
        q["k"] /= 1000
    q = q[(q.ms == m) & (q.a > 0) & (q.a >= q.b)]
    return {(round(float(k), 3), r): (float(b), float(a)) for k, r, b, a in zip(q.k, q.r, q.b, q.a)}


def closes():
    H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
    q = dict(timeframe="1Day", start="2026-11-28", end="2026-12-17", adjustment="raw", feed="sip")
    js = json.loads(urllib.request.urlopen(urllib.request.Request("https://data.alpaca.markets/v2/stocks/SPY/bars?" + urllib.parse.urlencode(q), headers=H), timeout=60).read())
    spy = {pd.Timestamp(b["t"][:10]).date(): b["c"] for b in js.get("bars") or []}
    raw = urllib.request.urlopen("https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500", timeout=60).read()
    f = pd.read_csv(io.BytesIO(raw)); f.columns = ["d", "v"]
    spx = {pd.Timestamp(d).date(): float(v) for d, v in zip(f.d, pd.to_numeric(f.v, errors="coerce")) if v == v}
    return spy, spx


def main():
    spy_c, spx_c = closes()
    out = []
    for d in DAYS:
        for et, k in SLOTS.items():
            row = dict(d=str(d), slot=et)
            for root in ("SPY", "XSP"):
                Q = chain(root, d, et)
                ks = sorted({kk for kk, r in Q if (kk, "C") in Q and (kk, "P") in Q})
                if not ks:
                    break
                mid = lambda kk, r: sum(Q[(kk, r)]) / 2
                par = [(kk, kk + mid(kk, "C") - mid(kk, "P")) for kk in ks]
                S = min(par, key=lambda x: abs(x[0] - x[1]))[1]
                lo = max([kk for kk in ks if kk <= S], default=ks[0]); hi = min([kk for kk in ks if kk >= S], default=ks[-1])
                st = lambda kk: mid(kk, "C") + mid(kk, "P")
                M = st(lo) if hi == lo else st(lo) + (st(hi) - st(lo)) * (S - lo) / (hi - lo)
                ps, cs = round(S - k * M), round(S + k * M)
                L = [(ps, "P", -1), (ps - 1, "P", 1), (cs, "C", -1), (cs + 1, "C", 1)]
                qq = [Q.get((float(kk), r)) for kk, r, _ in L]
                settle = (spy_c.get(d) if root == "SPY" else (spx_c[d] / 10 if d in spx_c else None))
                row[f"{root}_move"] = M / S * 100
                if all(qq) and settle:
                    cr = sum(-s * (x[0] + x[1]) / 2 for x, (_, _, s) in zip(qq, L))
                    pay = sum(-s * (max(settle - kk, 0) if r == "C" else max(kk - settle, 0)) for kk, r, s in L)
                    row.update({f"{root}_credit": cr, f"{root}_spread": sum(x[1] - x[0] for x in qq), f"{root}_pay": pay,
                                f"{root}_win": pay < cr, f"{root}_gap_pct": (cs - ps) / S * 100})
            if "XSP_move" in row and "SPY_move" in row:
                out.append(row)
                print(f"::notice::{d} {et} ET: implied move SPY {row['SPY_move']:.3f}% vs XSP {row['XSP_move']:.3f}% "
                      f"(XSP {(row['XSP_move']/row['SPY_move']-1)*100:+.0f}%) | credit SPY {row.get('SPY_credit', float('nan')):.3f} vs XSP {row.get('XSP_credit', float('nan')):.3f} | "
                      f"4-leg spread SPY {row.get('SPY_spread', float('nan')):.3f} vs XSP {row.get('XSP_spread', float('nan')):.3f} | "
                      f"win SPY {row.get('SPY_win')} / XSP {row.get('XSP_win')}")
    R = pd.DataFrame(out)
    if len(R):
        g = (R.XSP_move / R.SPY_move - 1) * 100
        print(f"::notice::DECEMBER ({len(R)} slots): XSP implied move vs SPY {g.mean():+.1f}% on average (median {g.median():+.1f}%, "
              f"range {g.min():+.0f}% to {g.max():+.0f}%) | 2019-26 history was about -12 to -15%")
        for u in ("SPY", "XSP"):
            if f"{u}_credit" in R:
                h = R.dropna(subset=[f"{u}_credit"])
                print(f"::notice::{u}: credit {h[f'{u}_credit'].mean():.3f}, paid at close {h[f'{u}_pay'].mean():.3f}, wins {h[f'{u}_win'].mean()*100:.0f}% "
                      f"({int(h[f'{u}_win'].sum())}/{len(h)}), 4-leg spread {h[f'{u}_spread'].mean():.3f}")


if __name__ == "__main__":
    main()
