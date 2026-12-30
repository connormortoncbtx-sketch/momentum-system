"""
research/late_exit.py -- late-day profit lock for the live XSP 1pm condor (Dec 30, 2026; Connor: "Do the test").
Motivation: Dec 23 (90% odds at 15:45, then a last-15-minute rally took most of the risk).

PRE-REGISTERED (written before any data was bought):
  trades    the live rule with the gamma skip (xsp_skip2 MODE=late: k 0.5, $2 wings, range < 1.4, net_gex >= -0.114),
            Databento-era days only (2023-03-28 onward; data runs to Oct 2026). Entry credit = mid - 0.01 at 14:00 ET.
  data      Databento OPRA cbbo-1m for the trade's FOUR legs only (raw OCC symbols), 15:25-15:59 ET. Cost cap $20.
  rule      at check time T, cost to close = buy the shorts at the ask, sell the longs at the bid (natural). If that
            cost <= (1 - f) x credit (i.e. >= f of the max profit is locked in), close and pay another $2.21 in fees.
            Otherwise hold to the cash settlement.
            Variants: T in {15:30, 15:45, 15:50, 'both 15:30 and 15:45'} x f in {0.80, 0.85, 0.90}.
  PRIMARY   'both 15:30 and 15:45', f = 0.85.
  pass      PRIMARY raises growth at the 15% stake vs holding in BOTH 2023-24 and 2025-26, and does not lower the mean
            per-trade return by more than 0.5 points in either period.
"""
import os
import numpy as np, pandas as pd
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw"); CAP = float(os.environ.get("LE_CAP") or 20)


def osi(d, k, r):
    return f"XSP   {d:%y%m%d}{r}{int(round(k * 1000)):08d}"


def pull(z):
    import databento as dbn
    C = dbn.Historical(os.environ["DATABENTO_API_KEY"]); path = f"{RAW}/late_legs.parquet"
    have = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["d"])
    done = set(pd.to_datetime(have.d).dt.date) if len(have) else set(); spent = 0.0; add = []
    for d, r in z.iterrows():
        if d.date() in done or d < pd.Timestamp("2023-03-28"):
            continue
        syms = [osi(d, r.ps, "P"), osi(d, r.ps - 2, "P"), osi(d, r.cs, "C"), osi(d, r.cs + 2, "C")]
        s = pd.Timestamp(f"{d:%Y-%m-%d} 15:25", tz="America/New_York").tz_convert("UTC")
        kw = dict(dataset="OPRA.PILLAR", schema="cbbo-1m", symbols=syms, stype_in="raw_symbol", start=s.isoformat(), end=(s + pd.Timedelta(minutes=35)).isoformat())
        try:
            c = C.metadata.get_cost(**kw)
            if spent + c > CAP:
                print(f"::warning::cost cap reached at ${spent:.2f}"); break
            df = C.timeseries.get_range(**kw).to_df().reset_index(); spent += c
        except Exception as ex:
            print(f"::notice::{d:%Y-%m-%d}: {str(ex)[:100]}"); continue
        if len(df):
            df["t"] = pd.to_datetime(df.ts_event if "ts_event" in df else df.ts_recv).dt.tz_convert("America/New_York").dt.strftime("%H:%M")
            add.append(pd.DataFrame({"d": d, "sym": df.symbol.astype(str), "t": df.t, "bid": df.bid_px_00.astype(float), "ask": df.ask_px_00.astype(float)}))
    if add:
        have = pd.concat([have] + add, ignore_index=True); have.to_parquet(path, index=False)
    print(f"::notice::leg quotes for {have.d.nunique() if len(have) else 0} days; spent ${spent:.2f}")
    return have


def run(z):
    z = z[z.index >= pd.Timestamp("2023-03-28")].copy()
    Q = pull(z); Q["d"] = pd.to_datetime(Q.d)
    Q = Q.dropna(subset=["bid", "ask"]).drop_duplicates(["d", "sym", "t"], keep="last")
    def close_cost(d, r, t):
        q = Q[(Q.d == d) & (Q.t == t)].set_index("sym")
        legs = [(osi(d, r.ps, "P"), -1), (osi(d, r.ps - 2, "P"), 1), (osi(d, r.cs, "C"), -1), (osi(d, r.cs + 2, "C"), 1)]
        if any(s not in q.index for s, _ in legs):
            return None
        if any(q.loc[s].ask <= 0 for s, side in legs if side < 0):
            return None
        return sum((q.loc[s].ask if side < 0 else -q.loc[s].bid) for s, side in legs)   # pay asks on shorts, receive bids on longs
    rules = {"15:30": ["15:30"], "15:45": ["15:45"], "15:50": ["15:50"], "15:30+15:45": ["15:30", "15:45"]}
    out = []
    for d, r in z.iterrows():
        risk = 2 - r.cr; base = r.live; row = {"d": d, "hold": base}
        costs = {t: close_cost(d, r, t) for t in ("15:30", "15:45", "15:50")}
        if all(v is None for v in costs.values()):
            continue
        for rn, ts in rules.items():
            for f in (0.80, 0.85, 0.90):
                res = base
                for t in ts:
                    c = costs.get(t)
                    if c is not None and c <= (1 - f) * r.cr:
                        res = (r.cr - c) / risk - 2 * 2.21 / (100 * risk); break
                row[f"{rn}|{f}"] = res
        out.append(row)
    T = pd.DataFrame(out).set_index("d")
    def g(x):
        x = x.dropna(); yrs = max((x.index.max() - x.index.min()).days / 365.25, 0.1)
        return np.expm1(np.log1p(0.15 * x.clip(lower=-1)).sum() / yrs)
    print(f"::notice::{len(T)} trades with late quotes ({T.index.min():%Y-%m}..{T.index.max():%Y-%m})")
    ok = True
    for col in ["hold"] + [c for c in T.columns if c != "hold"]:
        line = []
        for lab, sel in (("2023-24", T.index.year <= 2024), ("2025-26", T.index.year >= 2025)):
            x = T[sel][col]; line.append(f"{lab}: {x.mean()*100:+.1f}%/trade, {g(x)*100:+.0f}%/yr")
            if col == "15:30+15:45|0.85":
                h = T[sel]["hold"]; ok &= g(x) > g(h) and x.mean() >= h.mean() - 0.005
        closed = (T[col] != T["hold"]).mean() if col != "hold" else 0
        print(f"::notice::LATE {col:16} " + " | ".join(line) + (f" | closed early on {closed:.0%} of days" if col != "hold" else "") + ("  <- PRIMARY" if col == "15:30+15:45|0.85" else ""))
    print(f"::notice::LATE DECISION: {'PASSES' if ok else 'fails'}")
