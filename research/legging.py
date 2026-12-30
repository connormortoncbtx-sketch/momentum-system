"""
research/legging.py -- idea #3: leg into the condor between 13:00 and 14:00 ET (Dec 30, 2026; Connor: "Let's get started").

PRE-REGISTERED (written before any data was bought):
  days      live-rule days (range < 1.4) from 2023-04 to Oct 2026 (Databento era), from xsp_skip2 MODE=leg.
  strikes   from the 13:00 ET XSP chain (Databento, parent, 1 minute): spot by put-call parity, straddle M13;
            shorts round(S13 -/+ 0.5 M13), $2 wings. Leg quotes 13:00-14:00 ET (raw OCC symbols, 1-minute).
  legging   check every 5 minutes 13:05..13:55 (spot path = S13 x SPY / SPY at 13:00, 5-min bars): sell the CALL spread
            the first time spot >= S13 + 0.25 M13, the PUT spread the first time spot <= S13 - 0.25 M13; any side not
            triggered is sold at 14:00. Each vertical at its mid - 0.005.
  baselines the same strikes sold together at 13:00, and together at 14:00 (mid - 0.01). Same settlement, $2.21 fees.
  pass      legged mean per trade beats BOTH baselines in BOTH 2023-24 and 2025-26, and growth at 15% beats the better
            baseline in both. Cost cap $15.
"""
import os, re
import numpy as np, pandas as pd
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw"); RD = os.environ.get("RESEARCH_DATA", "research_data"); CAP = float(os.environ.get("LEG_CAP") or 15)
OSI = re.compile(r"^(\w+?)\s*(\d{6})([CP])(\d{8})$")


def osi(d, k, r):
    return f"XSP   {d:%y%m%d}{r}{int(round(k * 1000)):08d}"


def pull(days):
    import databento as dbn
    C = dbn.Historical(os.environ["DATABENTO_API_KEY"]); spent = 0.0
    p1, p2 = f"{RAW}/leg_chain1300.parquet", f"{RAW}/leg_legs.parquet"
    ch = pd.read_parquet(p1) if os.path.exists(p1) else pd.DataFrame(columns=["d"]); lg = pd.read_parquet(p2) if os.path.exists(p2) else pd.DataFrame(columns=["d"])
    have = set(pd.to_datetime(ch.d)) if len(ch) else set(); add_c, add_l = [], []
    for d in days:
        if d in have:
            continue
        s = pd.Timestamp(f"{d:%Y-%m-%d} 13:00", tz="America/New_York").tz_convert("UTC")
        kw = dict(dataset="OPRA.PILLAR", schema="cbbo-1m", symbols=["XSP.OPT"], stype_in="parent", start=s.isoformat(), end=(s + pd.Timedelta(minutes=1)).isoformat())
        try:
            c = C.metadata.get_cost(**kw)
            if spent + c > CAP:
                print(f"::warning::cost cap at ${spent:.2f}"); break
            df = C.timeseries.get_range(**kw).to_df().reset_index(); spent += c
        except Exception as ex:
            print(f"::notice::{d:%Y-%m-%d}: {str(ex)[:80]}"); continue
        m = df.symbol.astype(str).str.strip().str.extract(OSI)
        df = df.assign(exp=m[1], right=m[2], strike=pd.to_numeric(m[3], errors="coerce") / 1000)
        df = df[df.exp == d.strftime("%y%m%d")]
        if not len(df):
            continue
        q = pd.DataFrame({"d": d, "strike": df.strike, "right": df.right, "bid": df.bid_px_00.astype(float), "ask": df.ask_px_00.astype(float)})
        q = q[(q.ask > 0) & (q.ask >= q.bid)]; add_c.append(q)
        B = {(float(k), r): (b + a) / 2 for k, r, b, a in zip(q.strike, q.right, q.bid, q.ask)}
        ks = sorted({k for k, r in B if (k, "C") in B and (k, "P") in B})
        if len(ks) < 5:
            continue
        S = min(((k, k + B[(k, "C")] - B[(k, "P")]) for k in ks), key=lambda x: abs(x[0] - x[1]))[1]
        a = min(ks, key=lambda k: abs(k - S)); M = B[(a, "C")] + B[(a, "P")]
        ps, cs = round(S - 0.5 * M), round(S + 0.5 * M)
        syms = [osi(d, ps, "P"), osi(d, ps - 2, "P"), osi(d, cs, "C"), osi(d, cs + 2, "C")]
        kw2 = dict(dataset="OPRA.PILLAR", schema="cbbo-1m", symbols=syms, stype_in="raw_symbol", start=s.isoformat(), end=(s + pd.Timedelta(minutes=62)).isoformat())
        try:
            spent += C.metadata.get_cost(**kw2); l = C.timeseries.get_range(**kw2).to_df().reset_index()
            l["t"] = pd.to_datetime(l.ts_recv if "ts_recv" in l else l.index).dt.tz_convert("America/New_York").dt.strftime("%H:%M")
            add_l.append(pd.DataFrame({"d": d, "sym": l.symbol.astype(str), "t": l.t, "bid": l.bid_px_00.astype(float), "ask": l.ask_px_00.astype(float), "S13": S, "M13": M, "ps": ps, "cs": cs}))
        except Exception as ex:
            print(f"::notice::legs {d:%Y-%m-%d}: {str(ex)[:80]}")
    if add_c:
        pd.concat([ch] + add_c, ignore_index=True).to_parquet(p1, index=False)
    if add_l:
        lg = pd.concat([lg] + add_l, ignore_index=True); lg.to_parquet(p2, index=False)
    print(f"::notice::legging data: {lg.d.nunique() if len(lg) else 0} days; spent ${spent:.2f}")
    return lg


def run(R):
    z = R.set_index("d"); z = z[z.index >= pd.Timestamp("2023-04-01")]
    L = pull(list(z.index)); L["d"] = pd.to_datetime(L.d); L = L.dropna(subset=["bid", "ask"]).drop_duplicates(["d", "sym", "t"], keep="last")
    f5 = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet"); f5["ts"] = pd.to_datetime(f5.ts); f5["d"] = f5.ts.dt.normalize(); f5["tm"] = f5.ts.dt.strftime("%H:%M")
    spy = f5.set_index(["d", "tm"]).close
    rows = []
    for d, g in L.groupby("d"):
        if d not in z.index:
            continue
        r0 = g.iloc[0]; S, M, ps, cs = r0.S13, r0.M13, r0.ps, r0.cs
        P1, P2, C1, C2 = osi(d, ps, "P"), osi(d, ps - 2, "P"), osi(d, cs, "C"), osi(d, cs + 2, "C")
        book = {(s_, t): (b, a) for s_, t, b, a in zip(g.sym, g.t, g.bid, g.ask)}
        def last(sym, t):                                          # latest quote at or before minute t
            ks = [tt for (s_, tt) in book if s_ == sym and tt <= t]
            return book[(sym, max(ks))] if ks else None
        def vert(short, long, t):
            a, b = last(short, t), last(long, t)
            return None if a is None or b is None else (sum(a) / 2 - sum(b) / 2)
        pv13, cv13 = vert(P1, P2, "13:00"), vert(C1, C2, "13:00"); pv14, cv14 = vert(P1, P2, "14:00"), vert(C1, C2, "14:00")
        if None in (pv13, cv13, pv14, cv14):
            continue
        try:
            s13 = float(spy.loc[(d, "13:00")])
        except KeyError:
            continue
        tc = tp = "14:00"
        for t in ("13:05", "13:10", "13:15", "13:20", "13:25", "13:30", "13:35", "13:40", "13:45", "13:50", "13:55"):
            if (d, t) not in spy.index:
                continue
            x = S * float(spy.loc[(d, t)]) / s13
            if tc == "14:00" and x >= S + 0.25 * M:
                tc = t
            if tp == "14:00" and x <= S - 0.25 * M:
                tp = t
        cvl, pvl = vert(C1, C2, tc), vert(P1, P2, tp)
        if cvl is None or pvl is None:
            continue
        st = z.loc[d].settle
        pay = max(ps - st, 0) - max(ps - 2 - st, 0) + max(st - cs, 0) - max(st - cs - 2, 0)
        res = lambda cr: max((cr - pay) / (2 - cr), -1) - 2.21 / (100 * (2 - cr))
        rows.append(dict(d=d, legged=res(cvl + pvl - 0.01), at13=res(cv13 + pv13 - 0.01), at14=res(cv14 + pv14 - 0.01),
                         cr_leg=cvl + pvl - 0.01, cr13=cv13 + pv13 - 0.01, cr14=cv14 + pv14 - 0.01, legged_any=(tc != "14:00") or (tp != "14:00")))
    T = pd.DataFrame(rows).set_index("d")
    def gr(x):
        yrs = max((x.index.max() - x.index.min()).days / 365.25, 0.1); return np.expm1(np.log1p(0.15 * x.clip(lower=-1)).sum() / yrs)
    ok = True
    print(f"::notice::LEG {len(T)} days; a side was legged early on {T.legged_any.mean():.0%}; avg credit legged {T.cr_leg.mean():.3f} vs together at 13:00 {T.cr13.mean():.3f} / 14:00 {T.cr14.mean():.3f}")
    for lab, sel in (("2023-24", T.index.year <= 2024), ("2025-26", T.index.year >= 2025)):
        x = T[sel]
        print(f"::notice::LEG {lab}: legged {x.legged.mean()*100:+.1f}%/trade ({gr(x.legged)*100:+.0f}%/yr) | together 13:00 {x.at13.mean()*100:+.1f}% ({gr(x.at13)*100:+.0f}%/yr) | together 14:00 {x.at14.mean()*100:+.1f}% ({gr(x.at14)*100:+.0f}%/yr) | n {len(x)}")
        ok &= x.legged.mean() > max(x.at13.mean(), x.at14.mean()) and gr(x.legged) > max(gr(x.at13), gr(x.at14))
    print(f"::notice::LEG DECISION: {'PASSES' if ok else 'fails'}")
