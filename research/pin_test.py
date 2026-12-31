"""
research/pin_test.py -- dealer pinning / gamma as a skip signal for the live 1pm condor, on SPX (Dec 22, 2026;
Connor: "Go for it").

PRE-REGISTERED (written before any result):
  data      same-day SPXW open interest from Databento OPRA statistics (published pre-open; window 05:00-09:30 ET), 2023-03-28
            .. 2026-12-18, cost cap $15; 14:00 ET SPXW quotes (cached) for implied vols and gamma (T = 2 trading hours).
  trade     the live rule on SPX as in index_condor.py (k 0.5, wings ~0.27% of spot, SPY range skip 1.4, quarter-spread
            fills, $4.80 fees).
  signals   NET_GEX = sum dollar-gamma x (call OI - put OI) / sum dollar-gamma x (call OI + put OI)  (standard dealer
                      convention: dealers long calls / short puts; negative = dealers short gamma = moves get amplified)
                      -> skip when LOW
            PIN     = same-day OI within +/-0.25% of spot / OI within +/-2% -> skip when LOW (no magnet near the price)
  threshold 25th percentile on P1 (2023-03..2024-12) only.
  pass      growth at the 15% stake higher with the skip in P2 (2025-01..2026-12, held out) AND skipped trades below kept
            in P1. 2 more trials (condor total ~18). Only one holdout period exists for SPX OI -> a pass is provisional.
  mechanism check: correlation of each signal with |close - 14:00 forward| / straddle (does high gamma pin the afternoon?).
Aggregates only; raw OI cached privately.
"""
import os, sys, json, math, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import index_condor as IC
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
CAP = float(os.environ.get("PIN_CAP") or 15)
P2 = pd.Timestamp("2025-01-01")
lock = threading.Lock(); spent = [0.0]


def pull_oi(C, days):
    path = f"{RAW}/oi_spxw.parquet"
    have = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["d"])
    done = set(pd.to_datetime(have.d).dt.date) if len(have) else set()
    todo = [d for d in days if d not in done]
    print(f"::notice::OI: {len(done)} days cached, {len(todo)} to pull", flush=True)

    def one(d):
        s = pd.Timestamp(f"{d} 05:00", tz="America/New_York").tz_convert("UTC"); e = pd.Timestamp(f"{d} 09:30", tz="America/New_York").tz_convert("UTC")
        kw = dict(dataset="OPRA.PILLAR", schema="statistics", symbols=["SPXW.OPT"], stype_in="parent", start=s.isoformat(), end=e.isoformat())
        try:
            c = C.metadata.get_cost(**kw)
            with lock:
                if spent[0] + c > CAP:
                    return None
                spent[0] += c
            df = C.timeseries.get_range(**kw).to_df().reset_index()
        except Exception as ex:
            return ("err", str(ex)[:100])
        if not len(df):
            return None
        st = pd.to_numeric(df.stat_type, errors="coerce")
        df = df[(st == 9) | (df.stat_type.astype(str).str.upper().str.contains("OPEN_INTEREST"))]
        m = df.symbol.astype(str).str.strip().str.extract(IC.OSI)
        df = df.assign(exp=m[1], right=m[2], strike=pd.to_numeric(m[3], errors="coerce") / 1000)
        df = df[df.exp == d.strftime("%y%m%d")]
        if not len(df):
            return None
        g = df.groupby(["strike", "right"]).quantity.last().reset_index()
        return g.assign(d=pd.Timestamp(d))

    add = []
    with ThreadPoolExecutor(8) as ex:
        for i, r in enumerate(ex.map(one, todo)):
            if isinstance(r, tuple):
                if i < 3:
                    print(f"::notice::OI error: {r[1]}")
                continue
            if r is not None:
                add.append(r)
    if add:
        have = pd.concat([have] + add, ignore_index=True); have.to_parquet(path, index=False)
    print(f"::notice::OI: {have.d.nunique() if len(have) else 0} days; spent ${spent[0]:.2f}", flush=True)
    return have


def ncdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def bs(S, K, T, v, call):
    d1 = (np.log(S / K) + 0.5 * v * v * T) / (v * np.sqrt(T)); d2 = d1 - v * np.sqrt(T)
    return np.where(call, S * ncdf(d1) - K * ncdf(d2), K * ncdf(-d2) - S * ncdf(-d1)), d1


def signals(Q, OI):
    T = (2 / 6.5) / 252; out = []
    OI = OI.copy(); OI["d"] = pd.to_datetime(OI.d)
    oi = {d: {(round(float(k), 3), r): float(q) for k, r, q in zip(g.strike, g.right, g.quantity)} for d, g in OI.groupby("d")}
    for d, q in Q.groupby(pd.to_datetime(Q.d)):
        if d not in oi:
            continue
        q = q[(q.ask > 0) & (q.ask >= q.bid) & (q.bid >= 0)]
        B = {(round(float(k), 3), r): (b + a) / 2 for k, r, b, a in zip(q.strike, q.right, q.bid, q.ask)}
        ks = sorted({k for k, r in B if (k, "C") in B and (k, "P") in B})
        if len(ks) < 10:
            continue
        S = min(((k, k + B[(k, "C")] - B[(k, "P")]) for k in ks), key=lambda x: abs(x[0] - x[1]))[1]
        atm = min(ks, key=lambda k: abs(k - S)); M = B[(atm, "C")] + B[(atm, "P")]
        K = np.array([k for k in ks if abs(k / S - 1) <= 0.02])
        if len(K) < 5:
            continue
        otm_call = K >= S
        px = np.array([B[(k, "C")] if c else B[(k, "P")] for k, c in zip(K, otm_call)])
        lo, hi = np.full(len(K), 0.01), np.full(len(K), 3.0)
        for _ in range(40):                                  # vectorised bisection for implied vol
            mid = (lo + hi) / 2; v, _d = bs(S, K, T, mid, otm_call); hi = np.where(v > px, mid, hi); lo = np.where(v > px, lo, mid)
        iv = (lo + hi) / 2; _, d1 = bs(S, K, T, iv, otm_call)
        gam = np.exp(-d1 ** 2 / 2) / np.sqrt(2 * np.pi) / (S * iv * np.sqrt(T)) * S * S * 0.01 * 100
        oc = np.array([oi[d].get((round(float(k), 3), "C"), 0.0) for k in K]); op = np.array([oi[d].get((round(float(k), 3), "P"), 0.0) for k in K])
        tot = (gam * (oc + op)).sum()
        if tot <= 0:
            continue
        near = np.abs(K / S - 1) <= 0.0025
        # Dec 22 add (Connor: "other greeks ... see if there's an angle"): dealer CHARM and VANNA, same convention as GEX
        # (dealers long calls / short puts). x = delta drift to expiry with the price unchanged (1{S>K} - N(d1)), the
        # total charm flow left in the day; vanna = dDelta/dvol = -phi(d1) d2 / vol. Normalised to [-1, 1].
        d2 = d1 - iv * np.sqrt(T); ph = np.exp(-d1 ** 2 / 2) / np.sqrt(2 * np.pi)
        x = (K < S).astype(float) - ncdf(d1); van = -ph * d2 / iv
        den_c = ((oc + op) * np.abs(x)).sum(); den_v = ((oc + op) * np.abs(van)).sum()
        out.append(dict(d=d, net_gex=(gam * (oc - op)).sum() / tot, pin=(oc + op)[near].sum() / max((oc + op).sum(), 1), S=S, M=M,
                        charm=((oc - op) * x).sum() / den_c if den_c > 0 else np.nan,
                        vanna=((oc - op) * van).sum() / den_v if den_v > 0 else np.nan))
    return pd.DataFrame(out)


def override(Q, OI):
    """PRE-REGISTERED Dec 30 (Connor: should the skip rules relate to each other? -> "Sure").
    SPX live shape (k 0.5, ~0.27% wings, quarter-spread fills, $4.80 fees) on EVERY day with OI (no skips applied), then:
      live  skip if range >= 1.4 OR net_gex < -0.114
      A     range skip NOT applied when net_gex is in its top quarter (cut from 2023-24 days)
      B     gamma skip NOT applied when range is in its bottom quarter (cut from 2023-24 days)
    PASS (each override separately): growth at a 15% stake above live in BOTH 2023-24 and 2025-26.
    The range x gamma table is reported for context only."""
    globals()["_ALLDAY"] = True
    R = magnet(Q, OI, allday=True)
    p1 = R[R.index < P2]; g75 = p1.net.quantile(0.75); r25 = p1.rr.quantile(0.25)
    live = (R.rr >= 1.4) | (R.net < -0.114)
    A = ((R.rr >= 1.4) & (R.net < g75)) | (R.net < -0.114)
    B = (R.rr >= 1.4) | ((R.net < -0.114) & (R.rr > r25))
    print(f"::notice::OVERRIDE {len(R)} SPX days; cuts from 2023-24: gamma top quarter >= {g75:+.3f}, range bottom quarter <= {r25:.2f}")
    print(f"::notice::OVERRIDE days A adds back: {int((live & ~A).sum())}; days B adds back: {int((live & ~B).sum())}")
    res = {}
    for lab, sel in (("2023-24", R.index < P2), ("2025-26", R.index >= P2)):
        z = R[sel]
        for nm, sk in (("live", live), ("A", A), ("B", B)):
            k = z.base[~sk[sel]]; res[(nm, lab)] = IC.growth(k)
            add = z.base[(live & ~sk)[sel]]
            print(f"::notice::OVERRIDE {lab} {nm:4}: {len(k)} trades, {k.mean()*100:+.1f}%/trade, growth {res[(nm, lab)]*100:+.0f}%/yr"
                  + (f" | the {len(add)} added-back days averaged {add.mean()*100:+.1f}%" if nm != "live" else ""))
    for nm in ("A", "B"):
        ok = all(res[(nm, l)] > res[("live", l)] for l in ("2023-24", "2025-26"))
        print(f"::notice::OVERRIDE DECISION {nm}: {'PASSES' if ok else 'fails'}")
    rb = pd.cut(R.rr, [0, 0.7, 1.0, 1.4, 99], labels=["range <0.7", "0.7-1.0", "1.0-1.4", ">=1.4"])
    gb = pd.cut(R.net, [-9, -0.114, R.net.median(), 9], labels=["gamma < -0.114", "mid", "high"])
    t = R.groupby([rb, gb], observed=True).base.agg(["mean", "count"])
    print("::notice::OVERRIDE table (all years, mean result per trade, n): " + " | ".join(f"{a}/{b}: {r['mean']*100:+.1f}% ({int(r['count'])})" for (a, b), r in t.iterrows()))


def magnet(Q, OI, allday=False):
    """PRE-REGISTERED Dec 30 (Connor: "Go"; idea #1): centre the condor on the dealer-gamma MAGNET strike.
    Days: the live rule on SPX (range skip, gamma skip net_gex >= -0.114). Magnet = the strike within 1% of spot with the
    largest gamma x (call OI + put OI) at 14:00 ET. If |magnet - spot| <= 0.5 x straddle, the condor is centred on the
    magnet (shorts magnet -/+ 0.5 x straddle, same wings); otherwise unchanged. Quarter-spread fills, $4.80 fees.
    PASS only if (1) magnet-centred growth at a 15% stake beats spot-centred in BOTH 2023-24 and 2025-26, AND
    (2) mechanism: on shifted days the close lands nearer the magnet than the 14:00 spot (mean |close - magnet| <
    mean |close - spot|), with the slope of (close - spot) on (magnet - spot) > 0 at t >= 2."""
    import math
    T = (2 / 6.5) / 252; cl, rr, p14 = IC.etf_bars("SPY")
    OI = OI.copy(); OI["d"] = pd.to_datetime(OI.d)
    oi = {d: {(round(float(k), 3), r): float(q) for k, r, q in zip(g.strike, g.right, g.quantity)} for d, g in OI.groupby("d")}
    rows = []
    for d, q in Q.groupby(pd.to_datetime(Q.d)):
        if d not in oi or d not in cl.index or d not in p14.index or not rr.get(d, np.nan) < (99 if allday else 1.4):
            continue
        q = q[(q.ask > 0) & (q.ask >= q.bid) & (q.bid >= 0)]
        B = {(round(float(k), 3), r): (float(b), float(a)) for k, r, b, a in zip(q.strike, q.right, q.bid, q.ask)}
        mid = lambda k, r: sum(B[(k, r)]) / 2
        ks = sorted({k for k, r in B if (k, "C") in B and (k, "P") in B})
        if len(ks) < 10:
            continue
        S = min(((k, k + mid(k, "C") - mid(k, "P")) for k in ks), key=lambda x: abs(x[0] - x[1]))[1]
        atm = min(ks, key=lambda k: abs(k - S)); M = mid(atm, "C") + mid(atm, "P")
        K = np.array([k for k in ks if abs(k / S - 1) <= 0.02])
        otm = K >= S; px = np.array([mid(k, "C") if c else mid(k, "P") for k, c in zip(K, otm)])
        lo, hi = np.full(len(K), 0.01), np.full(len(K), 3.0)
        for _ in range(40):
            md = (lo + hi) / 2; v, _d = bs(S, K, T, md, otm); hi = np.where(v > px, md, hi); lo = np.where(v > px, lo, md)
        iv = (lo + hi) / 2; _, d1 = bs(S, K, T, iv, otm)
        gam = np.exp(-d1 ** 2 / 2) / (S * iv * np.sqrt(T))
        oc = np.array([oi[d].get((round(float(k), 3), "C"), 0.0) for k in K]); op = np.array([oi[d].get((round(float(k), 3), "P"), 0.0) for k in K])
        tot = (gam * (oc + op)).sum()
        if tot <= 0:
            continue
        net = (gam * (oc - op)).sum() / tot
        if net < -0.114 and not allday:
            continue
        near = np.abs(K / S - 1) <= 0.01
        mag = float(K[near][np.argmax((gam * (oc + op))[near])]) if near.any() else S
        settle = float(cl[d]) * S / float(p14[d])
        near_s = [k for k in ks if abs(k - S) < 0.01 * S]; step = min(np.diff(sorted(near_s))) if len(near_s) > 2 else 5.0
        w = step * np.ceil(0.0027 * S / step - 1e-9)
        def condor(c):
            ps = min((k for k, r in B if r == "P"), key=lambda k: abs(k - (c - 0.5 * M))); cs = min((k for k, r in B if r == "C"), key=lambda k: abs(k - (c + 0.5 * M)))
            L = [(ps, "P", -1), (ps - w, "P", 1), (cs, "C", -1), (cs + w, "C", 1)]
            if cs <= ps or any((round(x, 3), r) not in B for x, r, _ in L):
                return None
            qs = [B[(round(x, 3), r)] for x, r, _ in L]
            m_cr = sum(-sd * (b + a) / 2 for (b, a), (_, _, sd) in zip(qs, L)); nat = sum((b if sd < 0 else -a) for (b, a), (_, _, sd) in zip(qs, L))
            if not 0.025 * w <= m_cr <= 0.40 * w:
                return None
            cr = m_cr - 0.25 * (m_cr - nat)
            pay = sum(-sd * (max(settle - x, 0) if r == "C" else max(x - settle, 0)) for x, r, sd in L)
            return (cr - pay - 0.048) / (w - cr)
        base = condor(S)
        shift = abs(mag - S) <= 0.5 * M and abs(mag - S) >= step / 2
        mg = condor(mag) if shift else base
        if base is None or mg is None:
            continue
        rows.append(dict(d=d, S=S, M=M, mag=mag, settle=settle, shift=shift, base=base, mag_r=mg, net=net, rr=float(rr.get(d, np.nan))))
    R = pd.DataFrame(rows).set_index("d")
    if allday:
        return R
    print(f"::notice::MAGNET {len(R)} live-rule SPX days 2023-26; shifted on {R['shift'].mean():.0%}; median |magnet - spot| on shifted days {(R[R['shift']].mag - R[R['shift']].S).abs().median():.1f} pts (straddle {R.M.median():.1f})")
    sh = R[R["shift"]]
    a = (sh.settle - sh.mag).abs().mean(); b = (sh.settle - sh.S).abs().mean()
    x = (sh.mag - sh.S).values; y = (sh.settle - sh.S).values
    slope = (x * y).sum() / (x * x).sum(); res = y - slope * x; se = np.sqrt((res ** 2).sum() / max(len(x) - 1, 1) / (x * x).sum())
    print(f"::notice::MAGNET mechanism (shifted days, n {len(sh)}): mean |close - magnet| {a:.2f} vs |close - spot| {b:.2f} pts; slope of (close - spot) on (magnet - spot) {slope:+.2f} (t {slope / se:.1f})")
    ok = a < b and slope / se >= 2
    for lab, sel in (("2023-24", R.index < P2), ("2025-26", R.index >= P2)):
        z = R[sel]
        print(f"::notice::MAGNET {lab}: spot-centred {z.base.mean()*100:+.1f}%/trade, {IC.growth(z.base)*100:+.0f}%/yr | magnet-centred {z.mag_r.mean()*100:+.1f}%/trade, {IC.growth(z.mag_r)*100:+.0f}%/yr "
              f"| shifted days only: {z[z['shift']].base.mean()*100:+.1f}% -> {z[z['shift']].mag_r.mean()*100:+.1f}% (n {int(z['shift'].sum())})")
        ok &= IC.growth(z.mag_r) > IC.growth(z.base)
    print(f"::notice::MAGNET DECISION: {'PASSES' if ok else 'fails'}")
    R["dist"] = (R.mag - R.S).abs() / R.M                                   # Dec 30 diagnostic only
    q = pd.qcut(R.dist, 3, labels=["near", "mid", "far"], duplicates="drop")
    for lab, sel in (("2023-24", R.index < P2), ("2025-26", R.index >= P2)):
        z = R[sel]; qq = q[sel]
        print(f"::notice::MAGNET DIAG {lab}: spot-centred result by magnet distance tercile: " + " / ".join(f"{k} {z.base[qq == k].mean()*100:+.1f}% (n {int((qq == k).sum())})" for k in ("near", "mid", "far")))


def greeks(Z, label, G=None):
    """PRE-REGISTERED Dec 22 (before any result; stricter bar, Connor: "we can be stricter now"):
    signals |CHARM| and |VANNA| (imbalance size; a condor is hurt by a push in either direction) -> skip when in the top
    25% of all signal days 2023-03..2024-12 (P1), ON TOP of the live gamma rule (net_gex < -0.114 already skipped).
    PASS only if ALL hold: (1) gamma+X growth at 15% > gamma-only in P1 AND P2, on SPX AND on XSP; (2) among gamma-kept
    trades, X-skipped average below X-kept in P1 AND P2 on both; (3) mechanism: |X| correlates positively with the
    afternoon |move| / straddle. Trials now ~20; this is the bar for a 2nd live skip."""
    G = Z if G is None else G
    for sig in ("charm", "vanna"):
        th = G[G.index < P2][sig].abs().quantile(0.75)
        mech = G[sig].abs().corr(G.aft) if "aft" in G else float("nan")
        ok = True; line = []
        for pl, sel in (("P1", Z.index < P2), ("P2", Z.index >= P2)):
            z = Z[sel & (Z.net_gex >= -0.114)]; x = z[sig].abs() > th
            gk, xk, xs = z.r, z.r[~x], z.r[x]
            line.append(f"{pl}: X skips {x.mean():.0%} of gamma-kept, X-skipped {xs.mean()*100:+.1f}% vs X-kept {xk.mean()*100:+.1f}%/trade, "
                        f"growth gamma-only {IC.growth(gk)*100:+.0f}% -> +X {IC.growth(xk)*100:+.0f}%/yr")
            ok &= (IC.growth(xk) > IC.growth(gk)) and (xs.mean() < xk.mean())
        print(f"::notice::GREEKS {label} |{sig}| (top-25% cut {th:.3f}; mechanism corr with afternoon move {mech:+.2f}): " + " | ".join(line)
              + f" -> {'meets the bar on ' + label if ok and (mech > 0 if mech == mech else True) else 'FAILS on ' + label}")


def combo(Q, Z):
    """Dec 22 diagnostic (Connor: "how would those gel with this skip rule? just run the numbers") -- no new rule.
    Adds the xsp_skip2 signals computed on SPX (same definitions, the XSP DEV thresholds: rich_today < 0.876,
    skew > 0.078) and pin < P1 25th pct, combined with NET_GEX < -0.114 (skip if ANY selected signal fires)."""
    f5 = pd.read_parquet(f"{IC.RD}/intraday_liquid/5m_SPY.parquet"); f5["ts"] = pd.to_datetime(f5.ts)
    f5["d"] = f5.ts.dt.normalize(); f5["tm"] = f5.ts.dt.strftime("%H:%M"); f5 = f5[(f5.tm >= "09:30") & (f5.tm < "14:00")]
    rv = f5.groupby("d").close.apply(lambda x: np.std(np.diff(np.log(x.values))) * np.sqrt(24) if len(x) >= 20 else np.nan)
    sk = {}
    for d, q in Q.groupby(pd.to_datetime(Q.d)):
        if d not in Z.index:
            continue
        q = q[(q.ask > 0) & (q.ask >= q.bid) & (q.bid >= 0)]
        B = {(round(float(k), 3), r): (b + a) / 2 for k, r, b, a in zip(q.strike, q.right, q.bid, q.ask)}
        S, M = Z.S[d], Z.M[d]
        pk = sorted(k for k, r in B if r == "P"); ck = sorted(k for k, r in B if r == "C")
        if not pk or not ck:
            continue
        ps = min(pk, key=lambda k: abs(k - (S - 0.5 * M))); cs = min(ck, key=lambda k: abs(k - (S + 0.5 * M)))
        sk[d] = (B[(ps, "P")] - B[(cs, "C")]) / M
    Z = Z.copy(); Z["skew"] = pd.Series(sk); Z["rich_today"] = (Z.M / Z.S) / (0.8 * Z.index.map(rv))
    pin_th = Z[Z.index < P2].pin.quantile(0.25)
    fire = {"gex": Z.net_gex < -0.114, "rich": Z.rich_today < 0.876, "skew": Z["skew"] > 0.078, "pin": Z.pin < pin_th}
    if os.environ.get("MODE") == "greeks":
        greeks(Z, "SPX"); return
    if os.environ.get("MODE") == "meta":
        import lever_meta as LM
        LM.meta(Z.r, fire["gex"], {k: v for k, v in fire.items() if k != "gex"}, "SPX (base = range + gamma)")
        return
    print("::notice::COMBO share of days each fires (P1 / P2): " + ", ".join(f"{k} {v[Z.index < P2].mean():.0%}/{v[Z.index >= P2].mean():.0%}" for k, v in fire.items()))
    print("::notice::COMBO overlap with gex (share of gex-skip days the other also flags): " + ", ".join(f"{k} {(v & fire['gex']).sum() / max(fire['gex'].sum(), 1):.0%}" for k, v in fire.items() if k != "gex"))
    sets = [("none", []), ("gex only", ["gex"]), ("gex+pin", ["gex", "pin"]), ("gex+skew", ["gex", "skew"]), ("gex+rich", ["gex", "rich"]),
            ("gex+skew+pin", ["gex", "skew", "pin"]), ("all four", ["gex", "rich", "skew", "pin"]), ("skew only", ["skew"]), ("rich only", ["rich"])]
    for lab, ks in sets:
        skip = pd.Series(False, index=Z.index)
        for k in ks:
            skip |= fire[k].fillna(False)
        line = []
        for pl, sel in (("2023-24", Z.index < P2), ("2025-26", Z.index >= P2)):
            z = Z[sel]; sp = skip[sel]; kept = z.r[~sp]
            line.append(f"{pl}: trade {(~sp).mean():.0%} of days, {kept.mean()*100:+.1f}%/trade, {IC.growth(kept)*100:+.0f}%/yr")
        yrs = " ".join(f"{y}:{IC.growth(Z.r[(Z.index.year == y) & ~skip])*100:+.0f}%" for y in sorted(set(Z.index.year)))
        print(f"::notice::COMBO {lab:13} | " + " | ".join(line) + f" | by year {yrs}")


def main():
    import databento as dbn
    C = dbn.Historical(os.environ["DATABENTO_API_KEY"])
    Q = pd.read_parquet(f"{RAW}/idx_spxw_1400.parquet"); Q["d"] = pd.to_datetime(Q.d)
    days = sorted(set(Q.d.dt.date))
    OI = pull_oi(C, days)
    if os.environ.get("MODE") == "magnet":
        magnet(Q, OI); return
    if os.environ.get("MODE") == "override":
        override(Q, OI); return
    T = IC.trades(Q, "SPY"); T = T[T.fill == "q"].set_index("d").r
    G = signals(Q, OI).set_index("d")
    cl, _, p14 = IC.etf_bars("SPY")
    G["aft"] = [abs(float(cl[d]) * G.S[d] / float(p14[d]) - G.S[d]) / G.M[d] if d in cl.index and d in p14.index else np.nan for d in G.index]
    Z = G.join(T.rename("r"), how="inner")
    print(f"::notice::{len(G)} days with OI signals, {len(Z)} with a live-rule SPX trade ({Z.index.min():%Y-%m-%d}..{Z.index.max():%Y-%m-%d})")
    print("::notice::mechanism: corr with afternoon |move| / straddle: " + ", ".join(f"{c} {G[c].corr(G.aft):+.2f}" for c in ("net_gex", "pin"))
          + " | corr with trade result: " + ", ".join(f"{c} {Z[c].corr(Z.r):+.2f}" for c in ("net_gex", "pin")))
    if os.environ.get("MODE") in ("combo", "meta", "greeks"):
        combo(Q, Z); return
    for sig in ("net_gex", "pin"):
        th = Z[Z.index < P2][sig].quantile(0.25); ok = True
        for lab, sel in (("P1 2023-24", Z.index < P2), ("P2 2025-26 (held out)", Z.index >= P2)):
            z = Z[sel]; skip = z[sig] < th; kept, sk = z.r[~skip], z.r[skip]
            print(f"::notice::{sig} (DEV th {th:+.3f}) {lab}: skip {skip.mean():.0%}, skipped {sk.mean()*100:+.1f}% vs kept {kept.mean()*100:+.1f}%/trade, "
                  f"growth {IC.growth(z.r)*100:+.0f}% -> {IC.growth(kept)*100:+.0f}%/yr, losers caught {(sk < 0).sum()}/{(z.r < 0).sum()} for {(sk > 0).sum()} winners")
            ok &= (sk.mean() < kept.mean()) if lab.startswith("P1") else (IC.growth(kept) > IC.growth(z.r))
        print(f"::notice::DECISION {sig}: {'PASSES (provisional: one holdout)' if ok else 'fails'}")
    # robustness (added after the pass, Dec 22 -- diagnostics, not new trials): other cutoffs, by year, t of skipped vs kept,
    # overlap with the range rule, both signals together
    _, rr, _ = IC.etf_bars("SPY"); Z["rr"] = Z.index.map(rr)
    print(f"::notice::ROBUST corr(net_gex, range ratio) {Z.net_gex.corr(Z.rr):+.2f}; corr(net_gex, pin) {Z.net_gex.corr(Z.pin):+.2f}")
    for qn in (0.10, 0.20, 0.30, 0.40):
        th = Z[Z.index < P2].net_gex.quantile(qn); line = []
        for lab, sel in (("P1", Z.index < P2), ("P2", Z.index >= P2)):
            z = Z[sel]; skip = z.net_gex < th; a, b = z.r[skip], z.r[~skip]
            t = (b.mean() - a.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)) if len(a) > 2 else float("nan")
            line.append(f"{lab} skip {skip.mean():.0%}, kept {b.mean()*100:+.1f}% vs skipped {a.mean()*100:+.1f}% (t {t:.1f}), growth {IC.growth(z.r)*100:+.0f}->{IC.growth(b)*100:+.0f}%/yr")
        print(f"::notice::ROBUST cutoff P1-{int(qn*100)}th pct ({th:+.3f}): " + " | ".join(line))
    th = Z[Z.index < P2].net_gex.quantile(0.25)
    for y, z in Z.groupby(Z.index.year):
        skip = z.net_gex < th
        print(f"::notice::ROBUST {y}: n {len(z)}, skip {skip.mean():.0%}, kept {z.r[~skip].mean()*100:+.1f}% vs skipped {z.r[skip].mean()*100:+.1f}%, growth {IC.growth(z.r)*100:+.0f}->{IC.growth(z.r[~skip])*100:+.0f}%/yr")
    q5 = pd.qcut(Z.net_gex, 5, labels=False)
    print("::notice::ROBUST quintiles of net_gex (all days), mean result: " + ", ".join(f"Q{i+1} {Z.r[q5 == i].mean()*100:+.1f}% (afternoon move {Z.aft[q5 == i].mean():.2f}x straddle)" for i in range(5)))


if __name__ == "__main__":
    main()
