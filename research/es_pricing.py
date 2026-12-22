"""
research/es_pricing.py -- are CME E-mini S&P same-day options priced RICHLY like SPY's, or EFFICIENTLY like SPX/XSP's?
(Dec 22, 2026; Connor: "there has to be a way to use SPY ... whatever the mechanics" -> futures options assign into a
futures contract (margin ~$1.5-2.5k for a Micro), not $70k of shares. Micro E-mini options are priced off the E-mini.)

PRE-REGISTERED (written before any result):
  data      Databento GLBX.MDP3 cbbo-1m at 14:00 ET, same-day-expiry E-mini options (daily codes: Mon E{w}A, Tue E{w}B,
            Wed E{w}C, Thu E{w}D, Fri EW{w}; w = week of month), ~60 days in 2024-26 that also have cached SPY quotes.
            Cost cap $2.
  measure   implied move = ATM straddle / forward (put-call parity), vs SPY's at the same minute (cached ThetaData).
            Reference: XSP/SPX ran ~12-15% BELOW SPY on the same days.
  reading   gap > -5%  -> priced like SPY (rich): worth a full futures-options backtest
            gap < -10% -> priced like SPX/XSP (efficient): the futures route carries no SPY-style premium
            in between -> ambiguous
Aggregates only.
"""
import os, re
import numpy as np, pandas as pd
import databento as db
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
C = db.Historical(os.environ["DATABENTO_API_KEY"]); CAP = 2.0; spent = 0.0
MON = "FGHJKMNQUVXZ"


def code(d):
    w = (d.day - 1) // 7 + 1
    return f"EW{w}" if d.weekday() == 4 else f"E{w}{'ABCD'[d.weekday()]}"


def atm_move(B):
    B = {k: v for k, v in B.items() if v[0] == v[0] and v[1] == v[1] and v[0] >= 0 and v[1] > 0 and v[1] >= v[0]}   # Dec 22 fix: drop NaN / one-sided quotes
    ks = sorted({k for k, r in B if (k, "C") in B and (k, "P") in B})
    if not ks:
        return None
    par = [(k, k + sum(B[(k, "C")]) / 2 - sum(B[(k, "P")]) / 2) for k in ks]
    S = min(par, key=lambda x: abs(x[0] - x[1]))[1]
    k0 = min(ks, key=lambda k: abs(k - S))
    return S, (sum(B[(k0, "C")]) + sum(B[(k0, "P")])) / 2 / S


def main():
    global spent
    Y = pd.read_parquet(f"{RAW}/collision/spy_q5.parquet"); Y["d"] = pd.to_datetime(Y.d)
    Y = Y[(Y.d >= "2024-01-01") & (Y.ms == 14 * 3600000) & (Y.ask > 0) & (Y.ask >= Y.bid)]
    days = sorted(set(Y.d)); days = days[::max(1, len(days) // 60)][:60]
    out = []
    cpath = f"{RAW}/es_opt_1400.parquet"
    cached = pd.read_parquet(cpath) if os.path.exists(cpath) else pd.DataFrame(columns=["d"])
    have = set(pd.to_datetime(cached.d)) if len(cached) else set()
    keep = [cached] if len(cached) else []
    for d in days:
        par = f"{code(d)}.OPT"
        s = pd.Timestamp(f"{d:%Y-%m-%d} 14:00", tz="America/New_York").tz_convert("UTC"); e = s + pd.Timedelta(minutes=1)
        kw = dict(dataset="GLBX.MDP3", schema="cbbo-1m", symbols=[par], stype_in="parent", start=s.isoformat(), end=e.isoformat())
        if d in have:
            df = cached[pd.to_datetime(cached.d) == d].drop(columns=["d"])
        else:
            try:
                c = C.metadata.get_cost(**kw)
                if spent + c > CAP:
                    print(f"::warning::cost cap reached (${spent:.2f})"); break
                df = C.timeseries.get_range(**kw).to_df().reset_index(); spent += c
                df = df[["symbol", "bid_px_00", "ask_px_00"]].assign(d=d)
                keep.append(df.copy()); df = df.drop(columns=["d"])
            except Exception as ex:
                print(f"::notice::{d:%Y-%m-%d} {par}: {str(ex)[:120]}"); continue
        if df.empty:
            print(f"::notice::{d:%Y-%m-%d} {par}: no data"); continue
        mcode = f"{MON[d.month - 1]}{d.year % 10}"
        m = df.symbol.astype(str).str.extract(r"^(\w+?)(\w\d) ([CP])(\d+)$")
        df = df.assign(pc=m[0], mon=m[1], r=m[2], k=pd.to_numeric(m[3], errors="coerce"))
        df = df[(df.mon == mcode) & df.k.notna() & (df.ask_px_00 > 0)]
        B = {(float(k), r): (b, a) for k, r, b, a in zip(df.k, df.r, df.bid_px_00, df.ask_px_00)}
        es = atm_move(B)
        q = Y[Y.d == d]
        BS = {(round(float(k), 3), r): (b, a) for k, r, b, a in zip(q.strike, q.right, q.bid, q.ask)}
        spy = atm_move(BS)
        if es and spy:
            out.append(dict(d=d, es=es[1] * 100, spy=spy[1] * 100, n=len(df)))
            print(f"::notice::{d:%Y-%m-%d} {par}: E-mini implied move {es[1]*100:.3f}% vs SPY {spy[1]*100:.3f}% ({(es[1]/spy[1]-1)*100:+.1f}%), {len(df)} quotes")
    if keep:
        pd.concat(keep, ignore_index=True).to_parquet(cpath, index=False)
    R = pd.DataFrame(out)
    if len(R):
        g = (R.es / R.spy - 1) * 100
        verdict = "priced like SPY (RICH) -> worth a full backtest" if g.mean() > -5 else "priced like SPX/XSP (EFFICIENT)" if g.mean() < -10 else "AMBIGUOUS"
        print(f"::notice::valid days {len(R)} of {len(days)} sampled")
        print(f"::notice::E-mini vs SPY implied move: mean {g.mean():+.1f}%, median {g.median():+.1f}% over {len(R)} days (XSP/SPX were -12 to -15%) -> {verdict}; spent ${spent:.2f}")


if __name__ == "__main__":
    main()
