"""
research/databento_xsp.py -- XSP option quotes at the 1pm-CT entry (14:00 ET) from Databento (OPRA, cbbo-1m), an
independent source (Dec 19, 2026; Connor: "these massive data gaps from ThetaData ... give me a lot of pause" -> "Let's
do it"). Budget approved: ~$11 (cost check: ~$0.02 per day for 14:00-14:03 ET).

MODE=validate : ~60 days ThetaData ALSO has (2024-01..06, 2026-05..10). Compare, contract by contract at 14:00 ET:
                bid / ask / mid differences, and the live condor's credit and implied move from each source.
                PRE-STATED reading: ThetaData is confirmed if the median |mid difference| on the condor's legs is
                <= $0.01 and the condor credit differs by <= $0.01 on average. Otherwise its results are suspect.
MODE=gap      : every trading day 2024-07-01 .. 2026-04-30 (ThetaData's hole). Saved to the private raw cache as
                xsp_db.parquet in the same layout as xsp_1m.parquet (d, strike, right, ms, bid, ask) for the trend re-run.
Raw data stays in the private Actions cache (licensed); only aggregates are printed.
"""
import os, sys, re, json, datetime as dt
import numpy as np, pandas as pd
import databento as db
RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
MODE = os.environ.get("MODE", "validate")
ET = "America/New_York"
OSI = re.compile(r"XSP\s*(\d{6})([CP])(\d{8})")
C = db.Historical(os.environ["DATABENTO_API_KEY"])
SPENT = {"usd": 0.0}
CAP = float(os.environ.get("DB_CAP_USD", "12"))


HHMM = "15:00" if MODE == "gap15" else "14:00"      # Dec 21: MODE=gap15 pulls the 3pm-ET minute for the 15:00 search


def pull_day(day):
    s = pd.Timestamp(f"{day} {HHMM}", tz=ET).tz_convert("UTC"); e = s + pd.Timedelta(minutes=3)
    kw = dict(dataset="OPRA.PILLAR", schema="cbbo-1m", symbols=["XSP.OPT"], stype_in="parent", start=s.isoformat(), end=e.isoformat())
    import time
    def retry(f):                                   # Dec 21: Databento returned a transient 502 mid-pull
        for i in range(5):
            try:
                return f()
            except Exception as ex:
                if i == 4 or "502" not in str(ex) and "503" not in str(ex) and "504" not in str(ex) and "timed out" not in str(ex):
                    raise
                time.sleep(15 * (i + 1))
    cost = retry(lambda: C.metadata.get_cost(**kw))
    if SPENT["usd"] + cost > CAP:
        raise SystemExit(f"::warning::budget cap ${CAP} reached (spent ${SPENT['usd']:.2f}) -- stopping")
    df = retry(lambda: C.timeseries.get_range(**kw).to_df())
    SPENT["usd"] += cost
    if df.empty:
        return None
    df = df.reset_index()
    tcol = "ts_recv" if "ts_recv" in df.columns else df.columns[0]
    df["t"] = pd.to_datetime(df[tcol], utc=True).dt.tz_convert(ET)
    df = df[df.t.dt.strftime("%H:%M") == HHMM]                   # the entry minute
    m = df.symbol.astype(str).str.extract(OSI)
    df = df.assign(exp=m[0], right=m[1], strike=pd.to_numeric(m[2], errors="coerce") / 1000)
    df = df[df.exp == pd.Timestamp(day).strftime("%y%m%d")]      # same-day expiry only
    out = pd.DataFrame({"d": pd.Timestamp(day), "strike": df.strike.astype("float32"), "right": df.right,
                        "ms": np.int32(int(HHMM[:2]) * 3600000), "bid": df.bid_px_00.astype("float32"), "ask": df.ask_px_00.astype("float32")})
    return out.groupby(["d", "strike", "right"], as_index=False).last()


def atm_condor(q):
    B = {(round(float(k), 3), r): (b, a) for k, r, b, a in zip(q.strike, q.right, q.bid, q.ask) if a > 0 and a >= b >= 0}
    ks = sorted({k for k, r in B if (k, "C") in B and (k, "P") in B})
    if not ks:
        return None
    par = [(k, k + sum(B[(k, "C")]) / 2 - sum(B[(k, "P")]) / 2) for k in ks]
    S = min(par, key=lambda x: abs(x[0] - x[1]))[1]; a = float(round(S))
    if (a, "C") not in B or (a, "P") not in B:
        return None
    M = sum(B[(a, "C")]) / 2 + sum(B[(a, "P")]) / 2
    ps, cs = round(S - M), round(S + M)
    L = [(float(ps), "P"), (float(ps - 1), "P"), (float(cs), "C"), (float(cs + 1), "C")]
    if any(x not in B for x in L):
        return None
    sg = [-1, 1, -1, 1]
    return dict(S=S, M=M, legs=L, credit=sum(-s * sum(B[x]) / 2 for s, x in zip(sg, L)))


def main():
    sb = pd.read_parquet(f"{RD}/results/spy_15m_raw_2016.parquet")
    tdays = sorted(set(pd.to_datetime(sb.ts.dt.date)))
    if MODE == "validate":
        th = pd.read_parquet(f"{RAW}/xsp_1m.parquet"); th["d"] = pd.to_datetime(th.d)
        th = th[th.ms == 14 * 3600000]
        have = sorted(d for d in set(th.d) if (pd.Timestamp("2024-01-01") <= d <= pd.Timestamp("2024-06-30")) or d >= pd.Timestamp("2026-05-01"))
        days = have[::max(1, len(have) // 60)][:60]
        diffs, cr = [], []
        for d in days:
            q = pull_day(d.date())
            if q is None or q.empty:
                print(f"::notice::{d:%Y-%m-%d}: Databento returned nothing"); continue
            t = th[th.d == d]
            j = q.merge(t, on=["strike", "right"], suffixes=("_db", "_th"))
            j = j[(j.ask_db > 0) & (j.ask_th > 0)]
            cdb, cth = atm_condor(q), atm_condor(t)
            if cdb and cth:
                legs = set(cdb["legs"]) | set(cth["legs"])
                jl = j[[ (float(k), r) in legs for k, r in zip(j.strike, j.right)]]
                diffs += list(((jl.bid_db + jl.ask_db) / 2 - (jl.bid_th + jl.ask_th) / 2).abs())
                cr.append((d, cdb["credit"], cth["credit"], cdb["M"] / cdb["S"] * 100, cth["M"] / cth["S"] * 100, cdb["legs"] == cth["legs"]))
        R = pd.DataFrame(cr, columns=["d", "cr_db", "cr_th", "mv_db", "mv_th", "same_strikes"])
        dd = pd.Series(diffs)
        ok = len(dd) and dd.median() <= 0.01 and (R.cr_db - R.cr_th).abs().mean() <= 0.01
        print(f"::notice::VALIDATION: {len(R)} days compared (spent ${SPENT['usd']:.2f}) | condor legs: median |mid diff| ${dd.median():.3f}, "
              f"90th pct ${dd.quantile(0.9):.3f} | condor credit Databento {R.cr_db.mean():.3f} vs ThetaData {R.cr_th.mean():.3f} "
              f"(avg |diff| {(R.cr_db - R.cr_th).abs().mean():.3f}) | implied move {R.mv_db.mean():.3f}% vs {R.mv_th.mean():.3f}% | "
              f"same strikes chosen {R.same_strikes.mean()*100:.0f}%")
        print(f"::notice::VERDICT (pre-stated): ThetaData {'CONFIRMED by Databento' if ok else 'DISAGREES with Databento -- treat its results as suspect'}")
    else:
        path = f"{RAW}/xsp_db.parquet" if MODE == "gap" else f"{RAW}/xsp_db15.parquet"
        have = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["d"])
        done = set(pd.to_datetime(have.d)) if len(have) else set()
        days = [d for d in tdays if pd.Timestamp("2024-07-01") <= d <= pd.Timestamp("2026-04-30") and d not in done]
        print(f"::notice::gap pull: {len(days)} trading days to fetch ({len(done)} cached)")
        add = []
        try:
            for i, d in enumerate(days):
                q = pull_day(d.date())
                if q is not None and len(q):
                    add.append(q)
                if i % 40 == 39:
                    print(f"  {i + 1}/{len(days)} days, spent ${SPENT['usd']:.2f}", flush=True)
        finally:
            if add:
                have = pd.concat([have] + add, ignore_index=True); have.to_parquet(path, index=False)
            n = len(set(pd.to_datetime(have.d))) if len(have) else 0
            print(f"::notice::gap pull: {n} days cached in {os.path.basename(path)}; spent ${SPENT['usd']:.2f} this run")


if __name__ == "__main__":
    main()
