"""research/xsp_gap_probe.py -- why are Jul 2024 - Apr 2026 XSP quotes missing from the cache? (Dec 19, 2026)
Tries several ThetaData request shapes on sample dates inside the hole and reports row counts. No data is saved."""
import os, sys, json, datetime as dt
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import options_theta as OT
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")

def ms(h, m): return (h * 60 + m) * 60000

def tryit(label, fn):
    try:
        r = fn(); n = len(r) if r is not None else 0
        ex = ""
        if n:
            x = r[0]; ex = str({k: x[k] for k in list(x)[:8]})[:160]
        print(f"::notice::  {label}: {n} rows {ex}")
    except Exception as e:
        print(f"::notice::  {label}: ERROR {str(e)[:200]}")

exps = OT.expirations("XSP")
by_year = pd.Series(sorted(exps)).map(lambda d: d.year).value_counts().sort_index()
print("::notice::XSP expirations listed by year: " + ", ".join(f"{y}: {n}" for y, n in by_year.items()))
empty = json.load(open(f"{RAW}/xsp_1m_empty.json")) if os.path.exists(f"{RAW}/xsp_1m_empty.json") else []
ey = pd.Series(pd.to_datetime(empty)).dt.year.value_counts().sort_index() if empty else pd.Series(dtype=int)
print("::notice::days recorded as 'no quotes' by year: " + ", ".join(f"{y}: {n}" for y, n in ey.items()))
cached = pd.read_parquet(f"{RAW}/xsp_1m.parquet", columns=["d"]).d if os.path.exists(f"{RAW}/xsp_1m.parquet") else pd.Series(dtype="datetime64[ns]")
cy = pd.to_datetime(cached).dt.year.value_counts().sort_index()
print("::notice::days cached by year (rows): " + ", ".join(f"{y}: {n}" for y, n in cy.items()))
s0, _ = OT.spot("SPY")
for ds in ("2024-08-07", "2024-11-13", "2025-02-12", "2025-06-11", "2025-10-15", "2026-03-11", "2026-06-10"):
    d = dt.date.fromisoformat(ds); y = d.strftime("%Y%m%d")
    S = float(s0[d]) if d in s0.index else None
    print(f"::notice::{ds}: listed expiry {d in exps}; SPY ~{S}")
    tryit("v2 bulk quote 14:00-14:02 1m (what the pull used)", lambda: OT.get_v2("/v2/bulk_hist/option/quote", root="XSP", exp=y, start_date=y, end_date=y, ivl=60000, start_time=ms(14, 0), end_time=ms(14, 2), use_csv="false"))
    tryit("v2 bulk quote whole day 15m", lambda: OT.get_v2("/v2/bulk_hist/option/quote", root="XSP", exp=y, start_date=y, end_date=y, ivl=900000, use_csv="false"))
    tryit("v2 bulk EOD", lambda: OT.get_v2("/v2/bulk_hist/option/eod", root="XSP", exp=y, start_date=y, end_date=y, use_csv="false"))
    if S:
        k = int(round(S)) * 1000
        tryit(f"v2 single contract quote C{k//1000} 1m 14:00", lambda: OT.get_v2("/v2/hist/option/quote", root="XSP", exp=y, strike=k, right="C", start_date=y, end_date=y, ivl=60000, start_time=ms(14, 0), end_time=ms(14, 2), use_csv="false"))
    tryit("v3 option/history/quote", lambda: OT.get("/option/history/quote", symbol="XSP", expiration=y, date=y, interval="1m", start_time="14:00:00", end_time="14:02:00"))
    tryit("v2 bulk quote SPXW 14:00 (control)", lambda: OT.get_v2("/v2/bulk_hist/option/quote", root="SPXW", exp=y, start_date=y, end_date=y, ivl=60000, start_time=ms(14, 0), end_time=ms(14, 2), use_csv="false"))
