"""
research/d7_imbalance.py -- D7 STEP 1 (pre-registered Dec 11 2026, docs/2026-10_strategy_research.md):
does the 15:50 ET closing-auction imbalance of 80 large caps predict the 15:50 -> official-close move of the S&P?
Runs ONLY in GitHub Actions (DATABENTO_API_KEY secret). Licensed data never leaves the runner except via actions/cache
(private to workflows). Prints test statistics only.
  python research/d7_imbalance.py estimate   -> cost estimate on a sample, extrapolated
  python research/d7_imbalance.py run        -> pull (resumable via cache dir), then test
"""
import datetime as dt, os, sys, json, time, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
warnings.filterwarnings("ignore")   # BentoWarnings: unresolved old tickers (FB/UTX), half-days, degraded days
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd

ET, UTC = ZoneInfo("America/New_York"), dt.timezone.utc
CACHE = os.environ.get("D7_CACHE", "d7_cache"); os.makedirs(CACHE, exist_ok=True)
RD = os.environ.get("RESEARCH_DATA", "research_data")
START, END = dt.date(2018, 5, 1), dt.date(2026, 10, 30)
MAX_COST = float(os.environ.get("D7_MAX_COST") or 100)
SYMS = ("AAPL MSFT NVDA AMZN GOOGL META AVGO TSLA COST NFLX PEP ADBE CSCO AMD QCOM TXN INTC AMGN INTU ISRG BKNG GILD "
        "ADP SBUX MDLZ ADI LRCX MU AMAT PYPL REGN VRTX CMCSA TMUS HON "
        "JPM V MA UNH XOM LLY JNJ PG HD WMT BAC KO CVX MRK ABBV CRM ORCL MCD ABT TMO DIS WFC ACN DHR VZ NKE PM "
        "NEE T LOW UNP RTX IBM CAT GS MS SPGI BLK C AXP DE BA LMT GE").split()
DATASETS = ("XNYS.PILLAR", "XNAS.ITCH")
NASDAQ_LISTED = set(SYMS[:35])                        # AAPL .. HON
VENUE_SYMS = {"XNYS.PILLAR": [x for x in SYMS if x not in NASDAQ_LISTED], "XNAS.ITCH": [x for x in SYMS if x in NASDAQ_LISTED]}


def days():
    b = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet"); b["ts"] = pd.to_datetime(b.ts)
    b["d"] = b.ts.dt.date; b["tm"] = b.ts.dt.strftime("%H:%M")
    p1550 = b[b.tm == "15:45"].set_index("d").close          # bar starting 15:45 closes at 15:50
    pclose = b[b.tm == "15:55"].set_index("d").close
    ds = [d for d in p1550.index if START <= d <= END]
    return ds, p1550, pclose


def window(d):
    a = dt.datetime.combine(d, dt.time(15, 50), ET).astimezone(UTC)
    return a, a + dt.timedelta(seconds=6)   # first message per symbol at/after 15:50:00; both venues publish every second


def client():
    import databento as db
    return db.Historical(os.environ["DATABENTO_API_KEY"])


def estimate():
    c = client(); ds, *_ = days(); sample = ds[:: max(1, len(ds) // 8)][:8]; tot = 0.0
    for d in sample:
        a, z = window(d)
        for ds_ in DATASETS:
            tot += c.metadata.get_cost(dataset=ds_, symbols=VENUE_SYMS[ds_], schema="imbalance", start=a.isoformat(), end=z.isoformat())
    est = tot / len(sample) * len(ds)
    # schema check on one recent day (structure only -- no values printed)
    a, z = window(ds[-1]); n = 0
    for ds_ in DATASETS:
        df = c.timeseries.get_range(dataset=ds_, symbols=VENUE_SYMS[ds_], schema="imbalance", start=a.isoformat(), end=z.isoformat()).to_df()
        n += len(df)
        print(f"schema {ds_}: rows {len(df)}, symbols {df.symbol.nunique() if len(df) else 0}, cols {list(df.columns)}")
        for col in ("side", "auction_type"):
            if col in df: print(f"  {col} values: {sorted(df[col].astype(str).unique())[:10]}")
    print(f"schema check: {n} rows, feature finite: {np.isfinite(feature(pd.concat([]) if False else df))}")
    print(f"::notice::D7 cost estimate: ${est:,.2f} for {len(ds)} days ({len(sample)}-day sample ${tot:.4f})")
    return est


def feature(df):
    if df is None or df.empty: return np.nan
    df = df.copy()
    if "auction_type" in df:
        at = df.auction_type.astype(str)
        df = df[at == "C"]
    df = df.sort_index().groupby("symbol").head(1)
    sgn = df.side.astype(str).map({"B": 1, "A": -1, "S": -1}).fillna(0)
    px = df.ref_price.astype(float)
    den = (df.paired_qty.astype(float) * px).sum()
    return float((sgn * df.total_imbalance_qty.astype(float) * px).sum() / den) if den > 0 else np.nan


def fetch_day(c, d):
    a, z = window(d); parts = []
    for ds_ in DATASETS:
        for attempt in range(3):
            try:
                df = c.timeseries.get_range(dataset=ds_, symbols=VENUE_SYMS[ds_], schema="imbalance",
                                            start=a.isoformat(), end=z.isoformat()).to_df()
                if df is not None and len(df): parts.append(df)
                break
            except Exception as e:
                if attempt == 2: print(f"  {d} {ds_}: {str(e)[:100]}", flush=True)
                time.sleep(2 + 3 * attempt)
    return d, feature(pd.concat(parts)) if parts else np.nan


def pull(budget_min=float(os.environ.get("D7_BUDGET_MIN") or 250)):
    """8 days in parallel; checkpoints every 25 days; stops cleanly at the time budget (rerun resumes from cache)."""
    c = client(); ds, *_ = days(); f = f"{CACHE}/X.json"; t0 = time.time()
    X = json.load(open(f)) if os.path.exists(f) else {}
    todo = [d for d in ds if d.isoformat() not in X]; print(f"pull: {len(todo)} days to fetch, {len(X)} cached", flush=True)
    done = 0
    with ThreadPoolExecutor(8) as ex:
        futs = []
        for d in todo:
            futs.append(ex.submit(fetch_day, c, d))
        for fu in as_completed(futs):
            d, v = fu.result(); X[d.isoformat()] = v; done += 1
            if done % 25 == 0:
                json.dump(X, open(f, "w")); print(f"  {done}/{len(todo)} ({(time.time()-t0)/60:.0f} min)", flush=True)
            if (time.time() - t0) / 60 > budget_min:
                for g in futs: g.cancel()
                json.dump(X, open(f, "w")); print(f"::warning::time budget hit at {done}/{len(todo)} -- rerun mode=run to resume", flush=True)
                return None
    json.dump(X, open(f, "w")); return X


def spx():
    txt = urllib.request.urlopen("https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv", timeout=30).read().decode()
    out = {}
    for line in txt.strip().splitlines()[1:]:
        p = line.split(",")
        try: out[dt.datetime.strptime(p[0], "%m/%d/%Y").date()] = float(p[-1])
        except Exception: pass
    return pd.Series(out).sort_index()


def ols(x, y):
    X = np.c_[np.ones(len(x)), x]; b, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b
    se = np.sqrt(e @ e / (len(y) - 2) * np.linalg.inv(X.T @ X)[1, 1]); r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b[1], b[1] / se, r2


def test(X):
    ds, p1550, pclose = days(); S = spx()
    idx = pd.Index(ds); pc = pclose.reindex(idx); sp = S.reindex(idx)
    ratio = (sp / pc).shift(1)                                  # SPX/SPY at the prior close
    y = sp / (p1550.reindex(idx) * ratio) - 1
    x = pd.Series({dt.date.fromisoformat(k): v for k, v in X.items()}).reindex(idx)
    D = pd.DataFrame({"x": x, "y": y}).dropna()
    D = D[np.abs(D.y) < 0.03]
    dev, hold = D[D.index < dt.date(2024, 1, 1)], D[D.index >= dt.date(2024, 1, 1)]
    bd, td, rd = ols(dev.x.values, dev.y.values); bh, th, rh = ols(hold.x.values, hold.y.values)
    sgn = np.sign(bd); top = hold[np.abs(hold.x) >= np.abs(hold.x).quantile(0.8)]
    hit = (np.sign(top.y) == np.sign(top.x) * sgn).mean()
    print(f"::notice::D7 dev  n={len(dev)} slope t {td:+.2f} R2 {rd:.4f}")
    print(f"::notice::D7 hold n={len(hold)} slope t {th:+.2f} (gate: >= +2.0 in dev sign {'+' if sgn > 0 else '-'}) R2 {rh:.4f}")
    print(f"::notice::D7 hold top-20% |X| days n={len(top)} direction hit {hit*100:.1f}% (gate >= 60%)")
    ok = (np.sign(bh) == sgn) and abs(th) >= 2.0 and hit >= 0.60
    print(f"::notice::D7 STEP 1: {'PASS -> pre-register STEP 2' if ok else 'FAIL -> D7 closed, do not buy imbalance data'}")


def spy_1min_at(t_hm="15:52"):
    """SPY price at t_hm ET each day from Alpaca 1-minute bars (free historical SIP); cached."""
    f = f"{CACHE}/spy_{t_hm.replace(':', '')}.json"
    if os.path.exists(f): return {dt.date.fromisoformat(k): v for k, v in json.load(open(f)).items()}
    key, sec = os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"]; out = {}
    h, m = map(int, t_hm.split(":")); bar_start = (dt.datetime(2000, 1, 1, h, m) - dt.timedelta(minutes=1)).strftime("%H:%M")
    for y in range(START.year, END.year + 1):
        for mo in range(1, 13):
            a = dt.date(y, mo, 1); z = (a + dt.timedelta(days=32)).replace(day=1)
            if z < START or a > END: continue
            url = (f"https://data.alpaca.markets/v2/stocks/SPY/bars?timeframe=1Min&start={a}T19:00:00Z&end={z}T00:00:00Z"
                   f"&limit=10000&adjustment=raw&feed=sip"); tok = None
            while True:
                req = urllib.request.Request(url + (f"&page_token={tok}" if tok else ""), headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec})
                j = json.loads(urllib.request.urlopen(req, timeout=60).read())
                for b in j.get("bars") or []:
                    t = pd.Timestamp(b["t"]).tz_convert(ET)
                    if t.strftime("%H:%M") == bar_start: out[t.date()] = b["c"]      # bar [t-1, t) closes at t
                tok = j.get("next_page_token")
                if not tok: break
    json.dump({k.isoformat(): v for k, v in out.items()}, open(f, "w")); print(f"SPY {t_hm}: {len(out)} days", flush=True)
    return out


def step2a(X):
    ds, p1550, pclose = days(); S = spx(); p52 = spy_1min_at("15:52"); p50r = spy_1min_at("15:50")   # both RAW (Alpaca)
    idx = pd.Index(ds); pc = pclose.reindex(idx); sp = S.reindex(idx); ratio = (sp / pc).shift(1)
    s50 = p1550.reindex(idx) * ratio                                    # adjusted bars x adjusted ratio (as in STEP 1)
    s52 = s50 * (pd.Series(p52).reindex(idx) / pd.Series(p50r).reindex(idx))   # raw/raw 15:50->15:52 change
    x = pd.Series({dt.date.fromisoformat(k): v for k, v in X.items()}).reindex(idx)
    D = pd.DataFrame({"x": x, "y": sp / s52 - 1, "y50": sp / s50 - 1, "early": s52 / s50 - 1}).dropna()
    print(f"diag: days {len(idx)} x {x.notna().sum()} sp {sp.notna().sum()} s50 {s50.notna().sum()} s52 {s52.notna().sum()} rows {len(D)}; "
          f"p52 sample {list(p52.items())[:2]} idx sample {list(idx[:2])}", flush=True)
    D = D[(np.abs(D.y50) < 0.03) & (np.abs(D.y) < 0.03)]
    dev, hold = D[D.index < dt.date(2024, 1, 1)], D[D.index >= dt.date(2024, 1, 1)]
    bd, td, rd = ols(dev.x.values, dev.y.values); bh, th, rh = ols(hold.x.values, hold.y.values); sgn = np.sign(bd)
    top = hold[np.abs(hold.x) >= np.abs(hold.x).quantile(0.8)]; dirn = np.sign(top.x) * sgn
    hit = (np.sign(top.y) == dirn).mean()
    left = (top.y * dirn).mean() * 710; early = (top.early * dirn).mean() * 710; full = (top.y50 * dirn).mean() * 710
    print(f"::notice::D7-2a dev  n={len(dev)} slope t {td:+.2f} R2 {rd:.4f}")
    print(f"::notice::D7-2a hold n={len(hold)} slope t {th:+.2f} (gate >= +2.0 in dev sign) R2 {rh:.4f}")
    print(f"::notice::D7-2a hold top-20% n={len(top)} hit after 15:52 {hit*100:.1f}% (gate >= 60%)")
    print(f"::notice::D7-2a top-20% move in predicted direction (XSP $ at 710): 15:50->close {full:+.3f}, done by 15:52 {early:+.3f}, left after 15:52 {left:+.3f}")
    ok = (np.sign(bh) == sgn) and abs(th) >= 2.0 and hit >= 0.60
    print(f"::notice::D7 STEP 2a: {'PASS -> pre-register 2b' if ok else 'FAIL -> signal is gone by the time we can act; D7 closed'}")


if __name__ == "__main__":
    mode = (sys.argv[1:] or ["estimate"])[0]
    if mode == "step2a":
        f = f"{CACHE}/X.json"
        if not os.path.exists(f): print("::error::no cached X -- will NOT re-buy; aborting"); sys.exit(1)
        step2a(json.load(open(f))); sys.exit(0)
    if mode == "run" and os.path.exists(f"{CACHE}/X.json"):
        est = 0.0; print(f"resuming from cache ({len(json.load(open(f'{CACHE}/X.json')))} days)", flush=True)
    else:
        est = estimate()
    if mode == "run":
        if est > MAX_COST:
            print(f"::error::estimate ${est:,.2f} > cap ${MAX_COST:,.0f} -- aborting (raise D7_MAX_COST to override)"); sys.exit(1)
        X = pull()
        if X is not None: test(X)
