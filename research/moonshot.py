"""
research/moonshot.py -- can an ex-ante rule find the stocks that double, and does a basket of its picks make money?
(Dec 30, 2026; Connor: "There has to be a way to find the moonshots." -> "Sure").

PRE-REGISTERED (written before any result):
  data      daily bars (split/dividend-adjusted) for listed AND delisted US stocks, 2016-2026 (research_data/daily,
            active + delisted files; delisted names keep their path to the last print). Insider open-market buys
            (research_data/insider_buys.parquet, by filing date).
  cohorts   month-end formation dates 2017-01 .. 2025-11 (12 months forward needed). Tradeable universe at formation:
            close >= $1, 20-day median dollar volume >= $500k, >= 252 days of history.
  label     "moonshot" = 12-month forward return >= +100% (to the last print if delisted inside the window).
            Rows whose path holds a single-day move > 10x or < -95% are dropped (ticker reuse / bad prints).
  features  (known at formation) returns 1m / 3m / 6m / 12m-skip-1m, distance to 52w high, 52w low multiple, 60d volatility,
            max daily return last 21d, volume surge (20d / 120d dollar volume), log price, log dollar volume,
            insider buys (count and $) in the prior 90 days by filing date.
  model     HistGradientBoostingClassifier, walk-forward by calendar year 2020..2025: train on cohorts whose 12-month
            window ENDED before the test year starts (no overlap), test on that year's cohorts.
  basket    each month the top 20 predicted names (equal weight), held 12 months (12 overlapping monthly sleeves).
            Costs 1.0% round trip. Compared with SPY and with the equal-weight universe over the same windows.
  pass      in BOTH 2020-22 and 2023-25 cohorts: basket 12-month return beats SPY by >= 5 points per year after
            costs, AND the moonshot hit rate is >= 3x the universe base rate. Otherwise it fails.
  also      the bottom 20 (predicted least likely) -- if the model is real it should be clearly worse.
Aggregates only.
"""
import glob, os, sys, time
import numpy as np, pandas as pd

RD = os.environ.get("RESEARCH_DATA", "/tmp/claude-0/rdata/rd")
T0 = time.time()
def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def load():
    parts = []
    for f in sorted(glob.glob(f"{RD}/daily/*.parquet")):
        d = pd.read_parquet(f, columns=["symbol", "date", "close", "high", "volume"])
        d["date"] = pd.to_datetime(d.date).dt.tz_localize(None).dt.normalize()
        parts.append(d)
    d = pd.concat(parts, ignore_index=True).drop_duplicates(["symbol", "date"], keep="last")
    say(f"{len(d):,} rows, {d.symbol.nunique():,} symbols")
    C = d.pivot(index="date", columns="symbol", values="close").astype("float32").sort_index()
    H = d.pivot(index="date", columns="symbol", values="high").astype("float32").reindex(C.index)
    DV = (d.close * d.volume).astype("float32"); d["dv"] = DV
    V = d.pivot(index="date", columns="symbol", values="dv").astype("float32").reindex(C.index)
    return C, H, V


def features(C, H, V):
    r = C.pct_change(fill_method=None)
    bad = (r > 10) | (r < -0.95)                      # ticker reuse / bad prints
    me = C.index.to_series().groupby(C.index.to_period("M")).max().values
    me = [m for m in me if pd.Timestamp("2017-01-01") <= m <= pd.Timestamp("2026-08-31")]
    hist = C.notna().cumsum()
    out = []
    ins = pd.read_parquet(f"{RD}/insider_buys.parquet", columns=["symbol", "filing_date", "value_usd"])
    ins["filing_date"] = pd.to_datetime(ins.filing_date)
    spy = C["SPY"] if "SPY" in C else None
    idx = {d: i for i, d in enumerate(C.index)}
    Cv = C.values; n = len(C.index)
    for m in me:
        i = idx[m]
        px = Cv[i]
        dv20 = np.nanmedian(V.values[max(0, i - 19): i + 1], axis=0)
        ok = (px >= 1) & (dv20 >= 5e5) & (hist.values[i] >= 252)
        cols = np.where(ok)[0]
        if not len(cols):
            continue
        j = min(n - 1, i + 252)
        if j - i < 63:                    # Dec 30: keep 2026 cohorts with >= 3 months forward (12m label NaN)
            continue
        seg = pd.DataFrame(Cv[i: j + 1, cols]).ffill().values   # last print carried (delisted -> last close)
        last = seg[-1]
        fwd = last / px[cols] - 1 if j - i >= 240 else np.full(len(cols), np.nan)
        fh = {h: (seg[h] / px[cols] - 1) if h < len(seg) else np.full(len(cols), np.nan) for h in (21, 63, 126)}
        badw = bad.values[i + 1: j + 1, cols].any(axis=0)
        def ret(a, b):
            return Cv[i - b, cols] / Cv[i - a, cols] - 1
        w = Cv[max(0, i - 251): i + 1, cols]; hh = H.values[max(0, i - 251): i + 1, cols]
        rr = r.values[max(0, i - 59): i + 1, cols]
        dv120 = np.nanmean(V.values[max(0, i - 119): i + 1, cols], axis=0)
        F = pd.DataFrame({
            "sym": C.columns[cols], "date": m, "fwd": fwd, "bad": badw, "fwd1": fh[21], "fwd3": fh[63], "fwd6": fh[126],
            "r1": px[cols] / Cv[i - 21, cols] - 1, "r3": px[cols] / Cv[i - 63, cols] - 1, "r6": px[cols] / Cv[i - 126, cols] - 1,
            "r12_1": Cv[i - 21, cols] / Cv[i - 251, cols] - 1,
            "hi52": px[cols] / np.nanmax(hh, axis=0), "lo52": px[cols] / np.nanmin(w, axis=0),
            "vol60": np.nanstd(rr, axis=0), "max21": np.nanmax(rr[-21:], axis=0),
            "vsurge": np.nanmean(V.values[i - 19: i + 1, cols], axis=0) / dv120,
            "lpx": np.log(px[cols]), "ldv": np.log(dv20[cols]),
        })
        lo = ins[(ins.filing_date > m - pd.Timedelta(days=90)) & (ins.filing_date <= m)].groupby("symbol").value_usd.agg(["count", "sum"])
        F["ins_n"] = F.sym.map(lo["count"]).fillna(0).values; F["ins_usd"] = np.log1p(F.sym.map(lo["sum"]).fillna(0).values)
        F["spy_fwd"] = (spy.iloc[j] / spy.iloc[i] - 1) if j - i >= 240 else np.nan
        for h, k in ((21, "spy1"), (63, "spy3"), (126, "spy6")):
            F[k] = (spy.iloc[i + h] / spy.iloc[i] - 1) if i + h < n else np.nan
        out.append(F)
    D = pd.concat(out, ignore_index=True)
    D = D[~D.bad & D.fwd3.notna()].replace([np.inf, -np.inf], np.nan)
    D["moon"] = (D.fwd >= 1.0).astype(float).where(D.fwd.notna())
    say(f"{len(D):,} stock-months, {D.date.nunique()} cohorts, base rate {D.moon.mean():.2%}")
    return D


FEATS = ["r1", "r3", "r6", "r12_1", "hi52", "lo52", "vol60", "max21", "vsurge", "lpx", "ldv", "ins_n", "ins_usd"]


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    C, H, V = load(); say("pivoted", C.shape)
    D = features(C, H, V)
    preds = []
    for Y in range(2020, 2026):
        tr = D[D.date + pd.DateOffset(months=12) < pd.Timestamp(f"{Y}-01-01")]
        te = D[D.date.dt.year == Y]
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                           l2_regularization=1.0, random_state=0)
        m.fit(tr[FEATS], tr.moon)
        te = te.assign(p=m.predict_proba(te[FEATS])[:, 1]); preds.append(te)
        say(f"{Y}: trained on {len(tr):,} rows ({tr.date.min():%Y-%m}..{tr.date.max():%Y-%m}), tested {len(te):,}")
    P = pd.concat(preds)
    from sklearn.metrics import roc_auc_score
    rows = []
    for d, g in P.groupby("date"):
        g = g.sort_values("p", ascending=False)
        top, bot = g.head(20), g.tail(20)
        rows.append(dict(date=d, top=top.fwd.mean() - 0.01, bot=bot.fwd.mean() - 0.01, uni=g.fwd.mean(), spy=g.spy_fwd.iloc[0],
                         top_hit=top.moon.mean(), uni_hit=g.moon.mean(), top_med=top.fwd.median(), top_dead=(top.fwd < -0.5).mean(),
                         auc=roc_auc_score(g.moon, g.p) if 0 < g.moon.sum() < len(g) else np.nan))
    R = pd.DataFrame(rows)
    ok = True
    for lab, sel in (("2020-22", R.date.dt.year <= 2022), ("2023-25", R.date.dt.year >= 2023)):
        z = R[sel]
        print(f"COHORTS {lab} ({len(z)} monthly cohorts): top-20 12m {z.top.mean()*100:+.1f}% (median stock {z.top_med.mean()*100:+.1f}%, "
              f"{z.top_dead.mean():.0%} of picks lost >50%) | bottom-20 {z.bot.mean()*100:+.1f}% | universe {z.uni.mean()*100:+.1f}% | SPY {z.spy.mean()*100:+.1f}% || "
              f"moonshot hit rate top-20 {z.top_hit.mean():.1%} vs base {z.uni_hit.mean():.1%} ({z.top_hit.mean() / z.uni_hit.mean():.1f}x); AUC {z.auc.mean():.3f}")
        ok &= (z.top.mean() - z.spy.mean() >= 0.05) and (z.top_hit.mean() >= 3 * z.uni_hit.mean())
    for y, z in R.groupby(R.date.dt.year):
        print(f"  {y}: top-20 {z.top.mean()*100:+.0f}% vs SPY {z.spy.mean()*100:+.0f}% | hit {z.top_hit.mean():.0%} vs {z.uni_hit.mean():.0%}")
    print(f"DECISION: {'PASSES' if ok else 'fails'} (beat SPY by >= 5 pts/yr after costs AND >= 3x the moonshot hit rate, both periods)")
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(D[FEATS], D.moon)
    from sklearn.inspection import permutation_importance
    s = D.sample(min(60000, len(D)), random_state=1)
    imp = permutation_importance(m, s[FEATS], s.moon, scoring="roc_auc", n_repeats=3, random_state=0)
    print("feature importance (AUC drop): " + ", ".join(f"{f} {v:.3f}" for f, v in sorted(zip(FEATS, imp.importances_mean), key=lambda x: -x[1])))
    say("done")


if __name__ == "__main__":
    main()
