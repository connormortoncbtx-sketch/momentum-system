"""
research/moonshot2.py -- moonshot round 2 (Dec 30, 2026; Connor: "we can do more testing ... pretty rudimentary").

FIX vs round 1: price-level inputs (the >= $1 universe filter and log price) now use RAW (unadjusted) prices. Round 1
used split-adjusted prices, which inflate the past price of stocks that LATER reverse-split -> look-ahead bias.
ETF-like products excluded (moonshot_robust.etf_like). Forward returns stay adjusted (what a holder actually earned).

PRE-REGISTERED PROTOCOL (2023-25 has been seen once, so it is now the FINAL exam, used once):
  DEV       walk-forward test years 2020, 2021, 2022 (train on cohorts whose label window ended before each year).
  designs   features  A = round-1 price/volume/insider set (raw price)
                      B = A + fundamentals (point-in-time by filing date: log market cap, cash / market cap,
                          liabilities / assets, revenue growth YoY, net income / assets, R&D / revenue,
                          1-year share-count growth = dilution)
                      C = A + filings (prior windows by filing date: 424B offerings 180d, S-1/S-3 registrations 365d,
                          SC 13D activist stakes 180d, 8-Ks 90d, PDUFA date mentioned within the next 180d) + SIC sector
                      D = A + B + C
            label     L12 = doubles within 12 months; L3 = top-decile 3-month return within its cohort
            -> 8 designs.
  selection the design with the best DEV compounded growth for the PRIMARY strategy: top 20, 3-month hold, 3% cost.
  FINAL     that one design only, test years 2023, 2024, 2025: passes if it beats SPY by >= 5 points a year compounded
            in DEV and in FINAL. Also reported: 6- and 12-month holds, hit rates, drawdowns.
"""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import moonshot as M
import moonshot_robust as MR
from sklearn.ensemble import HistGradientBoostingClassifier
RD = M.RD


def raw_px(D):
    w = pd.concat([pd.read_parquet(f, columns=["symbol", "first_date", "close", "raw_close"]) for f in sorted(glob.glob(f"{RD}/weekly_20*.parquet"))])
    w["first_date"] = pd.to_datetime(w.first_date); w["ratio"] = (w.close / w.raw_close).astype(float)
    w = w.dropna(subset=["ratio"]).sort_values("first_date")
    left = D[["sym", "date"]].reset_index().rename(columns={"sym": "symbol"}).sort_values("date")
    m = pd.merge_asof(left, w[["symbol", "first_date", "ratio"]], left_on="date", right_on="first_date", by="symbol", direction="backward")
    return m.set_index("index").ratio.reindex(D.index)


def ticker_cik():
    f = pd.concat([pd.read_parquet(p, columns=["cik", "tickers", "filing_date", "sic"]) for p in sorted(glob.glob(f"{RD}/sec/filings_20*.parquet")) + [f"{RD}/sec/filings_delisted.parquet"] if os.path.exists(p)])
    f = f.dropna(subset=["tickers"]).sort_values("filing_date")
    f["tickers"] = f.tickers.astype(str).str.split(",")
    f = f.explode("tickers"); f["tickers"] = f.tickers.str.strip().str.upper()
    last = f.groupby("tickers").last()
    return last.cik.to_dict(), (pd.to_numeric(last.sic, errors="coerce") // 100).to_dict()


def fundamentals(D, cik):
    need = {"CommonStockSharesOutstanding": 0, "CashAndCashEquivalentsAtCarryingValue": 0, "Assets": 0, "Liabilities": 0,
            "Revenues": 1, "RevenueFromContractWithCustomerExcludingAssessedTax": 1, "NetIncomeLoss": 1, "ResearchAndDevelopmentExpense": 1}
    F = pd.concat([pd.read_parquet(p, columns=["tag", "qtrs", "value", "cik", "period", "filed"]) for p in sorted(glob.glob(f"{RD}/sec/fundamentals_20*.parquet"))])
    F = F[F.tag.isin(need)]; F = F[[q == need[t] for t, q in zip(F.tag, F.qtrs)]]
    F["tag"] = F.tag.replace({"RevenueFromContractWithCustomerExcludingAssessedTax": "Revenues"})
    F["filed"] = pd.to_datetime(F.filed); F["period"] = pd.to_datetime(F.period); F["cik"] = F.cik.astype("int64")
    F = F.sort_values(["filed"]).drop_duplicates(["cik", "tag", "period"], keep="last")
    base = D[["sym", "date"]].copy(); base["cik"] = base.sym.map(cik)
    base = base.dropna(subset=["cik"]); base["cik"] = base.cik.astype("int64")
    left = base.reset_index().sort_values("date")
    out = pd.DataFrame(index=D.index)
    for tag in ("CommonStockSharesOutstanding", "CashAndCashEquivalentsAtCarryingValue", "Assets", "Liabilities", "Revenues", "NetIncomeLoss", "ResearchAndDevelopmentExpense"):
        r = F[F.tag == tag][["cik", "filed", "period", "value"]].sort_values("filed")
        m = pd.merge_asof(left, r, left_on="date", right_on="filed", by="cik", direction="backward", tolerance=pd.Timedelta(days=400))
        out[tag] = m.set_index("index").value.reindex(D.index)
        if tag in ("Revenues", "CommonStockSharesOutstanding"):     # value one year earlier (as known one year earlier)
            left2 = left.assign(date=left.date - pd.DateOffset(years=1)).sort_values("date")
            m2 = pd.merge_asof(left2, r, left_on="date", right_on="filed", by="cik", direction="backward", tolerance=pd.Timedelta(days=400))
            out[tag + "_1y"] = m2.set_index("index").value.reindex(D.index)
    return out


def filings_feats(D, cik):
    f = pd.concat([pd.read_parquet(p, columns=["cik", "form", "filing_date"]) for p in sorted(glob.glob(f"{RD}/sec/filings_20*.parquet")) + [f"{RD}/sec/filings_delisted.parquet"] if os.path.exists(p)])
    f["filing_date"] = pd.to_datetime(f.filing_date); f["cik"] = f.cik.astype("int64")
    kinds = {"off": (f.form.str.startswith("424B"), 180), "reg": (f.form.str.match(r"^S-(1|3)"), 365),
             "act": (f.form.str.startswith("SC 13D"), 180), "k8": (f.form == "8-K", 90)}
    base = D[["sym", "date"]].copy(); base["cik"] = base.sym.map(cik)
    out = pd.DataFrame(index=D.index)
    for k, (mask, days) in kinds.items():
        g = f[mask][["cik", "filing_date"]].sort_values("filing_date")
        g["n"] = g.groupby("cik").cumcount() + 1
        idx = base.dropna(subset=["cik"]).astype({"cik": "int64"}).reset_index().sort_values("date")
        a = pd.merge_asof(idx, g, left_on="date", right_on="filing_date", by="cik").set_index("index").n.fillna(0)
        b = pd.merge_asof(idx.assign(date=idx.date - pd.Timedelta(days=days)).sort_values("date"), g, left_on="date", right_on="filing_date", by="cik").set_index("index").n.fillna(0)
        out[k] = (a - b).reindex(D.index).fillna(0)
    p = pd.read_parquet(f"{RD}/biotech/pdufa_mentions.parquet", columns=["cik", "filed", "pdufa_date"])
    p["filed"] = pd.to_datetime(p.filed, errors="coerce"); p["pdufa_date"] = pd.to_datetime(p.pdufa_date, errors="coerce"); p = p.dropna()
    p["cik"] = p.cik.astype("int64")
    pd_by = p.groupby("cik")
    def has_pdufa(row):
        c = row.cik
        if pd.isna(c) or int(c) not in pd_by.groups:
            return 0
        q = pd_by.get_group(int(c))
        return int(((q.filed <= row.date) & (q.pdufa_date > row.date) & (q.pdufa_date <= row.date + pd.Timedelta(days=180))).any())
    sub = base[base.cik.isin(set(p.cik))]
    out["pdufa"] = 0
    if len(sub):
        out.loc[sub.index, "pdufa"] = sub.apply(has_pdufa, axis=1).values
    return out


def compounded(top, dates, h, cost, years):
    col = {3: ("fwd3", "spy3"), 6: ("fwd6", "spy6"), 12: ("fwd", "spy_fwd")}[h]
    pdd = top.groupby("date").agg(r=(col[0], "mean"), spy=(col[1], "first"))
    ds = [d for d in dates if pd.Timestamp(d).year in years]
    g, s, dd = [], [], 0.0
    for o in range(h):
        reb = [d for d in ds[o::h] if d in pdd.index]
        if not reb:
            continue
        rr = pdd.loc[reb].r.values - cost; sp = pdd.loc[reb].spy.values; yrs = len(reb) * h / 12
        g.append(np.prod(1 + rr) ** (1 / yrs) - 1); s.append(np.prod(1 + sp) ** (1 / yrs) - 1)
        nav = np.cumprod(1 + rr); dd = min(dd, (nav / np.maximum.accumulate(nav) - 1).min())
    return np.mean(g), np.mean(s), dd


def run(D, feats, label, years, cat=None):
    preds = []
    for Y in years:
        tr = D[D.date + pd.DateOffset(months=12) < pd.Timestamp(f"{Y}-01-01")]; te = D[D.date.dt.year == Y]
        tr = tr[tr[label].notna()]
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
                                           random_state=0, categorical_features=[feats.index(c) for c in (cat or []) if c in feats] or None)
        m.fit(tr[feats], tr[label]); preds.append(te.assign(p=m.predict_proba(te[feats])[:, 1]))
    return pd.concat(preds)


def build():
    C, H, V = M.load(); D = M.features(C, H, V)
    D = D[~D.sym.isin(MR.etf_like())].copy()
    ratio = raw_px(D); D["rawpx"] = np.exp(D.lpx) / ratio
    D = D[(D.rawpx >= 1) & D.rawpx.notna()].copy(); D["lpx"] = np.log(D.rawpx)
    print(f"universe after ETF removal and RAW-price >= $1: {len(D):,} stock-months; base rate {D.moon.mean():.2%}")
    D["L3"] = (D.groupby("date").fwd3.rank(pct=True) >= 0.9).astype(float); D["L12"] = D.moon
    cik, sic = ticker_cik(); D["sic2"] = D.sym.map(sic).fillna(-1).clip(-1, 99).astype(int) + 1
    Fu = fundamentals(D, cik); px = D.rawpx
    D["lmcap"] = np.log(px * Fu.CommonStockSharesOutstanding)
    D["cash_mc"] = Fu.CashAndCashEquivalentsAtCarryingValue / (px * Fu.CommonStockSharesOutstanding)
    D["lev"] = Fu.Liabilities / Fu.Assets; D["rev_g"] = Fu.Revenues / Fu.Revenues_1y - 1
    D["roa"] = Fu.NetIncomeLoss / Fu.Assets; D["rd_rev"] = Fu.ResearchAndDevelopmentExpense / Fu.Revenues
    D["dil"] = Fu.CommonStockSharesOutstanding / Fu.CommonStockSharesOutstanding_1y - 1
    for c in ("lmcap", "cash_mc", "lev", "rev_g", "roa", "rd_rev", "dil"):
        D[c] = D[c].replace([np.inf, -np.inf], np.nan).clip(D[c].quantile(0.005), D[c].quantile(0.995))
    print(f"fundamentals coverage: market cap {D.lmcap.notna().mean():.0%}, revenue growth {D.rev_g.notna().mean():.0%}")
    Fi = filings_feats(D, cik); D = D.join(Fi)
    print(f"filings: offerings>0 {(D.off > 0).mean():.0%}, 13D>0 {(D.act > 0).mean():.0%}, PDUFA ahead {D.pdufa.mean():.1%}")
    A = M.FEATS; B = A + ["lmcap", "cash_mc", "lev", "rev_g", "roa", "rd_rev", "dil"]; Cc = A + ["off", "reg", "act", "k8", "pdufa", "sic2"]
    designs = {"A": A, "B": B, "C": Cc, "D": B + ["off", "reg", "act", "k8", "pdufa", "sic2"]}
    return D, designs


def main():
    D, designs = build()
    dates = sorted(D.date.unique()); best = None
    print("DEV 2020-22 (top 20, compounded per year after 3% cost; SPY in brackets):")
    for dn, feats in designs.items():
        for lab in ("L12", "L3"):
            P = run(D, feats, lab, (2020, 2021, 2022), cat=["sic2"])
            top = P.sort_values("p", ascending=False).groupby("date").head(20)
            r3 = compounded(top, dates, 3, 0.03, (2020, 2021, 2022)); r6 = compounded(top, dates, 6, 0.03, (2020, 2021, 2022))
            r12 = compounded(top, dates, 12, 0.03, (2020, 2021, 2022)); hit = top.moon.mean()
            print(f"  {dn}/{lab}: 3m hold {r3[0]*100:+6.1f}% (SPY {r3[1]*100:+.1f}%, DD {r3[2]*100:.0f}%) | 6m {r6[0]*100:+6.1f}% | 12m {r12[0]*100:+6.1f}% | doubling hit rate {hit:.1%}")
            if best is None or r3[0] > best[0]:
                best = (r3[0], dn, lab, r3)
    _, dn, lab, r3dev = best
    print(f"SELECTED on DEV: design {dn}, label {lab} -> FINAL exam 2023-25 (run once):")
    P = run(D, designs[dn], lab, (2023, 2024, 2025), cat=["sic2"])
    top = P.sort_values("p", ascending=False).groupby("date").head(20)
    for h in (3, 6, 12):
        r = compounded(top, dates, h, 0.03, (2023, 2024, 2025))
        print(f"  FINAL hold {h:2d}m: {r[0]*100:+6.1f}% a year (SPY {r[1]*100:+.1f}%), DD {r[2]*100:.0f}%")
    rf = compounded(top, dates, 3, 0.03, (2023, 2024, 2025))
    print(f"  doubling hit rate {top.moon.mean():.1%} vs base {P.moon.mean():.1%}")
    ok = (r3dev[0] - r3dev[1] >= 0.05) and (rf[0] - rf[1] >= 0.05)
    print(f"DECISION (selected design, top 20, 3-month hold, 3% cost, DEV and FINAL vs SPY +5 pts): {'PASSES' if ok else 'fails'}")


if __name__ == "__main__":
    main()
