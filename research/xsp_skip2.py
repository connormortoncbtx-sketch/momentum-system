"""
research/xsp_skip2.py -- three reason-based skip signals for the live XSP 1pm condor (Dec 22, 2026; Connor: "prune the
bad days ... think outside the box"). Data, settlement, fills, fees, periods as xsp_search.py / xsp_ideas.py.

PRE-REGISTERED (written before any result). Measured at 14:00 ET on days the live rule trades (range < 1.4):
  RICH_TODAY = straddle / spot  vs  today's SPY 5-min realised vol scaled to the 2 hours left (x 0.8 = expected |move|)
               -> skip when LOW (premium cheap vs how the day is actually moving)
  RICH_PAST  = straddle / spot  vs  the mean |14:00 -> close| SPY move over the previous 20 days -> skip when LOW
  SKEW       = (put mid - call mid) at the live short strikes, / straddle -> skip when HIGH (fear)
  threshold  each signal's 25th (RICH) / 75th (SKEW) percentile on DEV (2024-01..2025-06) only.
  pass       growth at the 15% stake beats the live rule in BOTH holdouts (A 2025-07..2026-10, B 2019-23), AND the
             skipped trades average below the kept ones in DEV. 3 signals = 3 more trials (condor total ~16).
  Also: losers caught per winner skipped (must be > 1/2.4 for pruning to pay at a 15% stake).
Aggregates only.
"""
import os, sys
import numpy as np, pandas as pd
RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
T14, T15 = 14 * 3600000, 15 * 3600000
SLOT15 = False
FOMC = set(pd.to_datetime("""2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-03-03 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09""".split()))
def main():
    X = pd.read_parquet(f"{RAW}/xsp_1m.parquet"); X["d"] = pd.to_datetime(X.d)
    for f in ("xsp_db.parquet", "xsp_db15.parquet"):
        if os.path.exists(f"{RAW}/{f}"):
            Z = pd.read_parquet(f"{RAW}/{f}"); Z["d"] = pd.to_datetime(Z.d)
            have = set(zip(X.d, X.ms))                      # Dec 21 fix: skip only (day, minute) books already present
            X = pd.concat([X, Z[[(d, m) not in have for d, m in zip(Z.d, Z.ms)]]], ignore_index=True)
    X = X.drop_duplicates(["d", "ms", "strike", "right"])
    if SLOT15:
        X = X.assign(ms=np.where(X.ms == T15, T14, np.where(X.ms == T14, -1, X.ms)))   # score the 15:00 book as "entry"
    X = X[X.ms.isin([T14, T15]) & (X.ask > 0) & (X.ask >= X.bid) & (X.bid >= 0)]
    cov = X[X.ms == T14].groupby(X.d.dt.year).d.nunique()
    print("::notice::entry-book days by year: " + ", ".join(f"{y}: {n}" for y, n in cov.items()))
    sb = pd.read_parquet(f"{RD}/results/spy_15m_raw_2016.parquet"); sb["d"] = pd.to_datetime(sb.ts.dt.date); sb["tm"] = sb.ts.dt.strftime("%H:%M")
    spy_cl = sb.groupby("d").close.last(); spy14 = sb[sb.tm == "14:00"].set_index("d").open; spy15 = sb[sb.tm == "15:00"].set_index("d").open
    f5 = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    f5["ts"] = pd.to_datetime(f5.ts); f5["d"] = f5.ts.dt.normalize(); f5["tm"] = f5.ts.dt.strftime("%H:%M")
    f5 = f5[(f5.tm >= "09:30") & (f5.tm < "16:00")]
    gg = f5.groupby("d"); DD = pd.DataFrame({"o": gg.open.first(), "h": gg.high.max(), "l": gg.low.min()})
    rng20 = ((DD.h - DD.l) / DD.o).shift(1).rolling(20, min_periods=15).mean()
    pr = f5[f5.tm < ("15:00" if SLOT15 else "14:00")].groupby("d"); rr = (pr.high.max() - pr.low.min()) / DD.o / rng20


    recs = []
    for d, dq in X.groupby("d"):
        if not rr.get(d, np.nan) < (99 if os.environ.get("MODE") in ("chooser", "fomc15") else 1.4):
            continue
        B = {(int(t), round(float(k), 3), r): (b, a) for t, k, r, b, a in zip(dq.ms, dq.strike, dq.right, dq.bid, dq.ask)}
        def spot(t):
            ks = sorted({k for (tt, k, r) in B if tt == t and (t, k, "C") in B and (t, k, "P") in B})
            par = [(k, k + sum(B[(t, k, "C")]) / 2 - sum(B[(t, k, "P")]) / 2) for k in ks]
            return min(par, key=lambda x: abs(x[0] - x[1]))[1] if par else None
        S = spot(T14)
        if S is None or d not in spy_cl.index:
            continue
        a = float(round(S))
        if (T14, a, "C") not in B or (T14, a, "P") not in B:
            continue
        M = sum(B[(T14, a, "C")]) / 2 + sum(B[(T14, a, "P")]) / 2
        p15 = spot(T15)
        if p15 is not None and d in spy15.index:
            settle = float(spy_cl[d]) * p15 / float(spy15[d])
        elif d in spy14.index:
            settle = float(spy_cl[d]) * S / float(spy14[d])
        else:
            continue
        q = lambda k, r: B.get((T14, float(k), r))
        def score(legs, w, hi):
            qq = [q(k, r) for k, r, _ in legs]
            if any(x is None for x in qq):
                return None
            mid = sum(-s * sum(x) / 2 for x, (_, _, s) in zip(qq, legs))
            if not (0.05 <= mid <= hi) or any(x[0] <= 0 for x, (_, _, s) in zip(qq, legs) if s < 0):
                return None
            cr = mid - 0.01
            pay = sum(-s * (max(settle - k, 0) if r == "C" else max(k - settle, 0)) for k, r, s in legs)
            return max((cr - pay) / (w - cr), -1) - 2.21 / (100 * (w - cr))
        ps, cs = round(S - 0.5 * M), round(S + 0.5 * M)
        live = score([(ps, "P", -1), (ps - 2, "P", 1), (cs, "C", -1), (cs + 2, "C", 1)], 2, 1.2)
        if live is None or q(ps, "P") is None or q(cs, "C") is None:
            continue
        x5 = f5[(f5.d == d) & (f5.tm < "14:00")].close.values
        if len(x5) < 20:
            continue
        rv = np.std(np.diff(np.log(x5))) * np.sqrt(24)
        skew = (sum(q(ps, "P")) / 2 - sum(q(cs, "C")) / 2) / M
        lq = [q(ps, "P"), q(ps - 2, "P"), q(cs, "C"), q(cs + 2, "C")]
        cr0 = (sum(lq[0]) / 2 - sum(lq[1]) / 2 + sum(lq[2]) / 2 - sum(lq[3]) / 2 - 0.01) if all(x is not None for x in lq) else np.nan
        f15 = None
        if os.environ.get("MODE") == "fomc15" and p15 is not None:
            q15 = lambda k, r: B.get((T15, float(k), r))
            a15 = float(round(p15))
            if (T15, a15, "C") in B and (T15, a15, "P") in B:
                M15 = sum(B[(T15, a15, "C")]) / 2 + sum(B[(T15, a15, "P")]) / 2
                p_, c_ = round(p15 - M15), round(p15 + M15)
                legs = [(p_, "P", -1), (p_ - 3, "P", 1), (c_, "C", -1), (c_ + 3, "C", 1)]
                qq = [q15(k, r) for k, r, _ in legs]
                if c_ > p_ and all(x is not None for x in qq):
                    mid_ = sum(-sd * sum(x) / 2 for x, (_, _, sd) in zip(qq, legs))
                    if 0.05 <= mid_ <= 1.8:
                        cr15 = mid_ - 0.01
                        pay15 = sum(-sd * (max(settle - k, 0) if r == "C" else max(k - settle, 0)) for k, r, sd in legs)
                        f15 = max((cr15 - pay15) / (3 - cr15), -1) - 2.21 / (100 * (3 - cr15))
        cands = []
        if os.environ.get("MODE") == "chooser":
            for kp in (0.25, 0.5, 0.75, 1.0, 1.25):
                for kc in (0.25, 0.5, 0.75, 1.0, 1.25):
                    for w in (1, 2, 3):
                        p_, c_ = round(S - kp * M), round(S + kc * M)
                        legs = [(p_, "P", -1), (p_ - w, "P", 1), (c_, "C", -1), (c_ + w, "C", 1)]
                        qq = [q(k, r) for k, r, _ in legs]
                        if c_ <= p_ or any(x is None for x in qq) or any(x[0] <= 0 for x, (_, _, sd) in zip(qq, legs) if sd < 0):
                            continue
                        mid_ = sum(-sd * sum(x) / 2 for x, (_, _, sd) in zip(qq, legs))
                        if not 0.05 <= mid_ <= 0.6 * w:
                            continue
                        cands.append((kp, kc, w, p_, c_, mid_ - 0.01))
        recs.append(dict(d=d, ps=ps, cs=cs, settle=settle, cr=cr0, live=live, S=S, M=M, rr=rr.get(d, np.nan), cands=cands, f15=f15, imp=M / S, rich_today=(M / S) / (0.8 * rv) if rv > 0 else np.nan, skew=skew))
    R = pd.DataFrame(recs)
    aft = (spy_cl / spy14 - 1).abs().dropna(); past = aft.shift(1).rolling(20, min_periods=15).mean()
    R["rich_past"] = R.imp / R.d.map(past)
    R["per"] = np.where(R.d < "2024-01-01", "B", np.where(R.d < "2025-07-01", "DEV", "A"))
    print(f"::notice::{len(R)} live-rule trades scored ({R.d.min():%Y-%m-%d}..{R.d.max():%Y-%m-%d})")
    def g(x, f=0.15):
        x = x.dropna(); yrs = max((x.index.max() - x.index.min()).days / 365.25, 0.1)
        return np.expm1(np.log1p(f * x.clip(lower=-1)).sum() / yrs)
    dev = R[R.per == "DEV"]
    if os.environ.get("MODE") == "leg":
        import sys as _s; _s.path.insert(0, os.path.dirname(__file__)); import legging as LG
        LG.run(R); return
    if os.environ.get("MODE") == "bonds":
        # Dec 30 PRE-REGISTERED (idea #4): cross-market stress. TLT (long Treasuries) and UUP (dollar) 5-min bars from
        # Alpaca (free). Stress = either ETF's 9:30-14:00 high-low range >= 1.5x its own prior 20-day mean daily range.
        # PASS if skipping stress days (on top of the live rule) lowers the skipped days' mean below the kept days' AND
        # raises growth at 15% in BOTH 2019-23 and 2024-26.
        import json as _j, urllib.request as _u, urllib.parse as _p
        k_, s_ = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
        def bars(sym):
            rows, tok = [], None
            while True:
                q_ = dict(symbols=sym, timeframe="5Min", start="2019-07-01", end="2026-10-31", feed="sip", adjustment="raw", limit=10000)
                if tok:
                    q_["page_token"] = tok
                js = _j.load(_u.urlopen(_u.Request("https://data.alpaca.markets/v2/stocks/bars?" + _p.urlencode(q_), headers={"APCA-API-KEY-ID": k_, "APCA-API-SECRET-KEY": s_}), timeout=60))
                rows += js.get("bars", {}).get(sym, []); tok = js.get("next_page_token")
                if not tok:
                    break
            b = pd.DataFrame(rows); b["ts"] = pd.to_datetime(b.t).dt.tz_convert("America/New_York").dt.tz_localize(None)
            b["d"] = b.ts.dt.normalize(); b["tm"] = b.ts.dt.strftime("%H:%M"); b = b[(b.tm >= "09:30") & (b.tm < "16:00")]
            day = b.groupby("d").agg(h=("h", "max"), l=("l", "min"), o=("o", "first"))
            rng20 = ((day.h - day.l) / day.o).shift(1).rolling(20, min_periods=15).mean()
            pre = b[b.tm < "14:00"].groupby("d"); return (pre.h.max() - pre.l.min()) / day.o / rng20
        tl, uu = bars("TLT"), bars("UUP")
        z = R.set_index("d"); z["tlt"] = z.index.map(tl); z["uup"] = z.index.map(uu)
        z = z.dropna(subset=["tlt", "uup", "live"]); z["stress"] = (z.tlt >= 1.5) | (z.uup >= 1.5)
        def gr(x):
            yrs = max((x.index.max() - x.index.min()).days / 365.25, 0.1); return np.expm1(np.log1p(0.15 * x.clip(lower=-1)).sum() / yrs)
        ok = True
        print(f"::notice::BONDS corr with |trade result| -- TLT range ratio {z.tlt.corr(z.live.abs()):+.2f}, UUP {z.uup.corr(z.live.abs()):+.2f}")
        for lab, sel in (("2019-23", z.index.year <= 2023), ("2024-26", z.index.year >= 2024)):
            zz = z[sel]; a, b = zz[zz.stress].live, zz[~zz.stress].live
            print(f"::notice::BONDS {lab}: stress days {zz.stress.mean():.0%} -> {a.mean()*100:+.1f}%/trade (n {len(a)}) vs other {b.mean()*100:+.1f}% | growth {gr(zz.live)*100:+.0f}% -> skip stress {gr(b)*100:+.0f}%/yr")
            ok &= a.mean() < b.mean() and gr(b) > gr(zz.live)
        print(f"::notice::BONDS DECISION: {'PASSES' if ok else 'fails'}")
        return
    if os.environ.get("MODE") == "fomc15":
        # Dec 30 PRE-REGISTERED (idea #2): on Fed DECISION days (statement 14:00 ET) sell at 15:00 ET instead of skipping --
        # after the statement shock and the vol crush. Condor = the MODE=15 search pick (shorts 1.0 straddle out, $3 wings),
        # no range skip, mid - 0.01, fees. PASS if Fed-day 15:00 trades average >= +3%/trade in BOTH 2019-23 and 2024-26.
        # Also reported: the same 15:00 trade on non-Fed days (context) and the live 14:00 trade on Fed days (what the skip avoids).
        z = R.set_index("d"); z["fomc"] = z.index.isin(FOMC)
        ok = True
        for lab, sel in (("2019-23", z.index.year <= 2023), ("2024-26", z.index.year >= 2024)):
            zz = z[sel]; f = zz[zz.fomc].f15.dropna(); o = zz[~zz.fomc].f15.dropna(); l14 = zz[zz.fomc].live.dropna()
            print(f"::notice::FOMC15 {lab}: Fed-day 15:00 condor {f.mean()*100:+.1f}%/trade (n {len(f)}, win {(f > 0).mean():.0%}) | same trade other days {o.mean()*100:+.1f}% (n {len(o)}) | "
                  f"the 14:00 live trade on Fed days (skipped live) {l14.mean()*100:+.1f}% (n {len(l14)})")
            ok &= len(f) >= 10 and f.mean() >= 0.03
        print(f"::notice::FOMC15 DECISION: {'PASSES' if ok else 'fails'}")
        return
    if os.environ.get("MODE") == "earn":
        # Dec 30 PRE-REGISTERED (Connor: "Let's get started"; idea #1): megacap after-close earnings afternoons.
        # Days = a megacap (AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO) files its results after 16:00 ET that day.
        # Mechanism check: straddle / spot on those days vs the median of the prior 20 trading days (richer premium?).
        # LEAN-IN passes if the live rule's mean result on earnings afternoons beats other days in BOTH 2019-23 and
        # 2024-26, AND sizing those days at 20% (others 15%) raises growth in both periods.
        e = pd.read_parquet(f"{RD}/earnings_events.parquet", columns=["symbol", "accepted_et"])
        e["accepted_et"] = pd.to_datetime(e.accepted_et)
        mega = e[e.symbol.isin(["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO"]) & (e.accepted_et.dt.hour >= 16)]
        days = set(pd.to_datetime(mega.accepted_et.dt.date))
        z = R.set_index("d").sort_index(); z["earn"] = z.index.isin(days)
        z["rich"] = z.imp / z.imp.rolling(20, min_periods=10).median().shift(1)
        def gr(x):
            x = pd.Series(x, index=z.index[:len(x)]) if not isinstance(x, pd.Series) else x
            x = x.dropna(); yrs = max((x.index.max() - x.index.min()).days / 365.25, 0.1)
            return np.expm1(np.log1p(x.clip(lower=-1)).sum() / yrs)
        ok = True
        for lab, sel in (("2019-23", z.index.year <= 2023), ("2024-26", z.index.year >= 2024)):
            zz = z[sel]; a, b = zz[zz.earn].live, zz[~zz.earn].live
            t = (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)) if len(a) > 2 else float("nan")
            base = gr(0.15 * zz.live); lean = gr(pd.Series(np.where(zz.earn, 0.20, 0.15), index=zz.index) * zz.live)
            print(f"::notice::EARN {lab}: earnings afternoons {a.mean()*100:+.1f}%/trade (n {len(a)}, win {(a > 0).mean():.0%}) vs other days {b.mean()*100:+.1f}% (t {t:.1f}) | "
                  f"premium vs prior 20-day median: {zz[zz.earn].rich.median():.2f}x vs {zz[~zz.earn].rich.median():.2f}x | growth 15% flat {base*100:+.0f}%/yr -> lean-in {lean*100:+.0f}%/yr")
            ok &= a.mean() > b.mean() and lean > base
        print(f"::notice::EARN DECISION: {'PASSES' if ok else 'fails'}")
        return
    if os.environ.get("MODE") == "chooser":
        import sys as _s; _s.path.insert(0, os.path.dirname(__file__)); import chooser as CH
        CH.run(R); return
    if os.environ.get("MODE") == "late":
        import sys as _s; _s.path.insert(0, os.path.dirname(__file__)); import pin_test as PT, late_exit as LE
        G = PT.signals(pd.read_parquet(f"{RAW}/idx_spxw_1400.parquet"), pd.read_parquet(f"{RAW}/oi_spxw.parquet")).set_index("d")
        z = R.set_index("d").join(G.net_gex, how="inner"); z = z[(z.net_gex >= -0.114) & z.live.notna() & z.cr.notna()]
        LE.run(z); return
    if os.environ.get("MODE") in ("gex", "gexgreeks"):      # Dec 22 diagnostic: the LIVE gamma rule (from SPXW OI) applied to the XSP trades
        import sys as _s; _s.path.insert(0, os.path.dirname(__file__)); import pin_test as PT
        Qs = pd.read_parquet(f"{RAW}/idx_spxw_1400.parquet"); OI = pd.read_parquet(f"{RAW}/oi_spxw.parquet")
        G = PT.signals(Qs, OI).set_index("d")
        z = R.set_index("d").join(G[["net_gex", "charm", "vanna"]], how="inner")
        if os.environ.get("MODE") == "gexgreeks":
            PT.greeks(z.rename(columns={"live": "r"}), "XSP", G=G); return
        def gr(x):
            x = x.dropna(); yrs = max((x.index.max() - x.index.min()).days / 365.25, 0.1)
            return np.expm1(np.log1p(0.15 * x.clip(lower=-1)).sum() / yrs)
        for lab, sel in (("2023-24", z.index < "2025-01-01"), ("2025-26", z.index >= "2025-01-01"), ("all", z.index > "2000-01-01")):
            zz = z[sel]; k = zz.live[zz.net_gex >= -0.114]
            print(f"::notice::XSP+GEX {lab}: {len(zz)} trades -> kept {len(k)} ({len(k)/len(zz):.0%}), win {(zz.live > 0).mean():.0%} -> {(k > 0).mean():.0%}, "
                  f"{zz.live.mean()*100:+.1f}% -> {k.mean()*100:+.1f}%/trade, growth {gr(zz.live)*100:+.0f}% -> {gr(k)*100:+.0f}%/yr ({zz.index.min():%Y-%m}..{zz.index.max():%Y-%m})")
        # Dec 22 (Connor: "do we need to re-examine the ideal stake"): stake curve on the kept trades
        for lab, sel in (("2023-24", z.index < "2025-01-01"), ("2025-26", z.index >= "2025-01-01"), ("all", z.index > "2000-01-01")):
            k = z[sel].live[z[sel].net_gex >= -0.114].dropna(); yrs = max((k.index.max() - k.index.min()).days / 365.25, 0.1)
            grid = np.arange(0.01, 0.61, 0.01); kel = grid[int(np.argmax([np.log1p(f * k.clip(lower=-1)).sum() for f in grid]))]
            line = []
            for f in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
                eq = (1 + f * k.clip(lower=-1)).cumprod(); dd = (eq / eq.cummax() - 1).min()
                worst = eq.rolling(20).apply(lambda w: w[-1] / w[0] - 1, raw=True).min()
                line.append(f"{int(f*100)}%: {(eq.iloc[-1] ** (1 / yrs) - 1) * 100:+.0f}%/yr, DD {dd*100:.0f}%, worst 20 trades {worst*100:.0f}%")
            print(f"::notice::STAKE {lab} ({len(k)} kept trades): Kelly-optimal {kel*100:.0f}% | " + " | ".join(line))
        # Dec 22 (Connor: "Where are the biggest drops"): drawdown episodes at the 15% stake, kept trades
        k = z.live[z.net_gex >= -0.114].dropna().sort_index(); eq = (1 + 0.15 * k.clip(lower=-1)).cumprod()
        pk = eq.cummax(); dd = eq / pk - 1; eps = []; i = 0; idx = list(eq.index)
        while i < len(idx):
            if dd.iloc[i] < 0:
                j = i
                while j < len(idx) and dd.iloc[j] < 0:
                    j += 1
                seg = dd.iloc[i:j]; tr = seg.idxmin()
                peak = idx[i - 1] if i > 0 else idx[0]
                n_l = int((k.loc[peak:tr] < 0).sum()); n = len(k.loc[peak:tr]) - 1
                eps.append((seg.min(), peak, tr, idx[j] if j < len(idx) else None, n, n_l))
                i = j
            else:
                i += 1
        for d_, pk_, tr_, rc_, n, nl in sorted(eps)[:6]:
            print(f"::notice::DROP {d_*100:.0f}%: peak {pk_:%Y-%m-%d} -> bottom {tr_:%Y-%m-%d} ({n} trades, {nl} losers), "
                  f"recovered {rc_:%Y-%m-%d}" if rc_ is not None else f"::notice::DROP {d_*100:.0f}%: peak {pk_:%Y-%m-%d} -> bottom {tr_:%Y-%m-%d} ({n} trades, {nl} losers), not yet recovered")
        if os.environ.get("MODE") == "gex" and os.environ.get("LIMIT") == "stake":
            # Dec 22 (Connor: "what is the actual correct stake, for the long term"). Gamma-kept XSP trades 2023-26.
            # Edge uncertainty: scale the mean edge to a fraction h of the backtest (shape of wins/losses kept), h in
            # {0.25, 0.5, 0.75, 1.0}; weights 0.25 / 0.35 / 0.25 / 0.15 (backtests usually overstate; live so far is tiny).
            k = z[z.net_gex >= -0.114].live.dropna().clip(lower=-1); mu = k.mean(); sd = k.std(); n = len(k)
            yrs = (k.index.max() - k.index.min()).days / 365.25; per = n / yrs
            print(f"::notice::STAKE2 {n} trades, mean {mu*100:+.2f}%/trade, sd {sd*100:.0f}%, 95% range of the true mean {(mu - 1.96*sd/np.sqrt(n))*100:+.1f}% to {(mu + 1.96*sd/np.sqrt(n))*100:+.1f}%, ~{per:.0f} trades/yr")
            H = {0.25: 0.25, 0.5: 0.35, 0.75: 0.25, 1.0: 0.15}; F = np.arange(0.01, 0.41, 0.01); G = {}
            for h in H:
                x = (k - (1 - h) * mu).values
                G[h] = np.array([np.log1p(f * x).mean() * per for f in F])
                best = F[int(np.argmax(G[h]))]
                print(f"::notice::STAKE2 if the real edge is {int(h*100)}% of the backtest ({h*mu*100:+.1f}%/trade): best stake {best*100:.0f}% -> "
                      + ", ".join(f"{int(f*100)}%: {np.expm1(G[h][int(round(f*100))-1])*100:+.0f}%/yr" for f in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)))
            avg = sum(H[h] * G[h] for h in H); fb = F[int(np.argmax(avg))]
            print(f"::notice::STAKE2 weighted across those cases: best stake {fb*100:.0f}% -> " + ", ".join(f"{int(f*100)}%: {np.expm1(avg[int(round(f*100))-1])*100:+.0f}%/yr" for f in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)))
            print("::notice::STAKE2 growth lost vs the best stake for that case (log points/yr): " + " | ".join(
                f"{int(f*100)}%: " + " ".join(f"h{int(h*100)} {G[h].max() - G[h][int(round(f*100))-1]:.2f}" for h in H) for f in (0.10, 0.12, 0.15, 0.20, 0.25)))
            return
        if os.environ.get("MODE") == "gex" and os.environ.get("LIMIT") == "dd30":
            # Dec 22 (Connor: what caused the ~90% drawdown at a 30% stake, and how likely again?)
            k = z[z.net_gex >= -0.114].copy(); k = k[k.live.notna()].sort_index()
            for f in (0.15, 0.20, 0.30):
                eq = (1 + f * k.live.clip(lower=-1)).cumprod(); dd = eq / eq.cummax() - 1; tr = dd.idxmin(); pk = eq.loc[:tr].idxmax()
                print(f"::notice::DD30 stake {int(f*100)}%: worst {dd.min()*100:.0f}% peak {pk:%Y-%m-%d} -> bottom {tr:%Y-%m-%d}")
            eq = (1 + 0.30 * k.live.clip(lower=-1)).cumprod(); dd = eq / eq.cummax() - 1; tr = dd.idxmin(); pk = eq.loc[:tr].idxmax()
            w = k.loc[pk:tr].iloc[1:]; rest = k.drop(w.index)
            full = lambda x: (x <= -0.95).mean()
            print(f"::notice::DD30 window {len(w)} trades: win {(w.live > 0).mean():.0%} (rest {(rest.live > 0).mean():.0%}), avg {w.live.mean()*100:+.1f}% (rest {rest.live.mean()*100:+.1f}%), "
                  f"full losses {full(w.live):.0%} (rest {full(rest.live):.0%}), straddle/spot {w.imp.mean()*100:.2f}% (rest {rest.imp.mean()*100:.2f}%), "
                  f"premium vs today's movement {w.rich_today.median():.2f} (rest {rest.rich_today.median():.2f}), dealer gamma {w.net_gex.median():+.2f} (rest {rest.net_gex.median():+.2f})")
            print("::notice::DD30 sequence: " + " ".join(f"{d:%m/%d}:{r*100:+.0f}" for d, r in w.live.items()))
            rng = np.random.default_rng(7); r = k.live.clip(lower=-1).values; n = len(r); yrs = (k.index.max() - k.index.min()).days / 365.25; per_yr = int(round(n / yrs))
            for f in (0.15, 0.20, 0.25, 0.30):
                res = {}
                for kind in ("iid", "block20"):
                    hits = {0.5: 0, 0.75: 0, 0.9: 0}
                    for _ in range(4000):
                        if kind == "iid":
                            x = r[rng.integers(0, n, 2 * per_yr)]
                        else:
                            st = rng.integers(0, n - 20, (2 * per_yr) // 20 + 1); x = np.concatenate([r[s_:s_ + 20] for s_ in st])[:2 * per_yr]
                        e = np.cumprod(1 + f * x); m = (e / np.maximum.accumulate(e) - 1).min()
                        for t in hits:
                            hits[t] += m <= -t
                    res[kind] = ", ".join(f">{int(t*100)}%: {v/4000:.0%}" for t, v in hits.items())
                print(f"::notice::DD30 odds over the next 2 years at {int(f*100)}% (~{2*per_yr} trades): random order [{res['iid']}] | in 20-trade streaks like history [{res['block20']}]")
            return
        for y, zz in z.groupby(z.index.year):
            k = zz.live[zz.net_gex >= -0.114]
            print(f"::notice::XSP+GEX {y}: growth {gr(zz.live)*100:+.0f}% -> {gr(k)*100:+.0f}%/yr, {k.mean()*100:+.1f}%/trade kept")
        return
    if os.environ.get("MODE") == "meta":
        import sys as _s; _s.path.insert(0, os.path.dirname(__file__)); import lever_meta as LM
        z = R.set_index("d")
        LM.meta(z.live, pd.Series(False, index=z.index), {"rich_today": z.rich_today < dev.rich_today.quantile(.25),
                "rich_past": z.rich_past < dev.rich_past.quantile(.25), "skew": z["skew"] > dev["skew"].quantile(.75)}, "XSP (base = range rule)")
        return
    for sig, side, qn in (("rich_today", "low", .25), ("rich_past", "low", .25), ("skew", "high", .75)):
        th = dev[sig].quantile(qn); ok = True; out = []
        for p in ("DEV", "A", "B"):
            z = R[(R.per == p) & R[sig].notna()].set_index("d")
            skip = z[sig] < th if side == "low" else z[sig] > th
            kept, sk = z.live[~skip], z.live[skip]
            lw, ww = (sk < 0).sum(), (sk > 0).sum(); lk = (z.live < 0).sum()
            out.append(f"{p}: skip {skip.mean():.0%}, skipped {sk.mean()*100:+.1f}% vs kept {kept.mean()*100:+.1f}%/trade, "
                       f"growth {g(z.live)*100:+.0f}% -> {g(kept.set_axis(kept.index))*100:+.0f}%/yr, losers caught {lw}/{lk} for {ww} winners")
            if p == "DEV":
                ok &= sk.mean() < kept.mean()
            else:
                ok &= g(kept) > g(z.live)
        print(f"::notice::{sig} (skip {side} side, DEV threshold {th:.3f}):")
        for o in out:
            print(f"::notice::    {o}")
        print(f"::notice::DECISION {sig}: {'PASSES' if ok else 'fails'}")
    print("::notice::correlations with the trade result (all periods): " + ", ".join(f"{c} {R[c].corr(R.live):+.2f}" for c in ("rich_today", "rich_past", "skew", "imp")))


if __name__ == "__main__":
    main()
