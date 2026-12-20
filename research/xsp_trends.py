"""
research/xsp_trends.py -- which parts of XSP's 1pm-CT condor are IMPROVING over time? (Dec 19, 2026; Connor: "examine all
moving parts of XSP since 2024, examine trends of which factors are improving, figure out how to double down on those,
and which support my hypothesis" -- that XSP is converging toward SPY-like pricing, i.e. the edge is arriving now).

Monthly series, 2024-01 .. 2026-10, from the cached real quotes (14:00 ET; XSP 1-minute cache, SPY 15-minute cache):
  coverage      expiry days with usable XSP quotes per month (data quality; 2025 is known to be thin)
  gap           XSP implied move vs SPY's, same day, same minute (%)          -> hypothesis: rising toward 0
  spread        XSP 4-leg bid/ask of the live condor, as a share of the $1 wing -> hypothesis: falling
  credit        live condor mid credit per $1                                  -> higher = paid more
  vrp           XSP implied move / realized move 14:00 -> close (median)       -> >1 means options overpay
  edge          credit - payout at settlement, per $1 (before fees; mid fill)  -> the money line
  win           win rate (payout < credit)
Trend = OLS slope per year on the monthly values (weighted by trades), with t-stat; plus 2024 vs 2026 averages.
PRE-REGISTERED reading: the convergence hypothesis is SUPPORTED by a factor only if its trend points the hypothesised way
with t >= 2 (monthly data, ~30 points). A factor with t >= 2 the other way counts against it. |t| < 2 = no trend yet.
"Double down" candidates = parts of the setup that load on a factor that is improving with t >= 2.
Settlement: official S&P close (FRED) if reachable, else SPY close x XSP/SPY at 15:00. Aggregates only.
"""
import os, sys, io, time, urllib.request
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")


def ms_of(h):
    a, b = map(int, h.split(":")); return (a * 60 + b) * 60000


def book(dq, t):
    dq = dq[(dq.ms == t) & (dq.ask > 0) & (dq.ask >= dq.bid) & (dq.bid >= 0)]
    return {(round(float(k), 3), r): (b, a) for k, r, b, a in zip(dq.strike, dq.right, dq.bid, dq.ask)}


def atm(B):
    ks = sorted({k for k, r in B if (k, "C") in B and (k, "P") in B})
    if not ks:
        return None
    par = [(k, k + sum(B[(k, "C")]) / 2 - sum(B[(k, "P")]) / 2) for k in ks]
    S = min(par, key=lambda x: abs(x[0] - x[1]))[1]
    a = float(round(S))
    if (a, "C") not in B or (a, "P") not in B:
        return None
    return S, sum(B[(a, "C")]) / 2 + sum(B[(a, "P")]) / 2


def main():
    spx = None
    for _ in range(3):
        try:
            raw = urllib.request.urlopen(urllib.request.Request("https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500", headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
            fr = pd.read_csv(io.BytesIO(raw)); fr.columns = ["d", "v"]; fr["d"] = pd.to_datetime(fr.d)
            spx = pd.to_numeric(fr.v, errors="coerce").groupby(fr.d).last().dropna() / 10; break
        except Exception:
            time.sleep(10)
    sb = pd.read_parquet(f"{RD}/results/spy_15m_raw_2016.parquet"); sb["d"] = pd.to_datetime(sb.ts.dt.date); sb["tm"] = sb.ts.dt.strftime("%H:%M")
    spy_cl = sb.groupby("d").close.last(); spy14 = sb[sb.tm == "14:00"].set_index("d").open; spy15 = sb[sb.tm == "15:00"].set_index("d").open
    print(f"::notice::settlement: {'official S&P close (FRED)' if spx is not None else 'SPY-based estimate (FRED down)'}")
    X = pd.read_parquet(f"{RAW}/xsp_1m.parquet"); X["d"] = pd.to_datetime(X.d); X = X[X.d >= "2024-01-01"]
    if os.path.exists(f"{RAW}/xsp_db.parquet"):          # Dec 19: Databento fills Jul 2024 - Apr 2026 (14:00 ET only)
        Z = pd.read_parquet(f"{RAW}/xsp_db.parquet"); Z["d"] = pd.to_datetime(Z.d)
        X = pd.concat([X, Z[~Z.d.isin(set(X.d))]], ignore_index=True)
    Y = pd.read_parquet(f"{RAW}/collision/spy_q5.parquet"); Y["d"] = pd.to_datetime(Y.d); Y = Y[Y.d >= "2024-01-01"]
    yg = dict(tuple(Y.groupby("d")))
    rows = []
    t14, t15 = ms_of("14:00"), ms_of("15:00")
    for d, dq in X.groupby("d"):
        B = book(dq, t14); a = atm(B)
        if a is None:
            continue
        S, M = a
        if spx is not None and d in spx.index:
            settle = float(spx[d])
        else:
            a15 = atm(book(dq, t15))
            if a15 is not None and d in spy_cl.index and d in spy15.index:
                settle = float(spy_cl[d]) * a15[0] / float(spy15[d])
            elif d in spy_cl.index and d in spy14.index:
                settle = float(spy_cl[d]) * S / float(spy14[d])
            else:
                continue
        ps, cs = round(S - M), round(S + M)
        L = [(ps, "P", -1), (ps - 1, "P", 1), (cs, "C", -1), (cs + 1, "C", 1)]
        qq = [B.get((float(k), r)) for k, r, _ in L]
        if any(x is None for x in qq):
            continue
        mid = sum(-s * sum(x) / 2 for x, (_, _, s) in zip(qq, L))
        if not (0.05 <= mid <= 0.60):
            continue
        pay = sum(-s * (max(settle - k, 0) if r == "C" else max(k - settle, 0)) for k, r, s in L)
        row = dict(d=d, spread=sum(x[1] - x[0] for x in qq), credit=mid, edge=mid - pay, win=pay < mid,
                   vrp=(M / S) / max(abs(settle / S - 1), 1e-4), move=M / S * 100)
        if d in yg:
            ay = atm(book(yg[d], t14))
            if ay:
                row["gap"] = (M / S) / (ay[1] / ay[0]) * 100 - 100
        rows.append(row)
    R = pd.DataFrame(rows).set_index("d")
    R["m"] = R.index.to_period("M")
    g = R.groupby("m")
    Mo = pd.DataFrame({"n": g.size(), "gap": g.gap.mean(), "spread": g.spread.mean(), "credit": g.credit.mean(),
                       "vrp": g.vrp.median(), "edge": g.edge.mean(), "win": g.win.mean() * 100})
    Mo["x"] = [(p.start_time - pd.Timestamp("2024-01-01")).days / 365.25 for p in Mo.index]
    print(f"::notice::{len(R)} usable XSP days 2024-01..{R.index.max():%Y-%m}; months with data {len(Mo)}; days per month: "
          + ", ".join(f"{p}:{n}" for p, n in Mo.n.items()))
    hyp = {"gap": +1, "spread": -1, "credit": +1, "vrp": +1, "edge": +1, "win": +1}
    label = {"gap": "XSP vs SPY implied move (%)", "spread": "4-leg spread (share of $1 wing)", "credit": "credit per $1 (mid)",
             "vrp": "implied / realized move (median)", "edge": "credit - payout per $1 (before fees)", "win": "win rate (%)"}
    for f in hyp:
        D = Mo.dropna(subset=[f])
        if len(D) < 6:
            print(f"::notice::{label[f]}: too few months"); continue
        w = D.n.values; x = D.x.values; y = D[f].values
        coef, cov = np.polyfit(x, y, 1, w=np.sqrt(w), cov=True)      # weighted by trades per month
        beta = (coef[1], coef[0]); t = coef[0] / np.sqrt(cov[0, 0])
        y24 = R[R.index.year == 2024][f].mean() if f != "vrp" else R[R.index.year == 2024][f].median()
        y26 = R[R.index.year == 2026][f].mean() if f != "vrp" else R[R.index.year == 2026][f].median()
        if f == "win":
            y24, y26 = y24 * 100, y26 * 100
        verdict = ("SUPPORTS" if np.sign(beta[1]) == hyp[f] and abs(t) >= 2 else "AGAINST" if np.sign(beta[1]) == -hyp[f] and abs(t) >= 2 else "no clear trend")
        print(f"::notice::{label[f]}: 2024 {y24:.3f} -> 2026 {y26:.3f} | trend {beta[1]:+.4f}/yr (t {t:+.2f}) -> {verdict}")
    print("::notice::quarterly: " + " | ".join(f"{q}: n {len(g_)} edge {g_.edge.mean():+.3f} win {g_.win.mean()*100:.0f}% spr {g_.spread.mean():.2f} cr {g_.credit.mean():.2f}" for q, g_ in R.groupby(R.index.to_period("Q"))))
    print("::notice::monthly: " + " | ".join(f"{p}: gap {r.gap:+.0f}% spr {r.spread:.2f} cr {r.credit:.2f} edge {r.edge:+.3f} win {r.win:.0f}%"
                                         for p, r in Mo.iterrows() if r.n >= 3))


if __name__ == "__main__":
    main()
