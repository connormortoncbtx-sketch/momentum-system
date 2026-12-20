"""
research/volume_skip.py -- does lingering high volume predict condor losses beyond the range skip? (Dec 19, 2026;
Connor: "If we see lingering high volume past the initial open, is this ... evidence of a potential reason to skip?")

PRE-REGISTERED (written before any result):
  trades    XSP condor, live rules (k 1.0 at 14:00 ET, 0.5 at 15:00 ET; range skip 1.4 / 1.5 applied FIRST), $1 wings,
            real ThetaData quotes (cached), official S&P close settlement, entry mid - 0.01, $2.21 fees. Same scorer as
            research/xsp_vs_spy.py.
  features  from SPY 5-minute volume (Alpaca SIP), known at entry:
            RV_SESSION = SPY volume 10:30 ET -> entry  /  average of the same window over the prior 20 trading days
            RV_LASTHR  = SPY volume in the 60 minutes before entry / average of that window over the prior 20 days
            (the first hour is excluded on purpose: "lingering past the initial open")
  rule      skip when the feature is in its top 20% (cutoff = the dev-period 80th percentile), on days that passed the
            range skip. 2 features x 2 slots = 4 candidate rules.
  pass      a rule passes only if in BOTH dev 2019-2023 and holdout 2024-Oct 2026: the skipped trades' mean return is at
            least 5 points below the kept trades', AND removing them raises the slot's mean return per trade. With 4
            candidates, one chance pass in one period is expected; it must pass both periods.
FOLLOW-UP (Dec 19, Connor: "should we be skipping the low volume days?"), stated before running: SIDE=low skips the
  BOTTOM 20% instead (cutoff = dev 20th percentile), same pass bar in both periods. Written after seeing the top-20%
  results, so it is a 5th-8th look at the same data: treat a single pass with extra suspicion.
Also reported (no decision): rank correlation of each feature with the size of the move from entry to the close.
Aggregates only.
"""
import os, sys, io, json, urllib.request, urllib.parse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
FEE, RISK = 2.21, 80.0
SLOTS = {"14:00": (1.0, 1.4), "15:00": (0.5, 1.5)}


def ms_of(h):
    a, b = map(int, h.split(":")); return (a * 60 + b) * 60000


def spy_5m():
    H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
    out, tok = [], None
    while True:
        q = dict(timeframe="5Min", start="2018-11-01", end="2026-10-23", limit=10000, adjustment="raw", feed="sip")
        if tok:
            q["page_token"] = tok
        js = json.loads(urllib.request.urlopen(urllib.request.Request("https://data.alpaca.markets/v2/stocks/SPY/bars?" + urllib.parse.urlencode(q), headers=H), timeout=90).read())
        out += js.get("bars") or []; tok = js.get("next_page_token")
        if not tok:
            break
    b = pd.DataFrame(out)
    b["ts"] = pd.to_datetime(b.t).dt.tz_convert("America/New_York").dt.tz_localize(None)
    b["d"] = b.ts.dt.normalize(); b["tm"] = b.ts.dt.strftime("%H:%M")
    return b[(b.tm >= "09:30") & (b.tm < "16:00")][["d", "tm", "v", "c", "o"]]


def features(b):
    F = {}
    for et in SLOTS:
        h, m = map(int, et.split(":")); last_hr = f"{h - 1:02d}:{m:02d}"
        sess = b[(b.tm >= "10:30") & (b.tm < et)].groupby("d").v.sum()
        lh = b[(b.tm >= last_hr) & (b.tm < et)].groupby("d").v.sum()
        F[(et, "RV_SESSION")] = sess / sess.shift(1).rolling(20, min_periods=15).mean()
        F[(et, "RV_LASTHR")] = lh / lh.shift(1).rolling(20, min_periods=15).mean()
    return F


def main():
    b = spy_5m(); F = features(b)
    g = b.groupby("d"); D = pd.DataFrame({"o": g.o.first(), "h": b.groupby("d").c.max(), "l": b.groupby("d").c.min()})
    f5 = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    f5["ts"] = pd.to_datetime(f5.ts); f5["d"] = f5.ts.dt.normalize(); f5["tm"] = f5.ts.dt.strftime("%H:%M")
    f5 = f5[(f5.tm >= "09:30") & (f5.tm < "16:00")]
    gg = f5.groupby("d"); DD = pd.DataFrame({"o": gg.open.first(), "h": gg.high.max(), "l": gg.low.min(), "c": gg.close.last()})
    rng20 = ((DD.h - DD.l) / DD.o).shift(1).rolling(20, min_periods=15).mean()
    rr = {et: (lambda pr: (pr.high.max() - pr.low.min()) / DD.o / rng20)(f5[f5.tm < et].groupby("d")) for et in SLOTS}
    px_at = {et: f5[f5.tm == et].set_index("d").open for et in SLOTS}

    raw = urllib.request.urlopen("https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500", timeout=60).read()
    fr = pd.read_csv(io.BytesIO(raw)); fr.columns = ["d", "v"]; fr["d"] = pd.to_datetime(fr.d)
    spx = pd.to_numeric(fr.v, errors="coerce").groupby(fr.d).last().dropna()

    X = pd.read_parquet(f"{RAW}/xsp_1m.parquet"); X["d"] = pd.to_datetime(X.d)
    X = X[(X.ask > 0) & (X.ask >= X.bid) & (X.bid >= 0)]
    rows = []
    for d, dq in X.groupby("d"):
        if d not in spx.index:
            continue
        settle = float(spx[d]) / 10
        B = {(int(t), round(float(k), 3), r): (bb, aa) for t, k, r, bb, aa in zip(dq.ms, dq.strike, dq.right, dq.bid, dq.ask)}
        for et, (k, cut) in SLOTS.items():
            if not rr[et].get(d, np.nan) < cut:
                continue
            t = ms_of(et)
            ks = sorted({kk for (tt, kk, r) in B if tt == t and (t, kk, "C") in B and (t, kk, "P") in B})
            if not ks:
                continue
            par = [(kk, kk + sum(B[(t, kk, "C")]) / 2 - sum(B[(t, kk, "P")]) / 2) for kk in ks]
            S = min(par, key=lambda x: abs(x[0] - x[1]))[1]
            atm = float(round(S))
            if (t, atm, "C") not in B or (t, atm, "P") not in B:
                continue
            M = sum(B[(t, atm, "C")]) / 2 + sum(B[(t, atm, "P")]) / 2
            ps, cs = round(S - k * M), round(S + k * M)
            L = [(ps, "P", -1), (ps - 1, "P", 1), (cs, "C", -1), (cs + 1, "C", 1)]
            qq = [B.get((t, float(kk), r)) for kk, r, _ in L]
            if any(x is None for x in qq):
                continue
            mid = sum(-s * sum(x) / 2 for x, (_, _, s) in zip(qq, L))
            if not 0.02 < mid < 0.6:
                continue
            cr = mid - 0.01
            pay = sum(-s * (max(settle - kk, 0) if r == "C" else max(kk - settle, 0)) for kk, r, s in L)
            late = abs(DD.c.get(d, np.nan) / px_at[et].get(d, np.nan) - 1) if d in px_at[et].index else np.nan
            rows.append(dict(d=d, slot=et, ror=max((cr - pay) / (1 - cr), -1) - FEE / RISK, late=late, M=M / S,
                             RV_SESSION=F[(et, "RV_SESSION")].get(d, np.nan), RV_LASTHR=F[(et, "RV_LASTHR")].get(d, np.nan)))
    R = pd.DataFrame(rows).dropna(subset=["RV_SESSION", "RV_LASTHR"])
    R["late_vs_implied"] = R.late / R.M
    dev = R.d.dt.year <= 2023
    print(f"::notice::{len(R)} XSP trades after the range skip with volume data ({R.d.min():%Y-%m-%d}..{R.d.max():%Y-%m-%d}); dev {dev.sum()}, holdout {(~dev).sum()}")
    verdict = {}
    for slot in SLOTS:
        for feat in ("RV_SESSION", "RV_LASTHR"):
            low = os.environ.get("SIDE") == "low"
            cut = R[dev & (R.slot == slot)][feat].quantile(0.20 if low else 0.80)
            ok = []
            for per, m in (("2019-23", dev), ("2024-26", ~dev)):
                Y = R[m & (R.slot == slot)]
                hi, lo = (Y[Y[feat] <= cut], Y[Y[feat] > cut]) if low else (Y[Y[feat] >= cut], Y[Y[feat] < cut])
                rho = Y[feat].corr(Y.late_vs_implied, method="spearman")
                gap = (hi.ror.mean() - lo.ror.mean()) * 100
                ok.append(gap <= -5 and lo.ror.mean() > Y.ror.mean())
                print(f"::notice::{slot} ET {feat} (skip {'<=' if low else '>='} {cut:.2f}x) {per}: skipped n={len(hi)} mean {hi.ror.mean()*100:+.1f}% "
                      f"(big losses {(hi.ror <= -0.5).mean()*100:.0f}%) vs kept n={len(lo)} {lo.ror.mean()*100:+.1f}% "
                      f"(big losses {(lo.ror <= -0.5).mean()*100:.0f}%) | gap {gap:+.1f} pts | late move vs implied: rank corr {rho:+.2f}")
            verdict[(slot, feat)] = all(ok)
    for (slot, feat), v in verdict.items():
        print(f"::notice::DECISION {slot} ET {feat}: {'PASSES both periods -> candidate skip rule' if v else 'does not pass'}")


if __name__ == "__main__":
    main()
