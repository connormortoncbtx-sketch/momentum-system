"""
research/chooser.py -- idea #2: let a small model choose each day's condor (Dec 30, 2026; Connor: "2").

PRE-REGISTERED (written before running):
  data      XSP 14:00 ET chains 2019 - Oct 2026 (cached ThetaData + Databento), every day with a range reading (the
            range skip is NOT applied -- the chooser decides). Settlement as xsp_search.py.
  outcome   z = (settle - spot) / straddle (the afternoon move in units of the market's own expected move).
  model     log(|z| + 0.05) regressed (OLS, standardised) on 4 features known at 14:00: range so far / 20-day mean range,
            straddle / spot, straddle vs today's 5-min realised vol, put-call skew at the live strikes. The predicted
            day's distribution = predicted scale x the training days' standardised z (keeps skew / fat tails).
  candidates shorts spot -/+ k x straddle with kp, kc in {0.25 .. 1.25} independently, wings $1 / $2 / $3 (75 condors),
            credit mid - 0.01, quote guard mid 0.05 .. 0.6 x wing, fees $2.21.
  choice    the candidate with the highest expected log growth at a 15% stake under the predicted distribution;
            no trade if none is positive.
  walk-forward  for test year Y (2021..2026) fit on all earlier years only.
  baseline  the live rule on the same days (k 0.5 / 0.5, $2 wings, skip range >= 1.4).
  pass      chooser growth at a 15% stake beats the baseline in BOTH 2021-23 and 2024-26. Also reported: trade count,
            the shapes it picks, and both with the gamma skip applied (2023+ only, report only).
"""
import numpy as np, pandas as pd


def pay(settle, p, c, w):
    return max(p - settle, 0) - max(p - w - settle, 0) + max(settle - c, 0) - max(settle - c - w, 0)


def run(R):
    R = R.dropna(subset=["S", "M", "rr", "imp", "skew"]).copy()
    R = R[R.M > 0]; R["rich_today"] = R.rich_today.replace([np.inf, -np.inf], np.nan)
    R = R.dropna(subset=["rich_today"]); R["z"] = (R.settle - R.S) / R.M; R["yr"] = R.d.dt.year
    X = ["rr", "imp", "rich_today", "skew"]
    out = []
    for Y in range(2021, 2027):
        tr = R[R.yr < Y]; te = R[R.yr == Y]
        if len(tr) < 200 or not len(te):
            continue
        mu, sd = tr[X].mean(), tr[X].std()
        A = np.c_[np.ones(len(tr)), ((tr[X] - mu) / sd).values]; y = np.log(tr.z.abs() + 0.05).values
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        scale_tr = np.exp(A @ beta); U = tr.z.values / scale_tr                       # standardised training moves
        for _, r in te.iterrows():
            a = np.r_[1, ((r[X] - mu) / sd).values]; s = float(np.exp(a @ beta)); pred_scale = s
            zs = s * U; best, bg = None, 0.0
            for kp, kc, w, p, c, cr in r.cands:
                if cr <= 0 or cr >= w:
                    continue
                st = r.S + r.M * zs
                pays = np.maximum(p - st, 0) - np.maximum(p - w - st, 0) + np.maximum(st - c, 0) - np.maximum(st - c - w, 0)
                rr_ = np.maximum((cr - pays) / (w - cr) - 2.21 / (100 * (w - cr)), -1)
                eg = np.log1p(0.15 * rr_).mean()
                if eg > bg:
                    bg, best = eg, (kp, kc, w, p, c, cr)
            if best is None:
                out.append(dict(d=r.d, ch=np.nan, kp=np.nan, kc=np.nan, w=np.nan, live=r.live if r.rr < 1.4 else np.nan, sc=pred_scale, az=abs(r.z), declined=True)); continue
            kp, kc, w, p, c, cr = best
            res = max((cr - pay(r.settle, p, c, w)) / (w - cr) - 2.21 / (100 * (w - cr)), -1)
            out.append(dict(d=r.d, ch=res, kp=kp, kc=kc, w=w, live=r.live if r.rr < 1.4 else np.nan, sc=pred_scale, az=abs(r.z), declined=False))
    T = pd.DataFrame(out).set_index("d")
    def g(x):
        x = x.dropna(); yrs = max((T.index.max() - T.index.min()).days / 365.25 if len(T) else 1, 0.1)
        return x
    def growth(x, idx):
        x = x.reindex(idx).fillna(0.0)                                  # no trade = 0 that day
        yrs = max((idx.max() - idx.min()).days / 365.25, 0.1)
        return np.expm1(np.log1p(0.15 * x.clip(lower=-1)).sum() / yrs)
    ok = True
    for lab, sel in (("2021-23", T.index.year <= 2023), ("2024-26", T.index.year >= 2024)):
        z = T[sel]; idx = z.index
        gc, gl = growth(z.ch, idx), growth(z.live, idx)
        print(f"::notice::CHOOSER {lab}: chooser {gc*100:+.0f}%/yr ({z.ch.notna().sum()} trades, {z.ch.mean()*100:+.1f}%/trade, win {(z.ch > 0).sum() / max(z.ch.notna().sum(), 1):.0%}) "
              f"vs live rule {gl*100:+.0f}%/yr ({z.live.notna().sum()} trades, {z.live.mean()*100:+.1f}%/trade)")
        ok &= gc > gl
        pk = z.dropna(subset=["ch"])
        if len(pk):
            print(f"::notice::CHOOSER {lab} picks: put side k {pk.kp.value_counts(normalize=True).round(2).to_dict()} | call side k {pk.kc.value_counts(normalize=True).round(2).to_dict()} | wings {pk.w.value_counts(normalize=True).round(2).to_dict()}")
    for y, z in T.groupby(T.index.year):
        print(f"::notice::CHOOSER {y}: chooser {growth(z.ch, z.index)*100:+.0f}%/yr ({z.ch.notna().sum()} trades) vs live {growth(z.live, z.index)*100:+.0f}%/yr ({z.live.notna().sum()})")
    print(f"::notice::CHOOSER DECISION: {'PASSES' if ok else 'fails'}")
    # Dec 30 diagnostics (Connor: "is there anything incremental to be gleaned") -- not decisions
    from scipy.stats import spearmanr
    for y, z in T.groupby(T.index.year):
        rho = spearmanr(z.sc, z.az).correlation
        lv = z.dropna(subset=["live"]); q = pd.qcut(lv.sc, 3, labels=["low", "mid", "high"]) if len(lv) > 30 else None
        terc = " / ".join(f"{k} {lv.live[q == k].mean()*100:+.1f}%" for k in ("low", "mid", "high")) if q is not None else "n/a"
        dec, tak = lv[lv.declined].live, lv[~lv.declined].live
        print(f"::notice::DIAG {y}: forecast vs actual move size rank corr {rho:+.2f} | live rule by forecast tercile (small -> big move): {terc} | "
              f"live rule on days the chooser declined {dec.mean()*100:+.1f}% (n {len(dec)}) vs took {tak.mean()*100:+.1f}% (n {len(tak)})")
