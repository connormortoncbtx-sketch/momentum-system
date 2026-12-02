"""
research/condor_loss_controls.py -- three ways to shrink condor losing days (Dec 2, 2026; written after the Dec 2 loss:
XSP fell ~0.2% in the last 10 minutes and closed ~0.8 below the 3pm condor's 741 short put).

PRE-REGISTERED (written before any result was seen). Live setup = 2pm k=1 (range cut 1.4) + 3pm k=0.5 (cut 1.5),
$1 wings, held to the close, 15% of equity at risk per slot (30% split over two slots).
  T1  3pm strikes: k = 0.75 or 1.0 instead of 0.5 (2 variants)
  T2  late exit: at 15:45 ET, if the price is through a short strike or within d of it (d = 0, 0.25, 0.5 XSP-$),
      buy the condor back (3 variants x 2 exit costs: mid + $0.03 and mid + $0.08)
  T3  overlap: skip the 3pm condor when its short strike on either side is within $1 of the 2pm short on that side (1)
  PASS: higher mean daily log growth of the two-slot book in BOTH dev 2018-23 AND holdout 2024-Oct 2026; for T2 also at
  the $0.08 exit cost; for T1 also in the real-quote series (SPY 15:00 condor, $2 wings, hold) -- 9 trials in all.
MODEL (SPY 5-minute bars rescaled to XSP ~740, so $1 strikes/wings mean the same thing every year):
  implied move at 10:00 from the prior VIX close (log-fit on real 2024-26 SPY implied moves), times the intraday
  straddle profile measured by the chain logger on XSP (Nov 30 - Dec 2: 14:00 / 15:00 / 15:45 straddle as a share of
  the ~10:15 straddle); credit = Black-Scholes-normal value x a skew factor fitted on the chain logger's XSP condor mids,
  filled at mid - $0.02. Validated day by day against the real-quote series (options_series_daily).
Limits: a model; the intraday profile comes from 3 days; real implied moves rise on volatile days (the model's don't);
no Fed/month-end skips applied.
"""
import glob, os
import numpy as np, pandas as pd
from scipy.stats import norm

RD = os.environ.get("RESEARCH_DATA", "research_data")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_STAKE = 0.15
pd.set_option("display.width", 220)


def bsn(S, K, v, kind):
    d1 = (np.log(S / K) + v * v / 2) / v
    if kind == "C":
        return S * norm.cdf(d1) - K * norm.cdf(d1 - v)
    return K * norm.cdf(-(d1 - v)) - S * norm.cdf(-d1)


def condor_val(S, ps, cs, W, v):
    v = np.maximum(v, 1e-6)
    return bsn(S, ps, v, "P") - bsn(S, ps - W, v, "P") + bsn(S, cs, v, "C") - bsn(S, cs + W, v, "C")


def chain_calib():
    fs = [f for f in sorted(glob.glob(f"{REPO}/data/chain_log/2026-1*.csv.gz")) if os.path.basename(f)[:4] == "2026"]
    d = pd.concat(pd.read_csv(f) for f in fs)
    d = d[(d.und == "XSP") & d.date.isin(["2026-11-30", "2026-12-01", "2026-12-02"])]
    s = d.drop_duplicates(["date", "time"]).assign(m=lambda x: x.straddle_mid / x.spot)
    base = s.sort_values("time").groupby("date").m.first()
    prof = {t: float((s[s.time == t].set_index("date").m / base).mean()) for t in ("14:00", "15:00", "15:45")}
    c = d[(d.wing == 1) & d.time.isin(["14:00", "15:00"]) & d.k.isin([0.5, 0.75, 1.0])].copy()
    v = c.straddle_mid / (0.7979 * c.spot)
    c["model"] = condor_val(c.spot.values, c.ps.values, c.cs.values, 1.0, v.values)
    F = c[c.model > 0.02].groupby("k").apply(lambda g: float(np.median(g.condor_mid / g.model))).to_dict()
    return prof, F


def days():
    b = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    b["ts"] = pd.to_datetime(b.ts); b["d"] = b.ts.dt.normalize(); b["tm"] = b.ts.dt.strftime("%H:%M")
    b = b[(b.tm >= "09:30") & (b.tm < "16:00")]
    g = b.groupby("d")
    D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min(), "c": g.close.last()})
    D["rng20"] = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    for t in ("14:00", "15:00", "15:45"):
        D[f"s{t[:2]}{t[3:]}"] = b[b.tm == t].set_index("d").open
        pre = b[b.tm < t].groupby("d")
        D[f"r{t[:2]}{t[3:]}"] = (pre.high.max() - pre.low.min()) / D.o / D.rng20
    sc = 740.0 / D.o                                            # rescale to XSP-like dollars
    for c in ("o", "h", "l", "c", "s1400", "s1500", "s1545"):
        D[c] = D[c] * sc
    v = pd.read_parquet(f"{RD}/macro/cboe_VIX.parquet").assign(date=lambda x: pd.to_datetime(x.date)).set_index("date").value
    D["spy"] = D.o / sc
    D["vix"] = v.sort_index().shift(1).reindex(D.index, method="ffill")
    return D[(D.index >= "2018-01-01")].dropna()


def main():
    prof, F = chain_calib()
    print("intraday straddle profile (share of ~10:15):", {k: round(x, 3) for k, x in prof.items()}, "| skew factor by k:",
          {k: round(x, 2) for k, x in F.items()})
    t = pd.read_parquet(f"{RD}/results/options_premium_trades.parquet")
    t = t[(t.tenor == "0DTE") & (t.k == 1.0)].drop_duplicates("d")
    b, a = np.polyfit(np.log(t.vix), np.log(t.M_pct), 1)
    D = days()
    D["M10"] = np.exp(a + b * np.log(D.vix))                    # implied move at 10:00 as a share of price
    CAL = {}

    def slot(et, k, cut, W=1.0, c=None):
        c = CAL.get(et, 1.0) if c is None else c
        S = D[f"s{et}"]; M = c * D.M10 * prof[f"{et[:2]}:{et[2:]}"] * S
        ps, cs = (S - k * M).round(), (S + k * M).round()
        v = M / (0.7979 * S)
        W = W if np.ndim(W) else pd.Series(W, D.index)
        mid = condor_val(S.values, ps.values, cs.values, W.values, v.values) * F.get(k, F[min(F, key=lambda q: abs(q - k))])
        cr = pd.Series(mid, D.index) - 0.02
        loss = np.minimum(np.clip(ps - D.c, 0, None), W) + np.minimum(np.clip(D.c - cs, 0, None), W)
        take = (D[f"r{et}"] < cut) & (cr > 0.03) & (cr < 0.6 * W)
        return pd.DataFrame(dict(S=S, M=M, ps=ps, cs=cs, cr=cr, loss=loss, take=take, v=v, W=W))

    def late_exit(x, d, cost):
        S45 = D.s1545
        thr = (S45 <= x.ps + d) | (S45 >= x.cs - d)
        v45 = x.v * prof["15:45"] / prof["14:00" if x.attrs["et"] == "1400" else "15:00"]
        val = pd.Series(condor_val(S45.values, x.ps.values, x.cs.values, 1.0, v45.values), D.index) + cost
        y = x.copy(); y["loss"] = np.where(thr, np.minimum(val, x.W), x.loss)
        y["exited"] = thr
        return y

    def ror(x):
        return ((x.cr - x.loss) / (x.W - x.cr)).where(x["take"], 0.0)

    # CALIBRATION of the implied-move scale per slot: the 3-day chain profile + VIX fit under-states the afternoon
    # implied move, so pick the scale c that makes the model's losing-day share with SPY-$2-equivalent wings equal the
    # real-quote series' (natural fills, 2018-26, after the range cuts); k = 0.75 / 1.0 at 3pm are then out-of-sample checks
    O0 = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
    O0 = O0[(O0.und == "SPY") & (O0.struct == "condor") & (O0.wing == 0) & (O0.exit == "hold")].assign(d=lambda z: pd.to_datetime(z.d))
    O0 = O0.join(D[["r1400", "r1500"]], on="d")
    W2 = 2 * 740 / D.spy
    CAL.clear()
    for et, k, cut in (("1400", 1.0, 1.4), ("1500", 0.5, 1.5)):
        real = O0[(O0.entry == f"{et[:2]}:{et[2:]}") & (O0.k == k) & (O0[f"r{et}"] < cut)]
        target = (real.ror < 0).mean()
        best = min(np.arange(0.8, 3.01, 0.05), key=lambda c: abs(
            (lambda x: (((x.cr - x.loss) < 0)[x["take"]]).mean())(slot(et, k, cut, W2, c)) - target))
        CAL[et] = float(best)
    print("implied-move scale:", CAL)
    for et, k, cut in (("1400", 0.5, 1.4), ("1400", 0.75, 1.4), ("1400", 1.0, 1.4), ("1500", 0.5, 1.5), ("1500", 0.75, 1.5), ("1500", 1.0, 1.5)):
        x = slot(et, k, cut, W2); r = ((x.cr - x.loss) / (x.W - x.cr))[x["take"]]
        real = O0[(O0.entry == f"{et[:2]}:{et[2:]}") & (O0.k == k) & (O0[f"r{et}"] < cut)]
        jj = r.rename("m").to_frame().join(real.set_index("d").ror, how="inner")
        print(f"  check {et} k{k}: model losing {(r < 0).mean()*100:.1f}% mean RoR {r.mean()*100:+.1f}% | real losing "
              f"{(real.ror < 0).mean()*100:.1f}% mean {real.ror.mean()*100:+.1f}% | day-by-day corr {jj.m.corr(jj.ror):.2f}")

    s14 = slot("1400", 1.0, 1.4); s14.attrs["et"] = "1400"
    base15 = slot("1500", 0.5, 1.5); base15.attrs["et"] = "1500"
    variants = {"BASE live (2pm k1 + 3pm k0.5)": (s14, base15)}
    for k in (0.75, 1.0):
        x = slot("1500", k, 1.5); x.attrs["et"] = "1500"; variants[f"T1 3pm k={k}"] = (s14, x)
    for d in (0.0, 0.25, 0.5):
        for cost in (0.03, 0.08):
            variants[f"T2 exit 15:45 d={d} cost {cost}"] = (late_exit(s14, d, cost), late_exit(base15, d, cost))
    ov = ((base15.ps - s14.ps).abs() <= 1) | ((base15.cs - s14.cs).abs() <= 1)
    b15 = base15.copy(); b15["take"] = base15["take"] & ~(ov & s14["take"])
    variants["T3 skip 3pm on strike overlap"] = (s14, b15)

    rows = []
    for name, (a14, a15) in variants.items():
        r14, r15 = ror(a14), ror(a15)
        day = F_STAKE * r14 + F_STAKE * r15
        for per, lo, hi in (("dev 2018-23", "2018", "2023-12-31"), ("hold 2024-26", "2024", "2026-12-31")):
            m = (day.index >= lo) & (day.index <= hi)
            x = day[m]
            rows.append(dict(variant=name, period=per, growth_ann_pct=(np.exp(np.log1p(x).mean() * 252) - 1) * 100,
                             mean_day_pct=x.mean() * 100, losing_days_pct=(x < 0).mean() * 100,
                             worst_day_pct=x.min() * 100, p5_day_pct=np.percentile(x, 5) * 100,
                             ror3_mean=r15[m][a15["take"][m]].mean() * 100, ror3_win=(r15[m][a15["take"][m]] > 0).mean() * 100,
                             exits_pct=(a15.get("exited", pd.Series(False, D.index))[m] & a15["take"][m]).mean() * 100,
                             n3=int(a15["take"][m].sum())))
    R = pd.DataFrame(rows)
    base = R[R.variant.str.startswith("BASE")].set_index("period").growth_ann_pct
    R["vs_base"] = R.growth_ann_pct - R.period.map(base)

    # real-quote cross-check (SPY $2 wings ~= XSP $2+; held / stop at 2x credit on the 15-minute marks)
    O = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
    O = O[(O.und == "SPY") & (O.struct == "condor") & (O.wing == 0) & O.entry.isin(["14:00", "15:00"])]
    O["d"] = pd.to_datetime(O.d)
    O = O.join(D[["r1400", "r1500"]], on="d")
    O = O[np.where(O.entry == "14:00", O.r1400 < 1.4, O.r1500 < 1.5)]
    O["per"] = np.where(O.d.dt.year <= 2023, "dev 2018-23", "hold 2024-26")
    X = O.groupby(["entry", "k", "exit", "per"]).ror.agg(n="size", mean=lambda s: s.mean() * 100,
                                                        win=lambda s: (s > 0).mean() * 100,
                                                        growth15=lambda s: (np.exp(np.log1p(F_STAKE * s).mean() * 252) - 1) * 100).reset_index()
    # validation: model 3pm k0.5 / 2pm k1 with $2-SPY-equivalent wings is not modelled; compare loss frequency instead
    val = []
    for et, k, x in (("15:00", 0.5, base15), ("14:00", 1.0, s14)):
        through = ((D.c < x.ps) | (D.c > x.cs)) & x["take"]
        rr = O[(O.entry == et) & (O.k == k) & (O.exit == "hold")].set_index("d").ror
        val.append(dict(slot=et, k=k, model_through_short_pct=through[x["take"]].mean() * 100,
                        real_losing_pct=(rr < 0).mean() * 100, model_credit_mean=x.cr[x["take"]].mean()))
    R.to_csv(f"{RD}/results/condor_loss_controls.csv", index=False); X.to_csv(f"{RD}/results/condor_loss_controls_real.csv", index=False)
    print("\nVALIDATION (share of traded days the close lands beyond a short strike: model vs real-quote losing days)")
    print(pd.DataFrame(val).round(3).to_string(index=False))
    print("\nMODEL, two-slot book at 15% per slot")
    print(R.round(2).to_string(index=False))
    print("\nREAL QUOTES, SPY $2 wings, after the range cuts (ror %, growth at 15% stake)")
    print(X[X.k.isin([0.5, 0.75, 1.0])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
