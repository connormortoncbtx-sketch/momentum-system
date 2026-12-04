"""
research/condor_dynamic_width.py -- widen the condor on days a signal says "riskier than the price implies" (Dec 4, 2026;
Connor, after the 3pm condor lost on a late slide for the second time this week).

PRE-REGISTERED (written before any result was seen). Real quotes: SPY 0DTE condors, $2 wings, natural fills, held,
after the live range cuts. Baseline = live: 2pm k=1, 3pm k=0.5. "Widen" = 2pm k=1.5, 3pm k=0.75 on flagged days.
Signals, all known at entry, from SPY 5-minute bars (rng20 = 20-day mean daily high-low range):
  S1 trend:      |price at entry - open| / rng20            (one-way days)
  S2 last hour:  |price at entry - price 60 min earlier| / rng20   (momentum into the entry)
  S3 range:      high-low so far / rng20 (the skip measure; widen in the band just below the skip cut)
  S4 VIX rising: prior VIX close / its 20-day mean
Flag = signal in the top third, threshold fixed on dev 2018-23 and applied unchanged to holdout 2024-Oct 2026.
PASS (per signal, per slot): higher growth at 15% stake in BOTH dev and holdout, and fewer days losing 10%+ of the
account in both. 8 trials. Also reported: SKIP instead of widen on flagged days.
"""
import os
import numpy as np, pandas as pd

RD = os.environ.get("RESEARCH_DATA", "research_data")
F = 0.15


def main():
    b = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    b["ts"] = pd.to_datetime(b.ts); b["d"] = b.ts.dt.normalize(); b["tm"] = b.ts.dt.strftime("%H:%M")
    b = b[(b.tm >= "09:30") & (b.tm < "16:00")]
    g = b.groupby("d")
    D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
    D["rng20"] = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    vix = pd.read_parquet(f"{RD}/macro/cboe_VIX.parquet").assign(date=lambda x: pd.to_datetime(x.date)).set_index("date").value.sort_index()
    D["S4"] = (vix / vix.rolling(20).mean()).shift(1).reindex(D.index, method="ffill")
    sig = {}
    for et, prev in (("14:00", "13:00"), ("15:00", "14:00")):
        S = b[b.tm == et].set_index("d").open; P = b[b.tm == prev].set_index("d").open
        pre = b[b.tm < et].groupby("d")
        sig[et] = pd.DataFrame({"S1": (S - D.o).abs() / D.o / D.rng20, "S2": (S - P).abs() / D.o / D.rng20,
                                "S3": (pre.high.max() - pre.low.min()) / D.o / D.rng20, "S4": D.S4})
    O = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
    O = O[(O.und == "SPY") & (O.struct == "condor") & (O.wing == 0) & (O.exit == "hold")]
    O["d"] = pd.to_datetime(O.d)
    rows = []
    for et, kb, kw, cut in (("14:00", 1.0, 1.5, 1.4), ("15:00", 0.5, 0.75, 1.5)):
        base = O[(O.entry == et) & (O.k == kb)].set_index("d").ror
        wide = O[(O.entry == et) & (O.k == kw)].set_index("d").ror
        X = pd.concat({"base": base, "wide": wide}, axis=1).join(sig[et]).dropna()
        X = X[X.S3 < cut]
        dev = X[X.index.year <= 2023]
        for s in ("S1", "S2", "S3", "S4"):
            thr = dev[s].quantile(2 / 3)
            fl = X[s] >= thr
            for per, m in (("dev 2018-23", X.index.year <= 2023), ("hold 2024-26", X.index.year >= 2024)):
                y = X[m]; f = fl[m]
                gr = lambda r: (np.exp(np.log1p(F * r).mean() * 252) - 1) * 100
                rb, rw, rs = y.base, y.base.where(~f, y.wide), y.base.where(~f, 0.0)
                rows.append(dict(slot=et, signal=s, period=per, flagged_pct=f.mean() * 100,
                                 base_mean_flag=y.base[f].mean() * 100, base_mean_other=y.base[~f].mean() * 100,
                                 base_lose_flag=(y.base[f] < 0).mean() * 100, base_lose_other=(y.base[~f] < 0).mean() * 100,
                                 g_base=gr(rb), g_widen=gr(rw), g_skip=gr(rs),
                                 bigloss_base=(F * rb <= -0.10).mean() * 100, bigloss_widen=(F * rw <= -0.10).mean() * 100))
    R = pd.DataFrame(rows)
    R.to_csv(f"{RD}/results/condor_dynamic_width.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(1).to_string(index=False))
    P = R.assign(ok=(R.g_widen > R.g_base) & (R.bigloss_widen < R.bigloss_base)).groupby(["slot", "signal"]).ok.all()
    print("\nPASS (both periods):"); print(P.to_string())


if __name__ == "__main__":
    main()
