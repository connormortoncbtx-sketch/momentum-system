"""
research/condor_strike_rounding.py -- how should the condor round its short strikes to whole dollars? (Dec 3, 2026;
Connor: test it.) Found while setting this up: the real-quote backtest (options_theta_full.py) rounded each short strike
to the NEAREST dollar, but live_condor.py rounds OUTWARD (put down, call up) -- so live runs a slightly wider range than
the one tested.

PRE-REGISTERED (written before any result was seen), each applied to BOTH slots (2pm k=1, 3pm k=0.5), $1 wings:
  V0 outward   put = floor(S - kM), call = ceil(S + kM)        (live today)
  V1 nearest   put = round(S - kM), call = round(S + kM)       (what the backtest used)
  V2 centred   V0's width, shifted by -1/0/+1 so the range's middle is closest to the price
  V3 inward    put = ceil(S - kM), call = floor(S + kM)        (narrower, more credit)
  PASS (replace V0): higher two-slot growth at 15% per slot in BOTH dev 2018-23 AND holdout 2024-Oct 2026, and the
  per-slot mean return on risk not lower in either period for either slot. 3 trials.
Data/model: as in condor_loss_controls.py (SPY 5-minute bars rescaled to XSP 740; implied move = VIX fit x chain-logger
intraday profile x 1.55 calibration; credit = Black-Scholes-normal x chain-logger skew factor, filled at mid - $0.02).
The model's absolute credits for $1 wings look high, so read the DIFFERENCES between variants, not the levels. Real-quote
cross-check: the backtest's own nearest-rounding results are the only real data; outward/centred/inward need the chain
logger's live quotes (it records k = 0.5-1.5 credits every 15 minutes) to confirm.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from condor_loss_controls import chain_calib, days, condor_val

RD = os.environ.get("RESEARCH_DATA", "research_data")
C_SCALE, F_STAKE = 1.55, 0.15
pd.set_option("display.width", 220)


def main():
    prof, F = chain_calib()
    t = pd.read_parquet(f"{RD}/results/options_premium_trades.parquet")
    t = t[(t.tenor == "0DTE") & (t.k == 1.0)].drop_duplicates("d")
    b, a = np.polyfit(np.log(t.vix), np.log(t.M_pct), 1)
    D = days()
    D["M10"] = np.exp(a + b * np.log(D.vix))

    def slot(et, k, cut, mode):
        S = D[f"s{et}"]; M = C_SCALE * D.M10 * prof[f"{et[:2]}:{et[2:]}"] * S
        lo, hi = S - k * M, S + k * M
        if mode == "outward":
            ps, cs = np.floor(lo), np.ceil(hi)
        elif mode == "nearest":
            ps, cs = lo.round(), hi.round()
        elif mode == "inward":
            ps, cs = np.ceil(lo), np.floor(hi)
            bad = cs - ps < 1                                     # keep at least $1 between the shorts
            ps, cs = ps.where(~bad, np.floor(S)), cs.where(~bad, np.floor(S) + 1)
        else:                                                     # centred: outward width, best shift
            ps0, cs0 = np.floor(lo), np.ceil(hi)
            sh = pd.concat({s: ((ps0 + s + cs0 + s) / 2 - S).abs() for s in (-1, 0, 1)}, axis=1).idxmin(axis=1)
            ps, cs = ps0 + sh, cs0 + sh
        v = M / (0.7979 * S)
        kf = F[min(F, key=lambda q: abs(q - k))]
        cr = pd.Series(condor_val(S.values, ps.values, cs.values, 1.0, v.values) * kf, D.index) - 0.02
        loss = np.clip(ps - D.c, 0, 1) + np.clip(D.c - cs, 0, 1)
        take = (D[f"r{et}"] < cut) & (cr > 0.03) & (cr < 0.6)
        ror = ((cr - loss) / (1 - cr)).where(take, 0.0)
        return ror, take, (cs - ps), cr

    rows = []
    for mode in ("outward", "nearest", "centred", "inward"):
        r14, t14, w14, c14 = slot("1400", 1.0, 1.4, mode)
        r15, t15, w15, c15 = slot("1500", 0.5, 1.5, mode)
        day = F_STAKE * (r14 + r15)
        for per, lo, hi in (("dev 2018-23", "2018", "2023-12-31"), ("hold 2024-26", "2024", "2026-12-31")):
            m = (day.index >= lo) & (day.index <= hi)
            x = day[m]
            rows.append(dict(variant=mode, period=per, growth_ann_pct=(np.exp(np.log1p(x).mean() * 252) - 1) * 100,
                             losing_days_pct=(x < 0).mean() * 100, p5_day_pct=np.percentile(x, 5) * 100,
                             ror2_mean=r14[m][t14[m]].mean() * 100, ror3_mean=r15[m][t15[m]].mean() * 100,
                             win2=(r14[m][t14[m]] > 0).mean() * 100, win3=(r15[m][t15[m]] > 0).mean() * 100,
                             width2=w14[m][t14[m]].mean(), width3=w15[m][t15[m]].mean(),
                             credit2=c14[m][t14[m]].mean(), credit3=c15[m][t15[m]].mean()))
    R = pd.DataFrame(rows)
    R.to_csv(f"{RD}/results/condor_strike_rounding.csv", index=False)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
