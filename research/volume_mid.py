"""
research/volume_mid.py -- "middling volume" days, and widening instead of skipping (Dec 19, 2026; Connor: "what about
middling volume ... rather than skipping, widen ... to increase the win rate on the middling volume days. Test both.")

Follows research/volume_skip.py (top and bottom 20% both failed). This is the 9th-12th look at volume on the same trades.

PRE-REGISTERED (written before any result):
  trades    as volume_skip.py: XSP condor, live rules, range skip first, real quotes, official settlement, mid - 0.01, fees
  feature   RV_SESSION (SPY volume 10:30 -> entry vs the prior 20 days); MIDDLE = between the dev 20th and 80th
            percentiles (~60% of days). (RV_LASTHR not used: one feature only, to limit the number of looks.)
  test A    skip everything EXCEPT middling days?  -> middle vs the two tails: pass if middle's mean return per trade is
            >= 5 points above the tails' in BOTH dev 2019-23 and holdout 2024-Oct 2026, per slot
  test B    on middling days only, widen instead of skip:
            B1 shorts $1 further out (same $1 wings)  -- higher win rate, smaller credit
            B2 $2 wings (same shorts)                  -- same win rate, smaller loss on near misses
            pass if the variant beats the live condor on middling days by >= 2 points per trade in BOTH periods, per slot
  4 slot x test combinations for A/B1/B2 = 6 decisions; with that many looks a pass must hold in both periods.
Aggregates only.
"""
import os, sys, io, urllib.request
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from volume_skip import spy_5m, features, ms_of, SLOTS, FEE, RISK, RD, RAW


def main():
    F = features(spy_5m())
    f5 = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    f5["ts"] = pd.to_datetime(f5.ts); f5["d"] = f5.ts.dt.normalize(); f5["tm"] = f5.ts.dt.strftime("%H:%M")
    f5 = f5[(f5.tm >= "09:30") & (f5.tm < "16:00")]
    gg = f5.groupby("d"); DD = pd.DataFrame({"o": gg.open.first(), "h": gg.high.max(), "l": gg.low.min()})
    rng20 = ((DD.h - DD.l) / DD.o).shift(1).rolling(20, min_periods=15).mean()
    rr = {et: (lambda pr: (pr.high.max() - pr.low.min()) / DD.o / rng20)(f5[f5.tm < et].groupby("d")) for et in SLOTS}
    import time
    for i in range(4):                     # FRED sometimes 403s bare scripted requests: send a browser UA, retry
        try:
            raw = urllib.request.urlopen(urllib.request.Request("https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500",
                                         headers={"User-Agent": "Mozilla/5.0 (research script)"}), timeout=60).read(); break
        except Exception:
            raw = None
            time.sleep(10 * (i + 1))
    if raw:
        fr = pd.read_csv(io.BytesIO(raw)); fr.columns = ["d", "v"]; fr["d"] = pd.to_datetime(fr.d)
        spx = pd.to_numeric(fr.v, errors="coerce").groupby(fr.d).last().dropna()
    else:                                   # FRED unreachable: SPY close x XSP/SPY at 15:00 (abs error ~0.17; same for all variants)
        print("::warning::FRED unreachable -- settlement = SPY close x XSP/SPY ratio at 15:00")
        sb = pd.read_parquet(f"{RD}/results/spy_15m_raw_2016.parquet"); sb["d"] = pd.to_datetime(sb.ts.dt.date); sb["tm"] = sb.ts.dt.strftime("%H:%M")
        spy_cl = sb.groupby("d").close.last(); spy15 = sb[sb.tm == "15:00"].set_index("d").open
        spx = None
    X = pd.read_parquet(f"{RAW}/xsp_1m.parquet"); X["d"] = pd.to_datetime(X.d)
    X = X[(X.ask > 0) & (X.ask >= X.bid) & (X.bid >= 0)]
    rows = []
    for d, dq in X.groupby("d"):
        B0 = None
        if spx is not None:
            if d not in spx.index:
                continue
            settle = float(spx[d]) / 10
        B = {(int(t), round(float(k), 3), r): (bb, aa) for t, k, r, bb, aa in zip(dq.ms, dq.strike, dq.right, dq.bid, dq.ask)}
        if spx is None:
            t15 = ms_of("15:00"); k15 = sorted({kk for (tt, kk, r) in B if tt == t15 and (t15, kk, "C") in B and (t15, kk, "P") in B})
            if not k15 or d not in spy_cl.index or d not in spy15.index:
                continue
            p15 = min(((kk, kk + sum(B[(t15, kk, "C")]) / 2 - sum(B[(t15, kk, "P")]) / 2) for kk in k15), key=lambda x: abs(x[0] - x[1]))[1]
            settle = float(spy_cl[d]) * p15 / float(spy15[d])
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
            ps0, cs0 = round(S - k * M), round(S + k * M)
            res = {}
            for name, shift, wing in (("live", 0, 1), ("B1", 1, 1), ("B2", 0, 2)):
                ps, cs = ps0 - shift, cs0 + shift
                L = [(ps, "P", -1), (ps - wing, "P", 1), (cs, "C", -1), (cs + wing, "C", 1)]
                qq = [B.get((t, float(kk), r)) for kk, r, _ in L]
                if any(x is None for x in qq):
                    continue
                mid = sum(-s * sum(x) / 2 for x, (_, _, s) in zip(qq, L))
                if not 0.01 < mid < 0.6 * wing:
                    continue
                cr = mid - 0.01
                pay = sum(-s * (max(settle - kk, 0) if r == "C" else max(kk - settle, 0)) for kk, r, s in L)
                res[name] = max((cr - pay) / (wing - cr), -1) - FEE / (100 * (wing - cr))
                res[name + "_win"] = pay < cr
            if "live" not in res:
                continue
            rows.append(dict(d=d, slot=et, rv=F[(et, "RV_SESSION")].get(d, np.nan), **res))
    R = pd.DataFrame(rows).dropna(subset=["rv"])
    dev = R.d.dt.year <= 2023
    print(f"::notice::{len(R)} XSP trades after the range skip ({R.d.min():%Y-%m-%d}..{R.d.max():%Y-%m-%d})")
    for slot in SLOTS:
        lo, hi = R[dev & (R.slot == slot)].rv.quantile([0.20, 0.80])
        okA, okB1, okB2 = [], [], []
        for per, m in (("2019-23", dev), ("2024-26", ~dev)):
            Y = R[m & (R.slot == slot)]
            mid_d = Y[(Y.rv > lo) & (Y.rv < hi)]; tails = Y[(Y.rv <= lo) | (Y.rv >= hi)]
            gA = (mid_d.live.mean() - tails.live.mean()) * 100
            okA.append(gA >= 5)
            line = (f"::notice::{slot} ET {per}: MIDDLE ({lo:.2f}-{hi:.2f}x) n={len(mid_d)} live {mid_d.live.mean()*100:+.1f}% (wins {mid_d.live_win.mean()*100:.0f}%) "
                    f"vs TAILS n={len(tails)} {tails.live.mean()*100:+.1f}% -> A gap {gA:+.1f} pts")
            for v, ok in (("B1", okB1), ("B2", okB2)):
                Z = mid_d.dropna(subset=[v])
                g = (Z[v].mean() - Z.live.mean()) * 100
                ok.append(g >= 2)
                line += f" | {v} on middle n={len(Z)}: {Z[v].mean()*100:+.1f}% (wins {Z[v + '_win'].mean()*100:.0f}%) vs live {Z.live.mean()*100:+.1f}% = {g:+.1f} pts"
            print(line)
        for name, ok in (("A middle-only", okA), ("B1 shorts +$1 on middle", okB1), ("B2 $2 wings on middle", okB2)):
            print(f"::notice::DECISION {slot} ET {name}: {'PASSES both periods' if all(ok) else 'does not pass'}")


if __name__ == "__main__":
    main()
