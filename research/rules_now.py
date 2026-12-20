"""research/rules_now.py -- the live rules as of Dec 19, 2026 on 2024 - Oct 2026 real XSP quotes (Connor: "bottom line,
data since 2024, win rate, gain per trade, average growth by week / month / year, rules as they sit right now").
Rules: 14:00 ET slot only; range skip 1.4; Fed-day skip not modelled; volume rule = skip when SPY volume 10:30->14:00 is
0.74x-1.14x its 20-day norm; k=1.0, $1 wings; held to settlement (official S&P close, SPY-based estimate if FRED is down);
fees $2.21. Fills: mid - 0.01 (measured on 20 live fills) and mid (if the Dec 18 order fix works). Stake: 15% of equity
at risk per trade (the current per-trade size). Weeks / months / years = calendar periods incl. no-trade days."""
import os, sys, io, time, urllib.request
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from volume_skip import spy_5m, features, ms_of, RD, RAW

def main():
    F = features(spy_5m())[("14:00", "RV_SESSION")]
    f5 = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    f5["ts"] = pd.to_datetime(f5.ts); f5["d"] = f5.ts.dt.normalize(); f5["tm"] = f5.ts.dt.strftime("%H:%M")
    f5 = f5[(f5.tm >= "09:30") & (f5.tm < "16:00")]
    gg = f5.groupby("d"); DD = pd.DataFrame({"o": gg.open.first(), "h": gg.high.max(), "l": gg.low.min()})
    rng20 = ((DD.h - DD.l) / DD.o).shift(1).rolling(20, min_periods=15).mean()
    pr = f5[f5.tm < "14:00"].groupby("d"); rr = (pr.high.max() - pr.low.min()) / DD.o / rng20
    spx = None
    for i in range(3):
        try:
            raw = urllib.request.urlopen(urllib.request.Request("https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500", headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
            fr = pd.read_csv(io.BytesIO(raw)); fr.columns = ["d", "v"]; fr["d"] = pd.to_datetime(fr.d)
            spx = pd.to_numeric(fr.v, errors="coerce").groupby(fr.d).last().dropna() / 10; break
        except Exception:
            time.sleep(10)
    sb = pd.read_parquet(f"{RD}/results/spy_15m_raw_2016.parquet"); sb["d"] = pd.to_datetime(sb.ts.dt.date); sb["tm"] = sb.ts.dt.strftime("%H:%M")
    spy_cl = sb.groupby("d").close.last(); spy15 = sb[sb.tm == "15:00"].set_index("d").open
    print(f"::notice::settlement: {'official S&P close (FRED)' if spx is not None else 'SPY-based estimate (FRED down)'}")
    X = pd.read_parquet(f"{RAW}/xsp_1m.parquet"); X["d"] = pd.to_datetime(X.d)
    if os.path.exists(f"{RAW}/xsp_db.parquet"):          # Dec 19: Databento fills ThetaData's Jul 2024 - Apr 2026 hole
        Z = pd.read_parquet(f"{RAW}/xsp_db.parquet"); Z["d"] = pd.to_datetime(Z.d)
        X = pd.concat([X, Z[~Z.d.isin(set(X.d))]], ignore_index=True)
    X = X[(X.ask > 0) & (X.ask >= X.bid) & (X.bid >= 0) & (X.d >= "2024-01-01")]
    spy14 = sb[sb.tm == "14:00"].set_index("d").open
    VOL = os.environ.get("MODE", "off") == "on"
    rows, days_all = [], sorted(set(X.d))
    for d, dq in X.groupby("d"):
        B = {(int(t), round(float(k), 3), r): (bb, aa) for t, k, r, bb, aa in zip(dq.ms, dq.strike, dq.right, dq.bid, dq.ask)}
        def spot(t):
            ks = sorted({kk for (tt, kk, r) in B if tt == t and (t, kk, "C") in B and (t, kk, "P") in B})
            par = [(kk, kk + sum(B[(t, kk, "C")]) / 2 - sum(B[(t, kk, "P")]) / 2) for kk in ks]
            return min(par, key=lambda x: abs(x[0] - x[1]))[1] if par else None
        if spx is not None and d in spx.index:
            settle = float(spx[d])
        else:
            p15 = spot(ms_of("15:00"))
            if p15 is not None and d in spy15.index and d in spy_cl.index:
                settle = float(spy_cl[d]) * p15 / float(spy15[d])
            else:
                p14 = spot(ms_of("14:00"))
                if p14 is None or d not in spy14.index or d not in spy_cl.index:
                    continue
                settle = float(spy_cl[d]) * p14 / float(spy14[d])
        status = "traded"
        if not rr.get(d, np.nan) < 1.4:
            status = "skip: range"
        elif VOL and 0.74 < F.get(d, np.nan) < 1.14:
            status = "skip: middling volume"
        elif VOL and F.get(d, np.nan) != F.get(d, np.nan):
            status = "skip: no volume data"
        r = {"d": d, "status": status}
        if status == "traded":
            t = ms_of("14:00"); S = spot(t)
            atm = float(round(S)) if S else None
            if S is None or (t, atm, "C") not in B or (t, atm, "P") not in B:
                r["status"] = "skip: no quotes"
            else:
                M = sum(B[(t, atm, "C")]) / 2 + sum(B[(t, atm, "P")]) / 2
                ps, cs = round(S - M), round(S + M)
                L = [(ps, "P", -1), (ps - 1, "P", 1), (cs, "C", -1), (cs + 1, "C", 1)]
                qq = [B.get((t, float(kk), rt)) for kk, rt, _ in L]
                if any(x is None for x in qq):
                    r["status"] = "skip: no quotes"
                else:
                    mid = sum(-s * sum(x) / 2 for x, (_, _, s) in zip(qq, L))
                    # the live code's own guards: max loss must be 40-98% of the wing, credit >= $0.05
                    if not (0.02 <= mid <= 0.60) or mid < 0.05:
                        r["status"] = "skip: bad quotes / credit too small"; rows.append(r); continue
                    # Dec 19 sensitivity test: LIMIT=<sd> adds N(0, sd) noise to the settlement (averaged over 200 draws)
                    # to measure how much settlement error biases results (short-option payout is convex near strikes)
                    sd = float(os.environ.get("LIMIT") or 0)
                    sets = settle + (np.random.default_rng(abs(hash(str(d))) % 2**32).normal(0, sd, 200) if sd > 0 else np.zeros(1))
                    pays = np.array([sum(-s * (max(st - kk, 0) if rt == "C" else max(kk - st, 0)) for kk, rt, s in L) for st in sets])
                    pay = float(pays.mean())
                    for tag, cr in (("live", mid - 0.01), ("mid", mid)):
                        r[tag] = float(np.mean([max((cr - p_) / (1 - cr), -1) for p_ in pays])) - 2.21 / (100 * (1 - cr))
                    r["win"] = pay < mid - 0.01
        rows.append(r)
    R = pd.DataFrame(rows).set_index("d")
    T = R[R.status == "traded"]
    yrs = (R.index.max() - R.index.min()).days / 365.25
    print(f"::notice::extra settlement noise sd {os.environ.get('LIMIT') or 0}")
    print(f"::notice::volume rule {'ON' if VOL else 'OFF'}; by year: " + ", ".join(f"{y}: {n} trades, {T[T.index.year == y].live.mean()*100:+.1f}%/trade, wins {T[T.index.year == y].win.mean()*100:.0f}%" for y, n in T.index.year.value_counts().sort_index().items()))
    print(f"::notice::{len(R)} expiry days {R.index.min():%Y-%m-%d}..{R.index.max():%Y-%m-%d}: " + ", ".join(f"{k} {v}" for k, v in R.status.value_counts().items()))
    print(f"::notice::traded {len(T)} ({len(T)/yrs:.0f}/yr, {len(T)/yrs/52:.1f}/wk) | win rate {T.win.mean()*100:.0f}% | "
          f"avg per trade (return on risk, after fees): at your fills {T.live.mean()*100:+.1f}% (median {T.live.median()*100:+.1f}%), at mid {T['mid'].mean()*100:+.1f}% | "
          f"avg win {T.live[T.live>0].mean()*100:+.1f}% / avg loss {T.live[T.live<=0].mean()*100:+.1f}% | t-stat {T.live.mean()/T.live.std()*np.sqrt(len(T)):.2f}")
    for tag in ("live", "mid"):
        for st in (0.10, 0.15):
            acct = (1 + st * T[tag]).cumprod()
            eq = pd.Series(1.0, index=R.index); eq.loc[T.index] = (1 + st * T[tag]).values; eq = eq.cumprod()
            g = eq.iloc[-1] ** (1 / yrs) - 1
            wk = eq.resample("W").last().pct_change().dropna(); mo = eq.resample("ME").last().pct_change().dropna(); yr = eq.resample("YE").last().pct_change()
            dd = (eq / eq.cummax() - 1).min()
            print(f"::notice::[{ 'your fills' if tag=='live' else 'at mid'}] stake {int(st*100)}%/trade: total {(eq.iloc[-1]-1)*100:+.0f}% over {yrs:.1f} yrs | "
                  f"compounded {((1+g)**(1/52)-1)*100:+.2f}%/wk, {((1+g)**(1/12)-1)*100:+.1f}%/mo, {g*100:+.0f}%/yr | weeks up {(wk>0).mean()*100:.0f}% | "
                  f"months up {(mo>0).mean()*100:.0f}% | worst month {mo.min()*100:+.0f}% | max drawdown {dd*100:.0f}% | by year: "
                  + ", ".join(f"{y.year}: {v*100:+.0f}%" for y, v in (eq.resample('YE').last() / eq.resample('YE').last().shift(1).fillna(1) - 1).items()))

if __name__ == "__main__":
    main()
