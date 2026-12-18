"""
research/xsp_vs_spy.py -- sanity check of research/xsp_check.py (Dec 17, 2026). xsp_check showed the live condor
LOSING on XSP (account growth/yr -57% to -74% at mid) while SPY on the same dates made money. Same index, same rules:
either XSP options really price differently, or a test is wrong. Same days, same 14:00/15:00 rules, $1 wings, both
underlyings from the cached raw quotes: spot, implied move, credit (mid / natural as % of the $1 width), settlement,
win %, mean return on risk BEFORE fees and after, and stake sizes (5/10/15/30%). Aggregates only.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
RD = os.environ.get("RESEARCH_DATA", "research_data")
RAW = os.environ.get("RAW_DIR", "/tmp/theta_raw")
FEE, RISK = 2.21, 80.0
SLOTS = {"14:00": 1.0, "15:00": 0.5}


def ms_of(h):
    a, b = map(int, h.split(":")); return (a * 60 + b) * 60000


def load(path):
    q = pd.read_parquet(path); q["d"] = pd.to_datetime(q.d)
    return q[(q.ask > 0) & (q.ask >= q.bid) & (q.bid >= 0) & q.ms.isin([ms_of(t) for t in SLOTS])]


def main():
    X = load(f"{RAW}/xsp_1m.parquet"); S_ = load(f"{RAW}/collision/spy_q5.parquet")
    b = pd.read_parquet(f"{RD}/results/spy_15m_raw_2016.parquet")
    b["d"] = pd.to_datetime(b.ts.dt.date); b["tm"] = b.ts.dt.strftime("%H:%M")
    op = b.pivot_table(index="d", columns="tm", values="open"); cl = b.groupby("d").close.last()
    days = sorted(set(X.d) & set(S_.d) & set(cl.index))
    # Dec 17: XSP settles at the OFFICIAL S&P 500 close / 10 -- use FRED's SP500 series (official daily close) where it
    # has the day, instead of the SPY-close approximation; report how far the approximation was off.
    try:
        import io, urllib.request
        raw = urllib.request.urlopen("https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500", timeout=60).read()
        f = pd.read_csv(io.BytesIO(raw)); f.columns = ["d", "v"]; f["d"] = pd.to_datetime(f.d)
        spx = pd.to_numeric(f.v, errors="coerce").groupby(f.d).last().dropna()
    except Exception as e:
        print(f"::warning::FRED SP500 unavailable ({e}); using the SPY approximation"); spx = pd.Series(dtype=float)
    approx_err = []
    print(f"::notice::overlap days: {len(days)} ({days[0]:%Y-%m-%d} .. {days[-1]:%Y-%m-%d})")
    xg, sg = dict(tuple(X.groupby("d"))), dict(tuple(S_.groupby("d")))
    rows = []
    for d in days:
        for und, dq in (("XSP", xg[d]), ("SPY", sg[d])):
            Q = {(int(t), float(k), r): (bb, aa) for t, k, r, bb, aa in zip(dq.ms, dq.strike.round(3), dq.right, dq.bid, dq.ask)}
            px = lambda t, k, r: Q.get((t, float(k), r))
            def parity(t):
                best = None
                for k in sorted({k for (tt, k, r) in Q if tt == t}):
                    c, p = px(t, k, "C"), px(t, k, "P")
                    if c and p:
                        s = k + (c[0] + c[1]) / 2 - (p[0] + p[1]) / 2
                        if best is None or abs(k - s) < abs(best[0] - best[1]):
                            best = (k, s)
                return best[1] if best else None
            s15 = parity(ms_of("15:00"))
            if s15 is None:
                continue
            settle = float(cl[d]) * (s15 / float(op.at[d, "15:00"]) if und == "XSP" else 1.0)
            if und == "XSP" and d in spx.index:
                approx_err.append(settle - spx[d] / 10); settle = float(spx[d]) / 10
            for et, k in SLOTS.items():
                t = ms_of(et); S = parity(t)
                if S is None:
                    continue
                atm = float(round(S)); c, p = px(t, atm, "C"), px(t, atm, "P")
                if not (c and p):
                    continue
                M = (c[0] + c[1]) / 2 + (p[0] + p[1]) / 2
                ps, cs = round(S - k * M), round(S + k * M)
                L = [(ps, "P", -1), (ps - 1, "P", 1), (cs, "C", -1), (cs + 1, "C", 1)]
                qq = [px(t, kk, r) for kk, r, _ in L]
                if any(x is None for x in qq):
                    continue
                mid = sum(-s * (x[0] + x[1]) / 2 for x, (_, _, s) in zip(qq, L))
                nat = sum((x[0] if s < 0 else -x[1]) for x, (_, _, s) in zip(qq, L))
                spread = sum(x[1] - x[0] for x in qq)
                pay = sum(-s * (max(settle - kk, 0) if r == "C" else max(kk - settle, 0)) for kk, r, s in L)
                rows.append(dict(d=d, und=und, slot=et, S=S, M_pct=M / S * 100, mid=mid, nat=nat, spread=spread, pay=pay,
                                 dist_pct=(cs - ps) / S * 100))
    R = pd.DataFrame(rows)
    if approx_err:
        e = pd.Series(approx_err)
        print(f"::notice::XSP settlement: official S&P close on {len(e)} days; old SPY-based estimate was off by {e.mean():+.3f} on average (abs {e.abs().mean():.3f})")
    R = R[(R.mid > 0.02) & (R.mid < 0.6)]
    R["ror_mid_gross"] = (R.mid - R.pay) / (1 - R.mid)
    R["ror_mid"] = R.ror_mid_gross - FEE / RISK
    R["ror_nat"] = (R.nat - R.pay) / (1 - R.nat) - FEE / RISK
    for per, m in (("2019-23", R.d.dt.year <= 2023), ("2024-26", R.d.dt.year >= 2024)):
        for slot in SLOTS:
            for und in ("SPY", "XSP"):
                g = R[m & (R.slot == slot) & (R.und == und)]
                if not len(g):
                    continue
                print(f"::notice::{per} {slot} {und} n={len(g)}: implied move {g.M_pct.mean():.3f}% | short-strike gap {g.dist_pct.mean():.2f}% | "
                      f"credit mid {g.mid.mean():.3f} nat {g.nat.mean():.3f} (4-leg spread {g.spread.mean():.3f}) | paid at close {g.pay.mean():.3f} | "
                      f"wins {(g.pay < g.mid).mean()*100:.0f}% | RoR mid gross {g.ror_mid_gross.mean()*100:+.1f}% net {g.ror_mid.mean()*100:+.1f}% | nat net {g.ror_nat.mean()*100:+.1f}%")
    # by year (Dec 17: live XSP spreads in Dec 2026 looked far tighter than the 2019-26 average -- has XSP converged?)
    for y, g in R.groupby(R.d.dt.year):
        line = []
        for und in ("SPY", "XSP"):
            h = g[g.und == und]
            if len(h):
                line.append(f"{und} n={len(h)} move {h.M_pct.mean():.3f}% spread {h.spread.mean():.3f} RoR mid net {h.ror_mid.mean()*100:+.1f}% nat {h.ror_nat.mean()*100:+.1f}%")
        print(f"::notice::{y} (both slots): " + " | ".join(line))
    # same-day pairs
    P = R.pivot_table(index=["d", "slot"], columns="und", values=["mid", "pay", "M_pct", "S"]).dropna()
    print(f"::notice::paired same-day slots: {len(P)}; XSP/SPY price ratio {(P.S.XSP/P.S.SPY).mean():.4f}; implied move XSP-SPY {(P.M_pct.XSP-P.M_pct.SPY).mean():+.4f} pts; "
          f"credit XSP-SPY {(P.mid.XSP-P.mid.SPY).mean():+.4f}; paid at close XSP-SPY {(P.pay.XSP-P.pay.SPY).mean():+.4f}; corr of payouts {P.pay.XSP.corr(P.pay.SPY):.2f}")
    # stake sizes on XSP (mid, both slots)
    day = R[R.und == "XSP"].pivot_table(index="d", columns="slot", values="ror_mid").fillna(0)
    for per, m in (("2019-23", day.index.year <= 2023), ("2024-26", day.index.year >= 2024)):
        for st in (0.05, 0.10, 0.15, 0.30):
            a = st / 2 * day[m].sum(axis=1)
            print(f"::notice::XSP stake {st*100:.0f}% {per}: growth/yr {(np.exp(np.log1p(a).mean()*252)-1)*100:+.0f}% | mean/day {a.mean()*100:+.3f}%")


if __name__ == "__main__":
    main()
