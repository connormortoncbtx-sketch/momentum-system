"""
research/xsp_widen.py (Dec 17; Connor: "what if we just widened everything by one dollar") -- derived from
research/xsp_vs_spy.py. ONE pre-stated variant: both slots, shorts moved $1 further out on both sides (wings stay $1),
XSP only, official S&P close settlement; fills at mid and at mid - 0.01 (your real fills averaged mid - 0.01).
Reported against the live rule (shift 0), 2019-23 and 2024-26. Original description:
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
        for SHIFT, und, dq in ((0, "XSP", xg[d]), (1, "XSP+1", xg[d])):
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
            settle = float(cl[d]) * (s15 / float(op.at[d, "15:00"]))
            if d in spx.index:
                approx_err.append(settle - spx[d] / 10); settle = float(spx[d]) / 10
            for et, k in SLOTS.items():
                t = ms_of(et); S = parity(t)
                if S is None:
                    continue
                atm = float(round(S)); c, p = px(t, atm, "C"), px(t, atm, "P")
                if not (c and p):
                    continue
                M = (c[0] + c[1]) / 2 + (p[0] + p[1]) / 2
                ps, cs = round(S - k * M) - SHIFT, round(S + k * M) + SHIFT
                L = [(ps, "P", -1), (ps - 1, "P", 1), (cs, "C", -1), (cs + 1, "C", 1)]
                qq = [px(t, kk, r) for kk, r, _ in L]
                if any(x is None for x in qq):
                    continue
                mid = sum(-s * (x[0] + x[1]) / 2 for x, (_, _, s) in zip(qq, L))
                nat = sum((x[0] if s < 0 else -x[1]) for x, (_, _, s) in zip(qq, L))
                spread = sum(x[1] - x[0] for x in qq)
                pay = sum(-s * (max(settle - kk, 0) if r == "C" else max(kk - settle, 0)) for kk, r, s in L)
                rows.append(dict(d=d, und=und, slot=et, shift=SHIFT, S=S, M_pct=M / S * 100, mid=mid, nat=nat, spread=spread, pay=pay,
                                 dist_pct=(cs - ps) / S * 100))
    R = pd.DataFrame(rows)
    if approx_err:
        e = pd.Series(approx_err)
        print(f"::notice::XSP settlement: official S&P close on {len(e)} days; old SPY-based estimate was off by {e.mean():+.3f} on average (abs {e.abs().mean():.3f})")
    R = R[(R.mid > 0.02) & (R.mid < 0.6)]
    R["ror_mid"] = (R.mid - R.pay) / (1 - R.mid) - FEE / RISK
    R["ror_live"] = (R.mid - 0.01 - R.pay) / (1 - R.mid + 0.01) - FEE / RISK
    for per, m in (("2019-23", R.d.dt.year <= 2023), ("2024-26", R.d.dt.year >= 2024)):
        for slot in SLOTS:
            for und in ("XSP", "XSP+1"):
                g = R[m & (R.slot == slot) & (R.und == und)]
                print(f"::notice::{per} {slot} {und:6} n={len(g)}: credit {g.mid.mean():.3f} | paid at close {g.pay.mean():.3f} | wins {(g.pay < g.mid - 0.01).mean()*100:.0f}% | "
                      f"RoR per trade: at mid {g.ror_mid.mean()*100:+.1f}%, at your fills {g.ror_live.mean()*100:+.1f}%")
        for und in ("XSP", "XSP+1"):
            day = R[m & (R.und == und)].pivot_table(index="d", columns="slot", values="ror_live").fillna(0)
            print(f"::notice::{per} {und:6} account growth/yr at your fills: " + " | ".join(
                f"stake {st*100:.0f}%: {(np.exp(np.log1p(st/2*day.sum(axis=1)).mean()*252)-1)*100:+.0f}%" for st in (0.05, 0.10, 0.20, 0.30)))


if __name__ == "__main__":
    main()
