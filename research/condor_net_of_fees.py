"""
research/condor_net_of_fees.py -- the condor backtest numbers net of the fees Alpaca actually charges (Dec 4, 2026: the
live account shows ~$2.21 per XSP condor -- index contract fee $0.50/contract, OCC $0.03, ORF/CAT/REG ~$0.02 -- and the
real-quote backtest had no fees).
Real quotes: SPY 0DTE condors, natural fills, held, after the live range cuts; 2pm k=1, 3pm k=0.5. Wings: the data has
$2 SPY wings (XSP's $2 is the same size), so fees are applied per $2-wide condor; the $1-wing live trade pays the same
$2.21 on about half the risk, so its fee drag is roughly double -- shown as a scenario.
Credit is not stored in the series, so risk per condor is taken as 80% of the width (credit ~20%) -- an approximation.
Reports per slot: mean RoR, win rate, growth at 15% stake; the growth-optimal (Kelly) stake per slot; and the two-slot
book's weekly distribution at 15% per slot -- gross vs net.
"""
import os
import numpy as np, pandas as pd

RD = os.environ.get("RESEARCH_DATA", "research_data")
FEE = 2.21


def kelly(r):
    fs = np.arange(0.01, 1.0, 0.01)
    g = [np.log1p(f * r).mean() if (1 + f * r.min()) > 0 else -np.inf for f in fs]
    return fs[int(np.argmax(g))]


def main():
    b = pd.read_parquet(f"{RD}/intraday_liquid/5m_SPY.parquet")
    b["ts"] = pd.to_datetime(b.ts); b["d"] = b.ts.dt.normalize(); b["tm"] = b.ts.dt.strftime("%H:%M")
    b = b[(b.tm >= "09:30") & (b.tm < "16:00")]
    g = b.groupby("d")
    D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
    D["rng20"] = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    for t in ("14:00", "15:00"):
        pr = b[b.tm < t].groupby("d"); D[f"r{t}"] = (pr.high.max() - pr.low.min()) / D.o / D.rng20
    O = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
    O = O[(O.und == "SPY") & (O.struct == "condor") & (O.wing == 0) & (O.exit == "hold")]
    O["d"] = pd.to_datetime(O.d)

    out, books = [], {}
    for et, k, cut in (("14:00", 1.0, 1.4), ("15:00", 0.5, 1.5)):
        x = O[(O.entry == et) & (O.k == k)].set_index("d")
        x = x[x.index.isin(D.index[D[f"r{et}"] < cut])]
        cr = x["credit"] if "credit" in x else None
        W = 2.0
        risk = (W - cr) * 100 if cr is not None else pd.Series(W * 100 * 0.8, x.index)
        net2 = x.ror - FEE / risk                                        # $2 wings
        net1 = x.ror - FEE / (risk / 2)                                  # $1-wing scenario: same fee, ~half the risk
        for name, r in (("gross", x.ror), ("net $2 wings", net2), ("net $1 wings (scenario)", net1)):
            for per, m in (("dev 2018-23", r.index.year <= 2023), ("hold 2024-26", r.index.year >= 2024)):
                y = r[m]
                out.append(dict(slot=et, version=name, period=per, n=len(y), mean_ror=y.mean() * 100, win=(y > 0).mean() * 100,
                                growth15=(np.exp(np.log1p(.15 * y).mean() * 252 * len(y) / max(1, m.sum()) ) - 1) * 100,
                                kelly=kelly(y.values)))
            books.setdefault(name, {})[et] = r
    R = pd.DataFrame(out)
    pd.set_option("display.width", 220)
    print(R.round(2).to_string(index=False))
    print("\nTwo-slot book at 15% per slot, weekly:")
    for name, s in books.items():
        day = (0.15 * pd.concat(s, axis=1).fillna(0)).sum(axis=1)
        wk = (1 + day).groupby(day.index.to_period("W")).prod() - 1
        for per, lo, hi in (("2018-23", 2018, 2023), ("2024-26", 2024, 2026)):
            w = wk[(wk.index.year >= lo) & (wk.index.year <= hi)]
            print(f"  {name:24s} {per}: median week {w.median()*100:+.1f}%  mean {w.mean()*100:+.1f}%  losing weeks "
                  f"{(w < 0).mean()*100:.0f}%  weeks <= -20% {(w <= -.2).mean()*100:.1f}%")
    R.to_csv(f"{RD}/results/condor_net_of_fees.csv", index=False)


if __name__ == "__main__":
    main()
