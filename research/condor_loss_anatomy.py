"""
research/condor_loss_anatomy.py -- what happened on the condor's losing days? (Dec 9, 2026; Connor.)
Real-quote SPY condors 2018-Oct 2026 ($2 wings, natural fills, held, after the live range cuts), 2pm-ET k=1 and
3pm-ET k=0.5. For each day: (1) a PRICE FINGERPRINT of the move from entry to the close, from 5-minute bars we own
(breadth across the 10 sector ETFs, tech / mega-cap concentration, defensive rotation, small caps, how much of the
move came in one 5-minute bar, how much in the last 10 minutes); (2) SCHEDULED EVENTS inside or around the window
(1pm ET Treasury coupon auctions, Fed decision / minutes / Beige Book, mega-cap earnings after the close, option
expiries, month / quarter end). Losing days are always compared with winning days -- an event only matters if it is
MORE common on losing days. Descriptive: anything that looks useful becomes a pre-registered test on other data.
"""
import datetime as dt, os, sys
import numpy as np, pandas as pd
from scipy.stats import fisher_exact

RD = os.environ.get("RESEARCH_DATA", "research_data")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "research"))
from condor_live_skips import FOMC

SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"]
MEGA = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA"]
pd.set_option("display.width", 220)


def bars(sym):
    f = f"{RD}/intraday_liquid/5m_{sym}.parquet"
    if not os.path.exists(f):
        return None
    b = pd.read_parquet(f); b["ts"] = pd.to_datetime(b.ts); b["d"] = b.ts.dt.normalize(); b["tm"] = b.ts.dt.strftime("%H:%M")
    return b[(b.tm >= "09:30") & (b.tm < "16:00")]


def window_ret(b, et):
    s = b[b.tm == et].set_index("d").open; c = b[b.tm == "15:55"].set_index("d").close
    return c / s - 1


def main():
    spy = bars("SPY")
    g = spy.groupby("d")
    D = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min()})
    D["rng20"] = ((D.h - D.l) / D.o).shift(1).rolling(20, min_periods=15).mean()
    O = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
    O = O[(O.und == "SPY") & (O.struct == "condor") & (O.wing == 0) & (O.exit == "hold")]; O["d"] = pd.to_datetime(O.d)
    sec = {s: bars(s) for s in SECTORS}; mega = {s: bars(s) for s in MEGA}; iwm = bars("IWM")
    # events
    fomc = pd.to_datetime(FOMC)
    minutes = fomc + pd.Timedelta(days=21); beige = fomc - pd.Timedelta(days=14)
    auc = pd.read_csv(f"{REPO}/data/events/treasury_auctions.csv")
    auc1 = set(pd.to_datetime(auc[auc.closing_time == "01:00 PM"].date))
    long_auc = set(pd.to_datetime(auc[(auc.closing_time == "01:00 PM") & auc.term.str.contains("10-Year|20-Year|30-Year", na=False)].date))
    e = pd.read_parquet(f"{RD}/earnings_events.parquet"); e = e[e.symbol.isin(MEGA)]
    pre = set(pd.to_datetime(e.pre_date).dt.normalize())
    days = pd.Series(D.index, index=D.index)
    month_end = set(days.groupby(D.index.to_period("M")).max())
    q_end = {d for d in month_end if d.month in (3, 6, 9, 12)}
    out = []
    for et, k, cut in (("14:00", 1.0, 1.4), ("15:00", 0.5, 1.5)):
        pr = spy[spy.tm < et].groupby("d"); rr = (pr.high.max() - pr.low.min()) / D.o / D.rng20
        x = O[(O.entry == et) & (O.k == k)].set_index("d").ror
        x = x[x.index.isin(rr.index[rr < cut])]
        F = pd.DataFrame({"ror": x})
        sr = window_ret(spy, et)
        F["spy"] = sr
        F["move_z"] = sr.abs() / D.rng20
        S = pd.DataFrame({s: window_ret(b, et) for s, b in sec.items() if b is not None})
        sign = np.sign(sr)
        F["breadth"] = S.apply(np.sign).eq(sign, axis=0).mean(axis=1)
        F["tech_conc"] = (S["XLK"] - S.drop(columns="XLK").mean(axis=1)) * sign / sr.abs().clip(lower=1e-4)
        F["defensive"] = (S[["XLU", "XLP"]].mean(axis=1) - sr) * sign / sr.abs().clip(lower=1e-4)
        M = pd.DataFrame({s: window_ret(b, et) for s, b in mega.items() if b is not None})
        F["mega_conc"] = (M.mean(axis=1) - S.mean(axis=1)) * sign / sr.abs().clip(lower=1e-4)
        F["smallcap"] = (window_ret(iwm, et) - sr) * sign / sr.abs().clip(lower=1e-4)
        w = spy[spy.tm >= et].copy(); w["r"] = w.close / w.open - 1
        gr = w.groupby("d").r
        F["spike_share"] = gr.apply(lambda r: r.abs().max() / max(r.abs().sum(), 1e-9))
        last = spy[spy.tm >= "15:50"].groupby("d")
        F["last10_share"] = ((last.close.last() / last.open.first() - 1) * sign).clip(lower=0) / sr.abs().clip(lower=1e-4)
        idx = F.index
        F["ev_auction_1pm"] = idx.isin(auc1); F["ev_long_bond_auction"] = idx.isin(long_auc)
        F["ev_fed_decision"] = idx.isin(fomc); F["ev_fed_minutes"] = idx.isin(minutes); F["ev_beige_book"] = idx.isin(beige)
        F["ev_megacap_earnings_after_close"] = idx.isin(pre)
        F["ev_monthly_opex"] = (idx.weekday == 4) & (idx.day >= 15) & (idx.day <= 21)
        F["ev_month_end"] = idx.isin(month_end); F["ev_quarter_end"] = idx.isin(q_end)
        F["ev_any_scheduled"] = F[[c for c in F if c.startswith("ev_") and c != "ev_long_bond_auction"]].any(axis=1)
        F["slot"] = et
        out.append(F.dropna(subset=["ror", "spy"]))
    A = pd.concat(out)
    A["outcome"] = np.where(A.ror <= -0.5, "big loss", np.where(A.ror < 0, "small loss", "win"))
    A.to_csv(f"{RD}/results/condor_loss_anatomy.csv")
    for et in ("14:00", "15:00"):
        Z = A[A.slot == et]
        lose, win = Z[Z.ror < 0], Z[Z.ror >= 0]; big = Z[Z.ror <= -0.5]
        print(f"\n===== {et} ET entry: {len(Z)} days, {len(lose)} losing ({len(lose)/len(Z)*100:.0f}%), {len(big)} big losses (<= -50% of risk)")
        print("-- scheduled events: share of losing vs winning days (lift = how much more common on losing days)")
        rows = []
        for c in [c for c in Z if c.startswith("ev_")]:
            a, b_ = int(lose[c].sum()), int(win[c].sum())
            p = fisher_exact([[a, len(lose) - a], [b_, len(win) - b_]])[1]
            rows.append(dict(event=c[3:], losing_pct=a / len(lose) * 100, winning_pct=b_ / len(win) * 100,
                             big_loss_pct=big[c].mean() * 100, lift=(a / len(lose)) / max(b_ / len(win), 1e-9), p=p,
                             mean_ror_on_event=Z.ror[Z[c]].mean() * 100, mean_ror_otherwise=Z.ror[~Z[c]].mean() * 100))
        print(pd.DataFrame(rows).round(2).to_string(index=False))
        print("-- price fingerprint (medians): big losses vs small losses vs wins")
        cols = ["move_z", "breadth", "tech_conc", "mega_conc", "defensive", "smallcap", "spike_share", "last10_share"]
        print(Z.groupby("outcome")[cols].median().round(2).to_string())
        L = big
        typ = pd.Series("other", index=L.index)
        typ[(L.breadth >= 0.8)] = "broad (most sectors together)"
        typ[(L.breadth < 0.6) & (L.mega_conc.abs() > 0.3)] = "concentrated (mega-cap / tech)"
        typ[(L.spike_share >= 0.3)] = "sudden jump (>=30% of the move in one 5-min bar)"
        typ[(L.last10_share >= 0.5)] = "closing rush (>=half the move in the last 10 min)"
        print("-- big-loss types:", typ.value_counts().to_dict())
        print(f"-- big losses with ANY scheduled event: {L.ev_any_scheduled.mean()*100:.0f}% vs all days {Z.ev_any_scheduled.mean()*100:.0f}%")


if __name__ == "__main__":
    main()
