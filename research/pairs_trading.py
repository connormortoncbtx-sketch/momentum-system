"""Pairs trading test (Dec 9 2026, P1 pre-registration in docs/2026-10_strategy_research.md).
Data: research-data intraday_liquid 5m bars (adjusted), 56 single stocks, 2017-01 .. 2026-10 -> daily closes.
Method A (Gatev-Goetzmann-Rouwenhorst 2006 distance method): every month, formation = prior 252 days of
  normalized total-return prices; pick the N pairs with the smallest sum of squared deviations (same-sector
  only, or all); trade the next 126 days: open when |spread| > 2 sigma (formation sigma), close when the
  spread crosses 0, force close at the end. Signals at close t, execution at close t+1 (GGR's one-day wait).
  Six overlapping portfolios (one started each month), equal weight = GGR's 'committed capital'.
Method B: named textbook pairs, rolling 60-day z-score of log price ratio, enter |z|>2 (t+1), exit |z|<0.5,
  stop after 30 days.
Costs: 5 bp per leg per side + 0.5%/yr borrow on the short leg. Dev 2017-2022, holdout 2023-2026.
"""
import glob, os, sys, numpy as np, pandas as pd
RD = "/tmp/claude-0/rdata/rd/intraday_liquid"
ETF = {"DIA","IWM","QQQ","SPY"} | {f"XL{x}" for x in "BEFIKPUVY"} | {"XLRE"}
SECTOR = dict(AAPL="tech",ADBE="tech",AMD="semi",AVGO="semi",CRM="tech",CSCO="tech",INTC="semi",MSFT="tech",NVDA="semi",
  ORCL="tech",QCOM="semi",TXN="semi",GOOGL="comm",META="comm",NFLX="comm",DIS="comm",T="comm",VZ="comm",
  AMZN="disc",HD="disc",MCD="disc",NKE="disc",SBUX="disc",TSLA="disc",COST="stap",KO="stap",PEP="stap",PG="stap",WMT="stap",
  BAC="bank",C="bank",JPM="bank",WFC="bank",GS="bank",MS="bank",MA="pay",V="pay",
  ABBV="hc",ABT="hc",AMGN="hc",JNJ="hc",LLY="hc",MRK="hc",PFE="hc",TMO="hc",UNH="hc",CVX="energy",XOM="energy")
COST, BORROW = 0.0005, 0.005 / 252

def closes():
    cache = "/tmp/pairs_closes.parquet"
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    out = {}
    for f in glob.glob(f"{RD}/5m_*.parquet"):
        s = os.path.basename(f)[3:-8]
        if s in ETF: continue
        d = pd.read_parquet(f, columns=["ts", "close"]); d = d[d.ts.dt.time <= pd.Timestamp("15:55").time()]
        out[s] = d.groupby(d.ts.dt.date).close.last()
    px = pd.DataFrame(out).sort_index(); px.index = pd.to_datetime(px.index)
    px = px[px.count(axis=1) >= 0.9 * px.shape[1]].ffill()
    px.to_parquet(cache); return px

def run_pair(spread, ra, rb, enter, exit_fn, last_open):
    """spread[t] observed at close t -> desired state w[t]; executed at close t+1 -> held over return t+2.
    returns daily pnl array (1$ long + 1$ short = 1 unit) incl. costs/borrow, and the number of round trips."""
    n = len(spread); w = np.zeros(n); st = 0; age = 0
    for t in range(n):
        if st == 0 and t <= last_open and enter(t): st = -np.sign(spread[t]); age = 0
        elif st != 0 and (exit_fn(t, st, age) or t >= n - 3): st = 0
        age += 1; w[t] = st
    held = np.zeros(n); held[2:] = w[:-2]
    pnl = held * (ra - rb) - np.abs(held) * BORROW
    trades = np.abs(np.diff(np.r_[0, held, 0]))
    pnl -= 2 * COST * trades[:n] ; pnl[-1] -= 2 * COST * trades[n]
    return pnl, int((trades > 0).sum() // 2)


def ggr(px, n_pairs=20, same_sector=True, form=252, trade=126):
    r = px.pct_change().fillna(0)
    months = px.index.to_series().groupby(px.index.to_period("M")).first()
    port, ntr = [], 0
    for start in months:
        i0 = px.index.get_loc(start)
        if i0 < form or i0 + 20 >= len(px): continue
        F = px.iloc[i0 - form:i0].dropna(axis=1); N = F / F.iloc[0]; syms = list(N.columns); A = N.values
        cands = []
        for a in range(len(syms)):
            for b in range(a + 1, len(syms)):
                if same_sector and SECTOR.get(syms[a]) != SECTOR.get(syms[b]): continue
                d = A[:, a] - A[:, b]; cands.append(((d ** 2).sum(), syms[a], syms[b], d.std()))
        cands.sort(); sel = cands[:n_pairs]
        T = px.iloc[i0:i0 + trade]; RT = r.iloc[i0:i0 + trade]
        daily = np.zeros(len(T))
        for _, a, b, sd in sel:
            sp = (T[a] / F[a].iloc[-1] * N[a].iloc[-1] - T[b] / F[b].iloc[-1] * N[b].iloc[-1]).values
            pnl, k = run_pair(sp, RT[a].values, RT[b].values, lambda t: abs(sp[t]) > 2 * sd,
                              lambda t, st, age: np.sign(sp[t]) == st or sp[t] == 0, len(T) - 3)
            daily += pnl; ntr += k
        port.append(pd.Series(daily / max(len(sel), 1), index=T.index))
    M = pd.concat(port, axis=1)
    return M.mean(axis=1).dropna(), ntr


NAMED = [("KO","PEP"),("V","MA"),("XOM","CVX"),("GS","MS"),("JPM","BAC"),("MRK","PFE"),("HD","COST"),("PG","KO"),
         ("WMT","COST"),("MCD","SBUX"),("T","VZ"),("C","WFC"),("ABT","TMO"),("AMD","NVDA"),("QCOM","TXN"),("ORCL","MSFT")]

def named(px, look=60, zin=2.0, zout=0.5, maxage=30):
    r = px.pct_change().fillna(0); out = {}
    for a, b in NAMED:
        if a not in px or b not in px: continue
        lr = np.log(px[a] / px[b]); z = ((lr - lr.rolling(look).mean()) / lr.rolling(look).std()).fillna(0).values
        pnl, k = run_pair(z, r[a].values, r[b].values, lambda t: abs(z[t]) > zin,
                          lambda t, st, age: abs(z[t]) < zout or age >= maxage, len(z) - 3)
        out[f"{a}/{b}"] = (pd.Series(pnl, index=px.index), k)
    return out


def stats(x, spy=None):
    ann = (1 + x).prod() ** (252 / len(x)) - 1; sh = x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0
    dd = ((1 + x).cumprod() / (1 + x).cumprod().cummax() - 1).min()
    c = x.corr(spy.reindex(x.index)) if spy is not None else np.nan
    return f"ann {ann*100:+6.2f}%  sharpe {sh:+.2f}  maxDD {dd*100:6.1f}%  corrSPY {c:+.2f}"


if __name__ == "__main__":
    px = closes(); print(px.shape, px.index[0].date(), px.index[-1].date())
    spy = pd.read_parquet(f"{RD}/5m_SPY.parquet", columns=["ts","close"]); spy = spy[spy.ts.dt.time <= pd.Timestamp("15:55").time()]
    spy = spy.groupby(spy.ts.dt.date).close.last(); spy.index = pd.to_datetime(spy.index); spy = spy.pct_change()
    per = {"dev 2018-22": ("2018-01-01", "2022-12-31"), "hold 2023-26": ("2023-01-01", "2026-12-31")}
    print(f"SPY buy&hold: " + " | ".join(f"{k}: {stats(spy[a:b].dropna())}" for k, (a, b) in per.items()))
    for ss in (True, False):
        for n in (5, 20):
            x, k = ggr(px, n, ss)
            print(f"GGR {'same-sector' if ss else 'any-pair  '} top{n:<2} ({k} trades): " + " | ".join(f"{p}: {stats(x[a:b], spy)}" for p, (a, b) in per.items()))
    res = named(px)
    allp = pd.concat([v[0] for v in res.values()], axis=1).mean(axis=1)
    print("NAMED pairs equal-weight: " + " | ".join(f"{p}: {stats(allp[a:b], spy)}" for p, (a, b) in per.items()))
    for nm, (x, k) in res.items():
        print(f"  {nm:<10} {k:3d} trades  " + " | ".join(f"{p}: {stats(x[a:b])}" for p, (a, b) in per.items()))
