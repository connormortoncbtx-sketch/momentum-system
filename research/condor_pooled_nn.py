"""
research/condor_pooled_nn.py -- pre-registered N1 (docs/2026-10_strategy_research.md, Dec 7, 2026): learn "how
abnormal will the move into the close be" from 61 non-SPY instruments' 5-minute paths, then use it as a condor skip
rule on SPY's real-quote condors in 2022-23 and 2024-26, against the live range rule (H).
"""
import os, sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn

RD = os.environ.get("RESEARCH_DATA", "research_data")
FEE = 2.21
torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(max(1, os.cpu_count() or 1))
ENTRIES = {"14:00": 54, "15:00": 66}          # bars from 09:30 up to (not incl.) the entry bar
CUT = {"14:00": 1.4, "15:00": 1.5}            # live range-rule cut-offs


def vix_ratio():
    v = pd.read_parquet(f"{RD}/macro/cboe_VIX.parquet").assign(date=lambda x: pd.to_datetime(x.date)).set_index("date").value.sort_index()
    return (v / v.rolling(20).mean()).shift(1)


def build(sym, vr):
    b = pd.read_parquet(f"{RD}/intraday_liquid/5m_{sym}.parquet")
    b["ts"] = pd.to_datetime(b.ts); b["d"] = b.ts.dt.normalize()
    b["i"] = ((b.ts.dt.hour * 60 + b.ts.dt.minute) - 570) // 5
    b = b[(b.i >= 0) & (b.i < 78)]
    full = b.groupby("d").i.count(); keep = full.index[full == 78]
    b = b[b.d.isin(keep)]
    O = b.pivot(index="d", columns="i", values="open").values; H = b.pivot(index="d", columns="i", values="high").values
    L = b.pivot(index="d", columns="i", values="low").values; C = b.pivot(index="d", columns="i", values="close").values
    days = np.array(sorted(keep), dtype="datetime64[ns]")
    o, cl = O[:, 0], C[:, -1]
    rng = (H.max(1) - L.min(1)) / o
    rng20 = pd.Series(rng).shift(1).rolling(20, min_periods=15).mean().values
    prevc = np.r_[np.nan, cl[:-1]]
    out = {}
    for et, n in ENTRIES.items():
        P = O[:, n]                                              # price at entry = open of the entry bar
        mv = np.abs(cl - P) / P
        m20 = pd.Series(mv).shift(1).rolling(20, min_periods=15).mean().values
        y = np.log((mv + 1e-5) / (m20 + 1e-5))
        r = np.diff(np.c_[o, C[:, :n]], axis=1) / np.c_[o, C[:, :n - 1]] / rng20[:, None]
        hl = (H[:, :n] - L[:, :n]) / o[:, None] / rng20[:, None]
        X = np.stack([r, hl], 1)                                 # (days, 2, n); the bar files carry no volume
        rso = (H[:, :n].max(1) - L[:, :n].min(1)) / o / rng20
        gap = (o / prevc - 1) / rng20
        wd = pd.to_datetime(days).weekday.values
        vx = pd.Series(vr).reindex(pd.to_datetime(days)).values
        S = np.c_[rso, gap, vx, np.eye(5)[np.clip(wd, 0, 4)]]
        ok = np.isfinite(y) & np.isfinite(X).all((1, 2)) & np.isfinite(S).all(1)
        out[et] = dict(X=X[ok].astype(np.float32), S=S[ok].astype(np.float32), y=y[ok].astype(np.float32),
                       d=days[ok], rso=rso[ok], sym=sym)
    return out


class Net(nn.Module):
    def __init__(self, ns):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(2, 32, 5, padding=2), nn.ReLU(), nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(),
                               nn.AdaptiveAvgPool1d(4))
        self.h = nn.Sequential(nn.Linear(32 * 4 + ns, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x, s):
        return self.h(torch.cat([self.c(x).flatten(1), s], 1)).squeeze(1)


def fit(tr, va, epochs=12):
    net = Net(tr["S"].shape[1]); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xt, St, yt = map(torch.tensor, (tr["X"], tr["S"], tr["y"])); Xv, Sv, yv = map(torch.tensor, (va["X"], va["S"], va["y"]))
    best, state = 1e9, None
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(yt))
        for i in range(0, len(perm), 512):
            j = perm[i:i + 512]; opt.zero_grad()
            loss = nn.functional.huber_loss(net(Xt[j], St[j]), yt[j]); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            lv = nn.functional.huber_loss(net(Xv, Sv), yv).item()
        if lv < best:
            best, state = lv, {k: v.clone() for k, v in net.state_dict().items()}
        print(f"   epoch {ep} val huber {lv:.4f}", flush=True)
    net.load_state_dict(state); net.eval()
    return net, best


def cat(parts):
    return {k: np.concatenate([p[k] for p in parts]) if k != "sym" else None for k in ("X", "S", "y", "d", "rso")}


def main():
    t0 = time.time()
    vr = vix_ratio()
    syms = sorted(f[3:-8] for f in os.listdir(f"{RD}/intraday_liquid") if f.startswith("5m_"))
    data = {s: build(s, vr) for s in syms}
    print(f"built {len(syms)} instruments in {time.time() - t0:.0f}s")
    O = pd.read_parquet(f"{RD}/results/options_series_daily.parquet")
    O = O[(O.und == "SPY") & (O.struct == "condor") & (O.wing == 0) & (O.exit == "hold")]; O["d"] = pd.to_datetime(O.d)
    res = []
    for et, k in (("14:00", 1.0), ("15:00", 0.5)):
        sel = lambda lo, hi: cat([{**v, "X": v["X"][m], "S": v["S"][m], "y": v["y"][m], "d": v["d"][m], "rso": v["rso"][m]}
                                  for s, dd in data.items() if s != "SPY" for v in [dd[et]]
                                  for m in [(v["d"] >= np.datetime64(lo)) & (v["d"] <= np.datetime64(hi))]])
        tr, va = sel("2017-01-01", "2021-12-31"), sel("2022-01-01", "2023-12-31")
        print(f"{et}: train {len(tr['y'])} instrument-days, validation {len(va['y'])}")
        net, vloss = fit(tr, va)
        # in-model baseline: linear fit on range-so-far alone
        A = np.c_[np.ones(len(tr["rso"])), tr["rso"]]; coef = np.linalg.lstsq(A, tr["y"], rcond=None)[0]
        with torch.no_grad():
            pv = net(torch.tensor(va["X"]), torch.tensor(va["S"])).numpy()
        lin_v = coef[0] + coef[1] * va["rso"]
        ic_nn = pd.Series(pv).corr(pd.Series(va["y"]), method="spearman"); ic_lin = pd.Series(lin_v).corr(pd.Series(va["y"]), method="spearman")
        print(f"   validation rank-corr with the real late move: model {ic_nn:.3f} vs range-only line {ic_lin:.3f}")
        thr = np.quantile(pv, 0.90)
        os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "n1"), exist_ok=True)
        np.savez(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "n1", f"n1_{et[:2]}.npz"),
                 thr=thr, n=ENTRIES[et], **{k.replace(".", "_"): v.numpy() for k, v in net.state_dict().items()})
        np.save(f"/tmp/n1_check_{et[:2]}.npy", np.c_[pv[:50], va["S"][:50]])
        np.save(f"/tmp/n1_checkX_{et[:2]}.npy", va["X"][:50])
        spy = data["SPY"][et]
        with torch.no_grad():
            ps = net(torch.tensor(spy["X"]), torch.tensor(spy["S"])).numpy()
        P = pd.DataFrame({"d": pd.to_datetime(spy["d"]), "pred": ps, "rso": spy["rso"], "y": spy["y"]}).set_index("d")
        ror = O[(O.entry == et) & (O.k == k)].set_index("d").ror - FEE / 160
        X = P.join(ror.rename("ror"), how="inner")
        for per, lo, hi in (("2022-23", "2022", "2023-12-31"), ("2024-26", "2024", "2026-12-31")):
            y = X[(X.index >= lo) & (X.index <= hi)]
            Hs, Ms = y.rso >= CUT[et], y.pred >= thr
            gr = lambda r: (np.exp(np.log1p(0.15 * r).mean() * 252) - 1) * 100
            bl = lambda r: (0.15 * r <= -0.10).mean() * 100
            for name, skip in (("none", pd.Series(False, y.index)), ("H (live)", Hs), ("M", Ms), ("M+H", Hs | Ms)):
                r = y.ror.where(~skip, 0.0)
                res.append(dict(slot=et, period=per, rule=name, skipped=int(skip.sum()), growth=gr(r), days_loss10=bl(r),
                                mean_skipped=y.ror[skip].mean() * 100 if skip.any() else np.nan,
                                spy_rankcorr_model=pd.Series(y.pred).corr(y.y, method="spearman")))
    R = pd.DataFrame(res)
    pd.set_option("display.width", 220)
    print(R.round(3).to_string(index=False))
    H = R[R.rule == "H (live)"].set_index(["slot", "period"])
    ok = {}
    for rule in ("M", "M+H"):
        x = R[R.rule == rule].set_index(["slot", "period"])
        ok[rule] = bool(((x.growth > H.growth) & (x.days_loss10 < H.days_loss10)).all())
    print("PASS (all four cells, growth AND fewer 10% loss days):", ok)
    R.to_csv(f"{RD}/results/condor_pooled_nn.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
