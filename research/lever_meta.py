"""
research/lever_meta.py -- would WATCHING the levers have paid? (Dec 22, 2026; Connor: rolling 12/18/24-month "regime"
windows to spot when a lever turns advantageous). Shared walk-forward scorer used by pin_test.py (SPX, MODE=meta) and
xsp_skip2.py (XSP, MODE=meta).

PRE-REGISTERED flag rule (written before any result): at the start of each month, a lever is ON for that month only if,
using trades BEFORE the month: adding it to the base rule raised growth at the 15% stake over the trailing 12, 18 AND 24
months, AND did not lower it over all history so far. Thresholds are the fixed ones already tested (no re-fitting).
Scored: the meta-strategy (base + whatever is flagged each month) vs the base alone, over the months where a 24-month
window exists; plus how often a flagged month really helped. Verdict: watching "pays" only if the meta-strategy beats the
base by growth AND flagged months help more often than not.
"""
import numpy as np, pandas as pd


def g(x, f=0.15):
    x = x.dropna()
    if len(x) < 2:
        return 0.0
    yrs = max((x.index.max() - x.index.min()).days / 365.25, 0.1)
    return np.expm1(np.log1p(f * x.clip(lower=-1)).sum() / yrs)


def lg(x, f=0.15):
    return float(np.log1p(f * x.dropna().clip(lower=-1)).sum())      # total log growth (window-length independent)


def meta(r, base_skip, levers, label):
    r = r.sort_index(); base_skip = base_skip.reindex(r.index).fillna(False)
    months = pd.period_range(r.index.min().to_period("M"), r.index.max().to_period("M"), freq="M")
    start = r.index.min() + pd.DateOffset(months=24)
    out, flags = [], []
    for m in months:
        m0 = m.to_timestamp()
        if m0 < start:
            continue
        cur = (r.index >= m0) & (r.index < (m + 1).to_timestamp())
        if not cur.any():
            continue
        on = []
        for name, fire in levers.items():
            fire = fire.reindex(r.index).fillna(False); ok = True
            for mo in (12, 18, 24, None):
                past = (r.index < m0) & ((r.index >= m0 - pd.DateOffset(months=mo)) if mo else True)
                b = r[past & ~base_skip]; l = r[past & ~base_skip & ~fire]
                d = lg(l) - lg(b)
                ok &= (d > 0) if mo else (d >= 0)
            if ok:
                on.append(name)
                bm = r[cur & ~base_skip]; lm = r[cur & ~base_skip & ~fire]
                flags.append((m, name, lg(lm) - lg(bm)))
        skip = base_skip.copy()
        for name in on:
            skip |= levers[name].reindex(r.index).fillna(False)
        out.append((m, r[cur & ~base_skip], r[cur & ~skip], on))
    if not out:
        print(f"::notice::META {label}: not enough history for a 24-month window"); return
    B = pd.concat([o[1] for o in out]); M = pd.concat([o[2] for o in out])
    span = f"{out[0][0]}..{out[-1][0]}"
    print(f"::notice::META {label} ({span}, {len(out)} months): base {g(B)*100:+.0f}%/yr ({len(B)} trades) vs watch-and-switch {g(M)*100:+.0f}%/yr ({len(M)} trades)")
    if flags:
        F = pd.DataFrame(flags, columns=["m", "lever", "d"])
        for name, f in F.groupby("lever"):
            print(f"::notice::META {label}   {name}: flagged ON in {len(f)} of {len(out)} months; helped in {(f.d > 0).sum()}, hurt in {(f.d < 0).sum()}, "
                  f"net effect {f.d.sum():+.3f} log-growth")
        print(f"::notice::META {label} months flagged per lever over time: " + "; ".join(f"{o[0]}: {','.join(o[3]) or '-'}" for o in out))
    else:
        print(f"::notice::META {label}: no lever was ever flagged")
    ok = g(M) > g(B) and flags and (pd.DataFrame(flags, columns=['m', 'l', 'd']).d > 0).mean() > 0.5
    print(f"::notice::META {label} VERDICT: watching {'PAYS' if ok else 'does NOT pay'} (pre-registered: beat base AND flagged months help > 50%)")
