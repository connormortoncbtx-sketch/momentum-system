"""
research/crowded_strikes.py -- C10 (pre-registered Dec 16 2026): are crowded same-day XSP strikes priced cheaper?
For each logged XSP chain snapshot (14:00 / 15:00 ET), strikes within 2 implied moves of spot:
  cheapness = the strike's implied vol (normal model, from its mid price) minus the average IV of the strikes 1-2 away on each side (same option type),
  crowding  = the strike's volume so far today, ranked within the snapshot.
If the crowd sells the popular strikes down, crowded strikes have NEGATIVE cheapness (rank correlation < 0).
Pass (Feb-Mar review, >= 40 snapshots): mean rank correlation < 0 with t <= -2  ->  pre-register 'sell the less-crowded
neighbour strike' in the counterfactual. Puts and calls separately (sellers concentrate on different sides).
"""
import os, sys, statistics, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "automation"))
import automation.counterfactual as C


def ncdf(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))
def npdf(x): return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def implied_sd(price, S, K, ty):
    """normal-model implied move (price units) to expiry for one option -- IV in points, no time scaling needed."""
    intr = max(0.0, S - K) if ty == "C" else max(0.0, K - S)
    if price <= intr + 0.005: return None
    f = lambda sd: ((S - K) * ncdf((S - K) / sd) + sd * npdf((S - K) / sd)) if ty == "C" else ((K - S) * ncdf((K - S) / sd) + sd * npdf((K - S) / sd))
    lo, hi = 1e-3, 50.0
    for _ in range(60):
        m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) < price else (lo, m)
    return (lo + hi) / 2


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
    for j, i in enumerate(o): r[i] = j
    return r


def spearman(a, b):
    if len(a) < 5: return None
    ra, rb = ranks(a), ranks(b); ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb)); den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


res = {"P": [], "C": []}
for f in sorted(x for x in os.listdir(C.LOG) if x.startswith("strikes_")):
    R = [r for r in C.rows(os.path.join(C.LOG, f)) if r["und"] == "XSP"]
    for t in ("14:00", "15:00"):
        rows = [r for r in R if r["time"] == t]
        Q = {(r["type"], float(r["strike"])): (float(r["bid"] or 0), float(r["ask"] or 0)) for r in rows}
        c = C.condor(Q, 1.0) if Q else None
        if not c: continue
        mid = {k: (b + a) / 2 for k, (b, a) in Q.items() if a > 0}
        ks = [k for k in sorted({x for (_, x) in Q}) if ("C", k) in mid and ("P", k) in mid]
        atm = min(ks, key=lambda k: abs(k - c["spot"])); move = mid[("C", atm)] + mid[("P", atm)]
        for ty in ("P", "C"):
            iv = {}
            for (t2, k), m in mid.items():
                if t2 == ty:
                    v_ = implied_sd(m, c["spot"], k, ty)
                    if v_: iv[k] = v_
            vol = {float(r["strike"]): float(r["day_volume"] or 0) for r in rows if r["type"] == ty}
            near = [k for k in sorted(iv) if abs(k - c["spot"]) <= 2 * move and k in vol]
            ch, cr = [], []
            for k in near:
                nb = [iv[j] for j in (k - 2, k - 1, k + 1, k + 2) if j in iv]
                if len(nb) >= 3:
                    ch.append(iv[k] - statistics.mean(nb)); cr.append(vol[k])
            rho = spearman(cr, ch)
            if rho is not None: res[ty].append((f[8:18], t, rho))
for ty, v in res.items():
    if not v: print(f"{ty}: no data (IV column empty?)"); continue
    rs = [x[2] for x in v]; m = statistics.mean(rs); se = statistics.stdev(rs) / math.sqrt(len(rs)) if len(rs) > 1 else float("nan")
    print(f"{'puts ' if ty == 'P' else 'calls'}: {len(rs)} snapshots, mean rank corr(volume, cheapness) {m:+.3f} (t {m / se:+.1f})  [pass needs <= -2 with >= 40]")
