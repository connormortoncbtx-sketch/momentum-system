"""Live rules (same shorts) priced from our logged XSP chains with $1 / $2 / $3 / $5 wings, settled at the official
SPX close / 10, filled with the live fill model. Ratios only (return on risk, % of account at a 15% slot stake)."""
import os, sys, datetime as dt, statistics, math
sys.path.insert(0, "."); sys.path.insert(0, "automation")
import automation.counterfactual as C
from automation.fed_calendar import fed_event
LOG = C.LOG; spx = C.spx_closes(); alpha = C.alpha_by_slot(C.live_rows()); FEE = 2.21
res = {w: [] for w in (1, 2, 3, 5)}
print(f"::notice::fill alpha by slot {alpha}")
for f in sorted(x for x in os.listdir(LOG) if x.startswith("strikes_")):
    d = f[8:18]
    if d not in spx: print(f"::notice::{d}: no SPX close"); continue
    S = spx[d] / 10
    R = [r for r in C.rows(os.path.join(LOG, f)) if r["und"] == "XSP"]
    for t, cfg in C.SLOTS.items():
        Q = {(r["type"], float(r["strike"])): (float(r["bid"] or 0), float(r["ask"] or 0)) for r in R if r["time"] == t}
        base = C.condor(Q, cfg["k"]) if Q else None
        if not base: print(f"::notice::{d} {cfg['slot']}: no chain"); continue
        ev = fed_event(dt.date.fromisoformat(d)); tag = f"{d} slot{cfg['slot']}" + (f" [{ev}]" if ev else "")
        ps, cs = base["ps"], base["cs"]; cells = []
        for w in res:
            if not all(k in Q for k in (("P", ps), ("C", cs), ("P", ps - w), ("C", cs + w))): cells.append(f"${w}: n/a"); continue
            bq = lambda t_, x: Q[(t_, x)][0]; aq = lambda t_, x: Q[(t_, x)][1]; mq = lambda t_, x: sum(Q[(t_, x)]) / 2
            nat = bq("P", ps) + bq("C", cs) - aq("P", ps - w) - aq("C", cs + w)
            mid = mq("P", ps) + mq("C", cs) - mq("P", ps - w) - mq("C", cs + w)
            fill = max(0.0, nat + alpha[cfg["slot"]] * (mid - nat))
            loss = min(max(ps - S, 0), w) + min(max(S - cs, 0), w)
            ror = (fill - loss - FEE / 100) / (w - fill)
            res[w].append((d, cfg["slot"], ror, ev)); cells.append(f"${w}: {ror*100:+.0f}%")
        print(f"::notice::{tag} shorts {ps:g}/{cs:g} settle {'inside' if ps <= S <= cs else 'OUTSIDE by ' + format(min(abs(S-ps),abs(S-cs)),'.2f')} | " + " | ".join(cells))
for w, v in res.items():
    tr = [x for x in v if not x[3]]
    acct = math.prod(1 + 0.15 * r for _, _, r, _ in tr) - 1 if tr else 0
    print(f"::notice::${w} wings: {len(tr)} trades (excl. Fed/month-end) avg return on risk {statistics.mean(r for *_, r, _ in tr)*100:+.1f}%, "
          f"worst {min(r for *_, r, _ in tr)*100:+.0f}%, account at 15%/slot {acct*100:+.1f}%")
