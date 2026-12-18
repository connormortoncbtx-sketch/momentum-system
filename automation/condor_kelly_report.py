"""
automation/condor_kelly_report.py -- weekly stake monitor for the live XSP condor (Dec 1, 2026; Connor: "continually
monitor the data including our real fills to determine precisely what the upper limit of stake % is").

From data/live_condor_ledger.jsonl (ratios only):
  * settled days: return on the amount at risk ("ror"), both slots combined
  * entries: fill credit vs the logged natural and mid credit (fill quality, in cents and % of the width)
Then the growth-optimal ("Kelly") stake:
  live      f* = argmax mean log(1 + f * ror) on the live days; bootstrap (2,000 resamples) for its uncertainty
  backtest  PRIOR = 0.32: growth-optimal TOTAL stake for the two-slot book, net of fees, real quotes 2018-26 (Dec 4;
            0.20 on 2018-23 alone, 0.46 on 2024-26). Was 0.37 (2pm condor alone, before fees).
  blended   w * live_median + (1 - w) * PRIOR, w = n / (n + 60)  -- live data takes over as trades accumulate
  CEILING   the blended value using the live 20th-percentile instead of the median (the "don't go above" number)
  SUGGESTED stake = 0.75 x CEILING, no other bounds (Dec 5, Connor: report what's correct, not capped). A change of
            more than 5 points from the current stake is FLAGGED for a data check before acting, not blocked.
Notes: Kelly from few trades is noisy and is dominated by the rare full-loss days -- the blend and the 20th percentile
are deliberately conservative. The suggestion is reported only; the stake changes only when Connor edits
CONDOR_STAKE_PCT. Output: phone summary + data/condor_kelly.json (ratios only, public repo).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
LEDGER = ROOT / "data" / "live_condor_ledger.jsonl"
OUT = ROOT / "data" / "condor_kelly.json"
PRIOR, PRIOR_N = 0.32, 60   # PRIOR: net-of-fees two-slot optimum 2018-26 (see docstring)
FS = np.linspace(0.01, 1.0, 100)


def kelly(r):
    g = [np.mean(np.log1p(np.maximum(f * r, -0.9999))) for f in FS]
    return float(FS[int(np.argmax(g))]), float(max(g))


def main():
    rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []
    r = np.array([x["ror"] for x in rows if "ror" in x], dtype=float)
    fills = [x for x in rows if x.get("mode") == "yes" and x.get("credit_frac") is not None]
    n = len(r)
    cur = float(os.environ.get("CONDOR_STAKE_PCT") or 30) / 100
    res = dict(n_settled_days=n, prior=PRIOR)
    if n:
        res.update(win_rate=float((r > 0).mean()), mean_ror=float(r.mean()), worst_ror=float(r.min()),
                   full_loss_days=int((r <= -0.9).sum()))
    if fills:
        vs_nat = [x["credit_frac"] - x["credit_frac_natural"] for x in fills if x.get("credit_frac_natural") is not None]
        vs_mid = [x["credit_frac"] - x["credit_frac_mid"] for x in fills if x.get("credit_frac_mid") is not None]
        res.update(n_fills=len(fills), fill_vs_natural_c=float(np.mean(vs_nat) * 100) if vs_nat else None,
                   fill_vs_mid_c=float(np.mean(vs_mid) * 100) if vs_mid else None)
    if n >= 5:
        k_live, g_live = kelly(r)
        rng = np.random.default_rng(0)
        boot = np.array([kelly(rng.choice(r, n))[0] for _ in range(2000)])
        lo, med, hi = np.percentile(boot, [20, 50, 80])
        w = n / (n + PRIOR_N)
        blended = w * med + (1 - w) * PRIOR
        ceiling = w * lo + (1 - w) * PRIOR
        suggest = float(0.75 * ceiling)
        res.update(kelly_live=k_live, kelly_boot_p20=float(lo), kelly_boot_median=float(med), kelly_boot_p80=float(hi),
                   live_weight=w, kelly_blended=float(blended), ceiling=float(ceiling), suggested_stake=suggest)
    else:
        res.update(note="fewer than 5 settled days -- using the backtest prior only", ceiling=PRIOR,
                   suggested_stake=0.75 * PRIOR)
    OUT.write_text(json.dumps(res, indent=1))
    pc = lambda v: f"{v * 100:.0f}%" if isinstance(v, float) else "n/a"
    lines = [f"Settled days: {n}" + (f" | win rate {pc(res['win_rate'])}, mean {res['mean_ror'] * 100:+.1f}% of risk, "
                                     f"worst {res['worst_ror'] * 100:+.0f}%, full losses {res['full_loss_days']}" if n else "")]
    if fills:
        lines.append(f"Fills: {len(fills)} | vs worst quoted price {res['fill_vs_natural_c']:+.1f}c, vs midpoint "
                     f"{res['fill_vs_mid_c']:+.1f}c (per $1 of width)")
    if n >= 5:
        lines.append(f"Growth-optimal stake: live {pc(res['kelly_live'])} (80% range {pc(res['kelly_boot_p20'])}-"
                     f"{pc(res['kelly_boot_p80'])}), backtest {pc(PRIOR)}, blended {pc(res['kelly_blended'])} "
                     f"(live weight {res['live_weight'] * 100:.0f}%)")
    lines.append(f"CEILING (don't exceed): {pc(res['ceiling'])} | suggested stake: {pc(res['suggested_stake'])} | "
                 f"current CONDOR_STAKE_PCT: {pc(cur)}")
    if abs(res["suggested_stake"] - cur) > 0.05:
        lines.append(f"FLAG: suggestion differs from the current stake by {abs(res['suggested_stake'] - cur) * 100:.0f} points -- "
                     f"check the settled results look right before changing it")
    try:                                                   # Dec 16: edge in plain probability (O1)
        from automation.odds_log import report as odds_report
        lines += odds_report(lines_only=True)
    except Exception as e:
        print(f"odds calibration unavailable: {e}")
    try:                                                   # Dec 18: XSP pricing-gap tracker + forward test (forward_check.py)
        from automation.forward_check import report as fwd_report
        lines += fwd_report()
    except Exception as e:
        print(f"forward check unavailable: {e}")
    msg = "\n".join(lines)
    print(msg)
    print("::notice::condor stake report: " + msg.replace("\n", " || "))
    try:
        from automation.notifier import notify_success
        notify_success("Weekly condor stake report", msg)
    except Exception as e:
        print(f"notify failed: {e}")


if __name__ == "__main__":
    main()
