"""
automation/forward_check.py -- two forward checks agreed Dec 18, 2026 (Connor: "First two are fine"), reported in the
weekly condor stake report and runnable on their own.

1 GAP TRACKER. Connor's thesis: XSP may be about to price like SPY (retail flow arriving now that index options are on
  broker APIs), which would bring the SPY-sized edge to XSP. History (ThetaData 2019-2026, and all 26 December 2026 entry
  minutes) says XSP's implied move sits ~12-15% BELOW SPY's. This reads the chain logger's snapshots (Alpaca indicative
  feed; in December it read -11.5% vs ThetaData's -13.6%, so it tracks well) at the live entry minutes 14:00 and 15:00 ET:
  gap = XSP ATM straddle / spot vs SPY's, as a %.
  PRE-REGISTERED trigger: the daily median gap above -5% on 20 consecutive logged trading days -> "thesis confirmed,
  revisit XSP sizing" (re-test with fresh quotes before acting).

2 FORWARD TEST. From Dec 18, 2026 the live account runs XSP on the 1pm-CT (14:00 ET) slot only, 1 contract
  (CONDOR_SLOTS=14, CONDOR_STAKE_PCT=5 -- set by Connor). PRE-REGISTERED rule: after 40 settled live trades, if the average
  return on risk AFTER fees (the ledger's reconciled "ror") is above +3% per trade -> scale up (re-run the stake report);
  otherwise stop XSP and wait for SPX size. Before 40 trades: report only, no decision.
"""
import glob, json, re, statistics as stt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "2026-12-18"
N_DECIDE, BAR = 40, 0.03
GAP_TRIGGER, GAP_DAYS = -5.0, 20


def gap_series():
    import pandas as pd
    fs = sorted(f for f in glob.glob(str(ROOT / "data/chain_log/*.csv.gz")) if re.search(r"/\d{4}-\d\d-\d\d\.csv\.gz$", f))
    if not fs:
        return None
    d = pd.concat(pd.read_csv(f, usecols=["date", "time", "und", "spot", "straddle_mid"]) for f in fs)
    d = d.drop_duplicates(["date", "time", "und"])
    d = d[d.time.isin(["14:00", "15:00"]) & d.und.isin(["SPY", "XSP"])]
    d["mv"] = d.straddle_mid / d.spot
    p = d.pivot_table(index=["date", "time"], columns="und", values="mv").dropna()
    p["gap"] = (p.XSP / p.SPY - 1) * 100
    return p.gap.groupby(level=0).median()


def gap_lines():
    g = gap_series()
    if g is None or not len(g):
        return ["XSP pricing gap: no chain snapshots yet"]
    last = g.tail(GAP_DAYS)
    streak = 0
    for v in reversed(list(g)):
        if v > GAP_TRIGGER:
            streak += 1
        else:
            break
    hit = streak >= GAP_DAYS
    return [f"XSP pricing vs SPY (implied move at entry): last {len(last)} days median {last.median():+.1f}% "
            f"(history -12 to -15%; latest day {g.iloc[-1]:+.1f}%) | days in a row above {GAP_TRIGGER:.0f}%: {streak}/{GAP_DAYS}"
            + (" -> TRIGGER: thesis confirmed, re-test XSP with fresh quotes" if hit else "")]


def forward_lines():
    p = ROOT / "data/live_condor_ledger.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    r = [x["ror"] for x in rows if "ror" in x and x.get("date", "") >= START]
    if not r:
        return [f"XSP forward test (1pm CT slot, 1 contract, from {START}): no settled trades yet"]
    avg = sum(r) / len(r)
    line = (f"XSP forward test: {len(r)}/{N_DECIDE} settled trades, average {avg * 100:+.1f}% of risk per trade after fees "
            f"(bar {BAR * 100:+.0f}%), median {stt.median(r) * 100:+.1f}%, wins {sum(x > 0 for x in r)}/{len(r)}")
    if len(r) >= N_DECIDE:
        line += " -> DECISION: " + ("SCALE UP (re-run the stake report)" if avg > BAR else "STOP XSP, wait for SPX size")
    return [line]


def report():
    return gap_lines() + forward_lines()


if __name__ == "__main__":
    for l in report():
        print("::notice::" + l)
