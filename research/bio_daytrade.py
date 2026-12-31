"""
research/bio_daytrade.py -- day-trading good biotech news (Dec 30, 2026; Connor: "get in and get out ... ride a day trade wave?").
PRE-REGISTERED. Events: 8-Ks already read by Claude (Oct study; 2023 - Sep 2026), biotech/medtech (SIC 283x, 384x, 873x),
event type clinical_positive or regulatory_approval, direction >= +1.
Trade: buy at the FIRST regular-session open after the filing is public, sell at that day's close (ab_oc0 = open-to-close
return minus IWM's). Cost 0.8% round trip (spreads are wide on news days).
PASS (both 2023-24 and 2025-26): mean after cost >= +1% per trade, t >= 2, median > 0.
Reported, not judged: the strong-news subset (direction +2), the big-gap subset (gap >= 10%), and the next-day return.
"""
import numpy as np, pandas as pd
RD = "/tmp/claude-0/rdata/rd"
E = pd.concat([pd.read_parquet(f"{RD}/{d}/events.parquet") for d in ("llm", "llm_full/part0", "llm_full/part1")]).drop_duplicates("accession")
J = pd.concat([pd.read_parquet(f"{RD}/{d}/judgements.parquet") for d in ("llm", "llm_full/part0", "llm_full/part1")]).drop_duplicates("accession")
A = E.merge(J, on="accession"); A["fd"] = pd.to_datetime(A.filing_date)
B = A[A.sic.astype(str).str[:3].isin(["283", "384", "873"]) & A.event_type.isin(["clinical_positive", "regulatory_approval"]) & (A.direction >= 1)].dropna(subset=["ab_oc0"])
B = B.assign(r=B.ab_oc0 - 0.008)
def line(z, lab):
    t = z.r.mean() / z.r.std() * np.sqrt(len(z))
    return (f"{lab}: n {len(z)} | gap at the open {z.gap.mean()*100:+.1f}% (median {z.gap.median()*100:+.1f}%) | open->close after cost "
            f"{z.r.mean()*100:+.2f}% (t {t:.1f}), median {z.r.median()*100:+.2f}%, win {(z.r > 0).mean():.0%} | next day {z.ab_1.mean()*100:+.2f}%"), t
ok = True
for lab, sel in (("2023-24", B.fd.dt.year <= 2024), ("2025-26", B.fd.dt.year >= 2025)):
    z = B[sel]; s, t = line(z, lab); print(s)
    ok &= z.r.mean() >= 0.01 and t >= 2 and z.r.median() > 0
    for sub, m in (("  strong news (+2)", z.direction >= 2), ("  big gap (>= 10%)", z.gap >= 0.10), ("  no gap (< 2%)", z.gap.abs() < 0.02)):
        if m.sum() >= 10: print(line(z[m], sub)[0])
print("DECISION:", "PASSES" if ok else "fails")
