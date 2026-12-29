"""research/db_weekly_cost.py -- free cost check (Dec 29): weekly condors need the WHOLE chain (cached pulls kept only
same-day expiries). One 1-minute cbbo snapshot at Monday 14:00 ET (entry) and Friday 15:30 ET (SPY early close before
expiry; also a mark for index weeklies), Apr 2023 - Dec 2026. No data bought."""
import os, pandas as pd, databento as dbn
C = dbn.Historical(os.environ["DATABENTO_API_KEY"])
mons = pd.date_range("2023-04-03", "2026-12-21", freq="W-MON"); fris = mons + pd.Timedelta(days=4)
for par in ("XSP.OPT", "SPXW.OPT", "SPY.OPT"):
    for lab, days, t in (("Mon 14:00", mons, "14:00"), ("Fri 15:30", fris, "15:30")):
        smp = list(days[:: max(1, len(days) // 8)][:8]); c = []
        for d in smp:
            s = pd.Timestamp(f"{d:%Y-%m-%d} {t}", tz="America/New_York").tz_convert("UTC")
            try:
                c.append(C.metadata.get_cost(dataset="OPRA.PILLAR", schema="cbbo-1m", symbols=[par], stype_in="parent", start=s.isoformat(), end=(s + pd.Timedelta(minutes=1)).isoformat()))
            except Exception as ex:
                print(f"::notice::{par} {lab} {d:%Y-%m-%d}: {str(ex)[:100]}")
        if c:
            print(f"::notice::{par} {lab}: ~${sum(c)/len(c):.3f}/pull x {len(days)} weeks = ~${sum(c)/len(c)*len(days):.2f}")
