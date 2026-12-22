"""research/db_oi_cost.py -- free cost check (Dec 22): Databento OPRA 'statistics' (open interest) for same-day XSP and
SPXW, one day and the whole 2023-03..2026-12 range. No data bought."""
import os, databento as dbn
C = dbn.Historical(os.environ["DATABENTO_API_KEY"])
for par in ("XSP.OPT", "SPXW.OPT"):
    for lab, s, e in (("one day", "2026-12-18T09:00", "2026-12-18T14:00"), ("2023-03-28..2026-12-18 pre-open window x all days", "2023-03-28", "2026-12-19")):
        try:
            c = C.metadata.get_cost(dataset="OPRA.PILLAR", schema="statistics", symbols=[par], stype_in="parent", start=s, end=e)
            print(f"::notice::{par} statistics {lab}: ${c:.2f}")
        except Exception as ex:
            print(f"::notice::{par} {lab}: {str(ex)[:150]}")
