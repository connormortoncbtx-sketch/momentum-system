"""Probe (Dec 22): which recent OPRA dates can this Databento account read? (fill check got 403 license_not_found)"""
import os, databento as db
C = db.Historical(os.environ["DATABENTO_API_KEY"])
try:
    print(f"::notice::OPRA.PILLAR dataset range: {C.metadata.get_dataset_range(dataset='OPRA.PILLAR')}")
except Exception as e:
    print(f"::notice::dataset range: ERROR {str(e)[:200]}")
for d in ("2026-10-20", "2026-11-17", "2026-12-01", "2026-12-15", "2026-12-18", "2026-12-21"):
    kw = dict(dataset="OPRA.PILLAR", schema="cbbo-1m", symbols=["XSP.OPT"], stype_in="parent", start=f"{d}T19:00", end=f"{d}T19:01")
    try:
        n = len(C.timeseries.get_range(**kw).to_df())
        print(f"::notice::{d}: OK, {n} rows")
    except Exception as e:
        print(f"::notice::{d}: {str(e)[:160]}")
