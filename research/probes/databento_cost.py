"""Probe (Dec 19): FREE Databento cost estimate for XSP option quotes at the 1pm-CT entry (14:00-14:02 ET), per day.
Uses metadata.get_cost only (no data is bought). OPRA.PILLAR, schema cbbo-1m (best bid/offer each minute), parent
symbology XSP.OPT. Samples a few days, extrapolates to the ThetaData gap (Jul 2024 - Apr 2026) + validation months."""
import os, datetime as dt
import databento as db
c = db.Historical(os.environ["DATABENTO_API_KEY"])
def cost(day, sch="cbbo-1m", sym="XSP.OPT", start="18:00", end="18:03"):
    # 14:00-14:03 ET = 18:00-18:03 UTC in EDT, 19:00-19:03 in EST
    est = day.month in (1, 2, 12) or (day.month == 3 and day.day < 10) or (day.month == 11 and day.day > 3)
    h = 19 if est else 18
    s = dt.datetime(day.year, day.month, day.day, h, 0); e = s + dt.timedelta(minutes=3)
    return c.metadata.get_cost(dataset="OPRA.PILLAR", schema=sch, symbols=[sym], stype_in="parent", start=s.isoformat(), end=e.isoformat())
print("::notice::account: datasets OPRA.PILLAR schemas: " + ", ".join(c.metadata.list_schemas("OPRA.PILLAR")))
samples = [dt.date(2024, 8, 7), dt.date(2025, 2, 12), dt.date(2025, 10, 15), dt.date(2026, 3, 11)]
cs = []
for d in samples:
    for sch in ("cbbo-1m", "tbbo"):
        try:
            v = cost(d, sch); print(f"::notice::{d} {sch} XSP.OPT 14:00-14:03 ET: ${v:.4f}")
            if sch == "cbbo-1m": cs.append(v)
        except Exception as ex:
            print(f"::notice::{d} {sch}: ERROR {str(ex)[:200]}")
try:
    print(f"::notice::{dt.date(2024, 8, 7)} cbbo-1m XSP.OPT whole session: ${c.metadata.get_cost(dataset='OPRA.PILLAR', schema='cbbo-1m', symbols=['XSP.OPT'], stype_in='parent', start='2024-08-07T13:30', end='2024-08-07T20:00'):.4f}")
except Exception as ex:
    print(f"::notice::whole session: ERROR {str(ex)[:200]}")
if cs:
    per = sum(cs) / len(cs)
    print(f"::notice::avg per day (1pm window) ${per:.4f} -> gap Jul 2024-Apr 2026 (~460 days) ~${per*460:.2f}; "
          f"+ 60 validation days ~${per*60:.2f}; + the 3pm-ET minute too would double it")
