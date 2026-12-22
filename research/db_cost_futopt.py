"""Probe (Dec 22): FREE Databento cost checks (no data bought) for (1) CME Micro/E-mini S&P options at the entry
minutes, (2) SPY options at 15:59 ET. Also which schemas GLBX.MDP3 offers and how option products are named."""
import os, databento as db
C = db.Historical(os.environ["DATABENTO_API_KEY"])
def cost(ds, sch, syms, st, en, stype="parent"):
    try:
        return f"${C.metadata.get_cost(dataset=ds, schema=sch, symbols=syms, stype_in=stype, start=st, end=en):.4f}"
    except Exception as e:
        return f"ERROR {str(e)[:140]}"
print("::notice::GLBX.MDP3 schemas: " + ", ".join(C.metadata.list_schemas("GLBX.MDP3")))
day = "2026-12-16"
# definitions for one day (to learn the daily-option product codes); cost only
print(f"::notice::GLBX definition, all symbols, 1 day: {cost('GLBX.MDP3', 'definition', 'ALL_SYMBOLS', day, '2026-12-17', stype='raw_symbol')}")
for par in ("ES.OPT", "MES.OPT", "E1C.OPT", "E3C.OPT", "EW3.OPT", "MW3.OPT", "E3B.OPT", "R3C.OPT"):
    print(f"::notice::{par} cbbo-1m 14:00-14:03 ET: {cost('GLBX.MDP3', 'cbbo-1m', [par], day + 'T19:00', day + 'T19:03')} | "
          f"mbp-1 3 min: {cost('GLBX.MDP3', 'mbp-1', [par], day + 'T19:00', day + 'T19:03')}")
print(f"::notice::SPY.OPT cbbo-1m 15:58-16:00 ET (1 day): {cost('OPRA.PILLAR', 'cbbo-1m', ['SPY.OPT'], day + 'T20:58', day + 'T21:00')}")
print(f"::notice::SPY.OPT cbbo-1m 14:00-14:01 + 15:00-15:01 (1 day, each): {cost('OPRA.PILLAR', 'cbbo-1m', ['SPY.OPT'], day + 'T19:00', day + 'T19:01')}")
