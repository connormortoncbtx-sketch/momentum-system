"""research/db_trades_cost.py -- free cost check (Dec 23): Databento OPRA same-day SPXW trade data 09:30-14:00 ET for the
intraday-flow gamma test. Schemas: trades (trade prints only) and tbbo (each trade + the quote at that instant, which is
what buy/sell classification needs). No data bought."""
import os, pandas as pd, databento as dbn
C = dbn.Historical(os.environ["DATABENTO_API_KEY"])
days = pd.bdate_range("2023-03-28", "2026-12-18")
smp = list(days[:: max(1, len(days) // 10)][:10])
for schema in ("ohlcv-1m", "ohlcv-1h"):
    c = []
    for d in smp:
        s = pd.Timestamp(f"{d:%Y-%m-%d} 09:30", tz="America/New_York").tz_convert("UTC"); e = pd.Timestamp(f"{d:%Y-%m-%d} 14:00", tz="America/New_York").tz_convert("UTC")
        try:
            c.append(C.metadata.get_cost(dataset="OPRA.PILLAR", schema=schema, symbols=["SPXW.OPT"], stype_in="parent", start=s.isoformat(), end=e.isoformat()))
        except Exception as ex:
            print(f"::notice::{schema} {d:%Y-%m-%d}: {str(ex)[:120]}")
    if c:
        print(f"::notice::SPXW {schema} 09:30-14:00: sample days ${min(c):.2f}..${max(c):.2f}, mean ${sum(c)/len(c):.2f}/day -> all {len(days)} days ~${sum(c)/len(c)*len(days):.0f}; "
              f"2025-26 only (~{len(days[days >= '2025-01-01'])} days) ~${sum(c)/len(c)*len(days[days >= '2025-01-01']):.0f}; every 4th day ~${sum(c)/len(c)*len(days)/4:.0f}")
