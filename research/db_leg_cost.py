"""free cost check (Dec 30): XSP parent chain at 13:00 ET (1 minute) per trading day 2023-04..2026-10, plus 4 legs 13:00-14:00."""
import os, pandas as pd, databento as dbn
C = dbn.Historical(os.environ["DATABENTO_API_KEY"]); days = pd.bdate_range("2023-04-03", "2026-10-16"); smp = list(days[::90][:10]); c = []
for d in smp:
    s = pd.Timestamp(f"{d:%Y-%m-%d} 13:00", tz="America/New_York").tz_convert("UTC")
    try:
        c.append(C.metadata.get_cost(dataset="OPRA.PILLAR", schema="cbbo-1m", symbols=["XSP.OPT"], stype_in="parent", start=s.isoformat(), end=(s + pd.Timedelta(minutes=1)).isoformat()))
    except Exception as ex:
        print("::notice::", d, str(ex)[:80])
print(f"::notice::XSP chain at 13:00: ~${sum(c)/len(c):.4f}/day x {len(days)} days = ~${sum(c)/len(c)*len(days):.2f} (legs 13:00-14:00 add cents)")
