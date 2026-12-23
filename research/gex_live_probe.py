"""research/gex_live_probe.py -- smoke test of live_condor.gex_signal on the next SPXW expiry (Dec 22). Read-only."""
import os, sys, json, datetime as dt, urllib.request, urllib.parse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "automation"))
import live_condor as LC
tok = os.environ["TRADIER_SANDBOX_TOKEN"]
q = json.load(urllib.request.urlopen(urllib.request.Request("https://sandbox.tradier.com/v1/markets/quotes?symbols=SPX", headers={"Authorization": f"Bearer {tok}", "Accept": "application/json"}), timeout=30))
spx = float(q["quotes"]["quote"]["last"])
d = dt.date(2026, 12, 23)
g, n = LC.gex_signal(d, spx)
print(f"::notice::gex_signal OK: SPX {spx:.2f}, expiry {d}: NET_GEX {g:+.3f} over {n} strikes (cut {LC.GEX_CUT:+.3f} -> {'SKIP' if g < LC.GEX_CUT else 'trade'})")
