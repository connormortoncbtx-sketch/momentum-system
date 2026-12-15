"""Read-only readiness check for a friend's condor slot (Dec 15). Public log: yes/no facts only (no dollars).
The balance and details go to the FRIEND's own ntfy channel. Places no orders."""
import json, os, sys, urllib.request, urllib.parse, datetime as dt
sys.path.insert(0, ".")
n = os.environ.get("N", "1")
K, S = os.environ.get("KL", ""), os.environ.get("SL", "")
if not K or not S:
    print(f"::error::friend {n}: secrets ALPACA_FRIEND{n}_KEY / ALPACA_FRIEND{n}_SECRET are not set (or empty)"); sys.exit(1)
H = {"APCA-API-KEY-ID": K, "APCA-API-SECRET-KEY": S}
def get(p, **q):
    return json.loads(urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets" + p + ("?" + urllib.parse.urlencode(q) if q else ""), headers=H), timeout=30).read())
try:
    a = get("/v2/account")
except Exception as e:
    print(f"::error::friend {n}: the keys were rejected by the LIVE API ({str(e)[:80]}) -- paper keys, a typo, or a regenerated secret?"); sys.exit(1)
eq = float(a.get("equity") or 0)
lvl = int(a.get("options_trading_level") or 0); appr = int(a.get("options_approved_level") or 0)
obp = float(a.get("options_buying_power") or 0)
checks = [
    ("live keys accepted", True),
    ("account ACTIVE", a.get("status") == "ACTIVE"),
    ("trading not blocked", not a.get("trading_blocked") and not a.get("account_blocked")),
    ("options level 3 approved (spreads)", appr >= 3),
    ("options level 3 active", lvl >= 3),
    ("funded (equity above $0)", eq > 0),
    ("can afford 1 condor (options buying power >= $100)", obp >= 100),
    ("above the default $180 floor (else set CONDOR_FLOOR_FRIEND%s)" % n, eq >= 180),
]
for name, ok in checks:
    print(f"::notice::friend {n}: {'OK  ' if ok else 'NO  '} {name}")
ch = os.environ.get("NTFY_CHANNEL")
print(f"::notice::friend {n}: ntfy channel secret {'set -- test message sent' if ch else 'NOT set (NTFY_CHANNEL_FRIEND%s)' % n}")
print(f"::notice::friend {n}: CONDOR_LIVE_FRIEND{n} = {os.environ.get('LIVE') or '(unset -> dry run)'}")
if ch:
    from automation.notifier import notify_success
    notify_success("XSP condor: setup check", f"Your account is connected. Equity ${eq:,.2f}, options buying power ${obp:,.2f}, "
                   f"options level {lvl} (approved {appr}).\n" + "\n".join(f"{'OK' if ok else 'NO'} - {nm}" for nm, ok in checks)
                   + "\nThe condor runs at about 1pm and 2pm Central on market days. Until it's switched on, you'll get DRY messages "
                     "showing what it would have traded.")
if not all(ok for nm, ok in checks if "floor" not in nm):
    sys.exit(1)
