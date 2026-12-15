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
    # diagnose without revealing the keys: whitespace, key type (live keys start AK, paper keys PK), paper endpoint
    print(f"::error::friend {n}: the keys were rejected by the LIVE API ({str(e)[:60]})")
    print(f"::notice::friend {n}: key id has surrounding spaces/newlines: {K != K.strip()}; secret has them: {S != S.strip()}")
    print(f"::notice::friend {n}: key id type: {'LIVE (AK...)' if K.strip().startswith('AK') else 'PAPER (PK...)' if K.strip().startswith('PK') else 'unrecognised prefix'}; key id length {len(K.strip())}, secret length {len(S.strip())}")
    rk, rs = os.environ.get("REF_K", "").strip(), os.environ.get("REF_S", "").strip()
    if rk:
        print(f"::notice::friend {n}: for comparison, the MAIN account's working live pair has key id length {len(rk)}, secret length {len(rs)}")
    try:
        r = urllib.request.urlopen(urllib.request.Request("https://paper-api.alpaca.markets/v2/account",
                                   headers={"APCA-API-KEY-ID": K.strip(), "APCA-API-SECRET-KEY": S.strip()}), timeout=30)
        print(f"::notice::friend {n}: these keys WORK on the PAPER API -> they're paper keys; generate keys on the LIVE dashboard")
    except Exception:
        try:
            urllib.request.urlopen(urllib.request.Request("https://api.alpaca.markets/v2/account",
                                   headers={"APCA-API-KEY-ID": K.strip(), "APCA-API-SECRET-KEY": S.strip()}), timeout=30)
            print(f"::notice::friend {n}: keys WORK once spaces are trimmed -> re-enter the secrets without spaces/newlines")
        except Exception:
            print(f"::notice::friend {n}: rejected by paper and live -> key/secret mismatch or regenerated; generate a fresh live pair")
    sys.exit(1)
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
