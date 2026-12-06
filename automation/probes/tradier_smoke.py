"""
Tradier SANDBOX plumbing test for the XSP condor (paper; delayed data). Public log: statuses and shapes only.
1 profile/account/balances  2 XSP expirations + today's (or next) chain  3 build the live rule's condor (nearest
strikes to spot -/+ 1 implied move, $1 wings)  4 preview  5 place at a credit far above the mid (should NOT fill) ->
status -> cancel  6 place at a marketable credit (natural) -> wait for fill -> positions  7 close it (buy back).
"""
import datetime as dt, os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from automation.brokers.tradier import Tradier

say = lambda m: print(f"::notice::{m}")
t = Tradier("sandbox")
say(f"account ok ({len(t.account)} chars); balance fields: {sorted(t.balances())[:12]}")
exps = t.expirations("XSP")
say(f"XSP expirations: {exps[:5]}")
exp = exps[0]
C = t.chain("XSP", exp)
ks = sorted({k for (_, k) in C})
say(f"chain {exp}: {len(C)} contracts, strikes {ks[0]}-{ks[-1]}, roots {sorted({v['root'] for v in C.values()})}")
mids = {(ty, k): (v["bid"] + v["ask"]) / 2 for (ty, k), v in C.items() if v["ask"] > 0}
par = [k + mids[("C", k)] - mids[("P", k)] for k in ks if ("C", k) in mids and ("P", k) in mids]
spot = statistics.median(sorted(par, key=lambda x: 0)[:]) if par else None
atm = min(ks, key=lambda k: abs(k - spot))
move = mids[("C", atm)] + mids[("P", atm)]
ps = min((k for k in ks if k < spot), key=lambda k: abs(k - (spot - move)))
cs = min((k for k in ks if k > spot), key=lambda k: abs(k - (spot + move)))
legs = [(C[("P", ps - 1)]["symbol"], "buy_to_open", 1), (C[("P", ps)]["symbol"], "sell_to_open", 1),
        (C[("C", cs)]["symbol"], "sell_to_open", 1), (C[("C", cs + 1)]["symbol"], "buy_to_open", 1)]
bid = lambda ty, k: C[(ty, k)]["bid"]; ask = lambda ty, k: C[(ty, k)]["ask"]
nat = bid("P", ps) + bid("C", cs) - ask("P", ps - 1) - ask("C", cs + 1)
mid = mids[("P", ps)] + mids[("C", cs)] - mids[("P", ps - 1)] - mids[("C", cs + 1)]
say(f"spot~{spot:.2f} move {move:.2f} -> {ps}/{cs} $1 wings; natural {nat:.2f} mid {mid:.2f} (sandbox data is delayed)")
pv = t.multileg("XSP", legs, max(mid, 0.05), preview=True)
say(f"preview: {({k: pv.get(k) for k in ('status', 'result', 'strategy', 'cost', 'fees', 'margin_change', 'commission') if k in pv})}")
if os.environ.get("SMOKE_MODE") == "preview":
    say("preview-only mode (market closed): stopping before any order is placed"); sys.exit(0)
o = t.multileg("XSP", legs, 0.95, tag="smoke-nofill")
oid = o.get("id"); time.sleep(3)
say(f"far-limit order: placed {o.get('status')} -> {t.order(oid).get('status')}")
t.cancel(oid); time.sleep(2)
say(f"after cancel: {t.order(oid).get('status')}")
o = t.multileg("XSP", legs, max(round(nat, 2), 0.01), tag="smoke-fill")
oid = o.get("id")
for _ in range(20):
    st = t.order(oid); time.sleep(3)
    if st.get("status") in ("filled", "rejected", "canceled", "expired"):
        break
say(f"marketable order: {st.get('status')} avg_fill {st.get('avg_fill_price')} legs {len(Tradier._list(st.get('leg')))}")
pos = {s: q for s, q in t.positions().items() if s.startswith("XSP")}
say(f"positions after fill: {len(pos)} XSP legs, signed qty {sorted(pos.values())}")
if pos:
    close = [(s, "buy_to_close" if q < 0 else "sell_to_close", abs(q)) for s, q in pos.items()]
    c = t.multileg("XSP", close, max(round(mid + 0.10, 2), 0.05), kind="debit", tag="smoke-close")
    time.sleep(10)
    say(f"close order: {t.order(c.get('id')).get('status')}; XSP positions left {len([s for s in t.positions() if s.startswith('XSP')])}")
