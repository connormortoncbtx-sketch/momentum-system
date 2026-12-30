"""
automation/live_condor.py
=========================
REAL-MONEY same-day XSP iron condor in Connor's live Alpaca account (Connor, Nov 24, 2026: "I want to try this in the
live account"; 1 contract; dry run Wed Nov 25, live from Mon Nov 30).

Trade (the 2pm afternoon condor of docs/2026-10_strategy_research.md, small-account form):
  underlying  XSP (mini-SPX): European, CASH-settled -> no early exercise, no assignment, no overnight shares, so the
              loss is capped at width - credit (the "account goes negative" path of SPY options does not exist)
  entry       slots 13:58-14:30 and 14:58-15:20 ET (CONDOR_SLOTS), same-day expiry (XSP has daily expiries), held to expiry (no stop: hold ~= stop in the
              backtest, and a cash-settled hold avoids paying the spread twice)
  strikes     shorts at the listed strike nearest 1 implied move out (ATM straddle mid at entry; nearest since Dec 3), long wings $1 further out
  skip        on scheduled 2pm-ET Fed releases (FOMC decision and minutes days, automation/fed_calendar.py; Connor,
              Nov 28: rare days whose downside dwarfs the upside -- an insurance rule, weak backtest evidence)
              and on the last trading day of each month (Dec 1, research/condor_calendar_skip.py: worse on month-end
              in all 4 index x period tests, Sharpe up every time; t -1.7 / -3.2 on SPY -- a near-pass with a known
              mechanism, month-end rebalancing orders at the close)
              when SPY's high-low range so far today >= 1.4x its 20-day mean daily range (pre-registered Nov 15 rule,
              top ~10% of days by 2pm: kept 100-118% of the P&L, removed ~1/3 of max-loss trades)
              and when the natural credit is < $0.05 (nothing to sell)
  size        CONDOR_STAKE_PCT (e.g. 30): contracts = floor(pct x equity / today's max loss per contract), at least 1,
              at most the contract cap (automation/tiers.py: max(CONDOR_MAX, equity/$250)); skipped if the max loss per
              contract is outside 40-98% of the width (bad quotes). Without CONDOR_STAKE_PCT: CONDOR_CONTRACTS (default 1).
              Skipped if options buying power can't cover it.
  order       one 4-leg limit at the mid credit, stepping $0.01 toward the live natural every 45 s, never past natural

Modes (GitHub variable CONDOR_LIVE): "yes" places the order; "probe" places an UNFILLABLE order (credit $0.95 on a $1
wide condor) and cancels it, to check Alpaca accepts the order type in this account; anything else = dry run (plan
only). Every mode sends the plan to the phone (ntfy).
Public repo: the Actions log and git get status words and RATIOS only (credit/width, return on risk) -- never dollar
amounts, strikes, quantities or positions. Ledger: data/live_condor_ledger.jsonl (ratios only).
Keys: ALPACA_LIVE_KEY / ALPACA_LIVE_SECRET (trading + quotes), ALPACA_API_KEY / ALPACA_SECRET_KEY (data fallback).
"""
import datetime as dt
import math
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

log = logging.getLogger("live_condor")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
ET = ZoneInfo("America/New_York")
# Dec 9 (Connor): the same rules can run for a second, separate Alpaca account (a friend's) from this repo. Each account
# gets its own ledger (CONDOR_LEDGER), its own keys/ntfy channel (mapped in the workflow) and its own title, so stake,
# tiers and reconcile never mix. Ledgers stay ratios-only like the main one.
LEDGER = ROOT / (os.environ.get("CONDOR_LEDGER") or "data/live_condor_ledger.jsonl")
TITLE = os.environ.get("CONDOR_TITLE") or "Live XSP condor"
TRADE, DATA_API = os.environ.get("ALPACA_TRADE_BASE") or "https://api.alpaca.markets", "https://data.alpaca.markets"
# Dec 30: ALPACA_TRADE_BASE=https://paper-api.alpaca.markets runs this same code in a paper account (Paper 2: 11:00 slot)
UND, PROXY = "XSP", "SPY"
K_MOVE, WING = 1.0, 1.0       # WING: fallback for ledger rows written before Dec 7 (all $1)
# Dec 7 (Connor: get ahead of index drift): wing width is a SHARE OF THE PRICE, not a fixed $1. 0.15% of XSP rounded
# to a whole strike = $1 at today's ~730 and $2 once XSP passes ~1,000 -- so fee drag and the condor's shape stay
# roughly constant as the index rises over the years. Same rule serves SPX later.
WING_PCT = float(os.environ.get("CONDOR_WING_PCT") or 0.15) / 100   # overwritten per run by the tier rule


def wing_for(spot, inc=1.0):
    """WING_PCT of the price, rounded to the listed strike interval (XSP $1; SPX $5 later). WING_PCT is set per run by
    automation/tiers.py (0.15% -> 0.27% once the account holds above the tier-2 level)."""
    return max(inc, float(math.floor(spot * WING_PCT / inc + 0.5)) * inc)
ENTRY_FROM, ENTRY_TO = dt.time(13, 58), dt.time(14, 30)
RANGE_CUT, MIN_NAT = 1.4, 0.05
# Entry slots (Nov 30, Connor: split the stake across 2pm and 3pm). CONDOR_SLOTS = "14" (default) or "14,15".
# 14: 2pm, shorts 1 implied move out, skip when range so far >= 1.4x (the tested rule, top ~10% by 2pm).
# 15: 3pm, shorts 0.5 implied moves out (the 3pm paper account's tested setup), skip when range >= 1.5x (top ~10%
#     by 3pm in the 2020-26 skip study). Each slot gets CONDOR_STAKE_PCT / (number of slots); the 2pm slot always
#     trades at least 1 contract, any other slot SKIPS when its share can't cover one contract.
# Dec 19 (Connor, after research/xsp_search.py passed its pre-registered holdouts): 14:00 shorts at 0.5 x the implied move
# (was 1.0). 15:00 (retired, shadow only): k 1.0, cut 1.2, $3 wings = research/xsp_search.py MODE=15's pick (Dec 21).
# $2 wings via the tier rule once one $2 condor is <= ~15% of the account (tiers.TIER2_EQUITY $870).
SLOTS = {11: dict(start=dt.time(10, 58), end=dt.time(11, 30), k=0.5, cut=1.4),    # Dec 30: Paper 2 forward test only
         14: dict(start=dt.time(13, 58), end=dt.time(14, 30), k=0.5, cut=1.4),
         15: dict(start=dt.time(14, 58), end=dt.time(15, 20), k=1.0, cut=1.2)}   # retired; shadow = MODE=15 pick
# Floor rule (Connor, Nov 24): below this account equity one contract is far above the ~30% stake -> pause and ask.
FLOOR = float(os.environ.get("CONDOR_FLOOR") or 180)
# Dec 17 (Connor): 15 s per step (was 45 s) and up to 24 steps (~6 min, was ~9): reach the fill price sooner, closer
# to the tested entry time.
STEP, WAIT_S, MAX_STEPS = 0.01, 15, 24
# Dec 2: Alpaca's free (indicative) quotes show much wider spreads than the real market on calm days (natural $0.05
# vs a real fill of $0.15, above the $0.14 mid). The thin-credit and bad-quote checks therefore use the MID credit,
# and the order never steps more than MAX_GIVE below the mid (nor below the natural or MIN_NAT).
MAX_GIVE = 0.05
# Dec 18 (Connor: "Do it"): start ABOVE the quoted mid. Alpaca's free feed is often stale-LOW (Dec 18: showed 0.21, real
# mid 0.295), so a limit at that mid sits under the market and fills instantly at the bid (0.27) -- money left on the
# table. Starting START_PAD above and stepping down lets the order find the real price (ThetaData check: 20 live fills
# averaged real mid - 0.010; Dec 18 was -0.025). The entry-delay test showed a 1-2 minute later entry costs nothing.
START_PAD = 0.08    # Dec 18: the feed was 0.085 low that day; 0.08 above, then 0.01 every 15 s (mid within ~2 min)


# ------------------------------------------------------------------ http
def _keys(live=True):
    return (os.environ["ALPACA_LIVE_KEY"], os.environ["ALPACA_LIVE_SECRET"]) if live else \
        (os.environ.get("ALPACA_API_KEY", ""), os.environ.get("ALPACA_SECRET_KEY", ""))


def api(method, path, body=None, base=TRADE, live=True, **q):
    k, s = _keys(live)
    url = base + path + ("?" + urllib.parse.urlencode(q) if q else "")
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s,
                                          "Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            t = r.read()
            return json.loads(t) if t else {}
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {path} -> {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")


def option_quotes(syms):
    """{symbol: (bid, ask)} from the first key/feed that returns every symbol with an ask > 0."""
    last = None
    for live in (True, False):
        if not _keys(live)[0]:
            continue
        for feed in ("opra", "indicative"):
            try:
                q = api("GET", "/v1beta1/options/quotes/latest", base=DATA_API, live=live,
                        symbols=",".join(syms), feed=feed).get("quotes", {})
                out = {s: (float(v["bp"]), float(v["ap"])) for s, v in q.items()}
                if all(s in out and out[s][1] > 0 for s in syms):
                    return out, f"{'live' if live else 'paper'}-key/{feed}"
                last = f"{feed}: missing {len([s for s in syms if s not in out])}"
            except Exception as e:
                last = f"{feed}: {str(e)[:120]}"
    raise RuntimeError(f"no option quotes ({last})")


def stock_bars(sym, tf, start, end=None):
    q = dict(symbols=sym, timeframe=tf, start=start, limit=10000, adjustment="raw", feed="sip")
    if end:
        q["end"] = end
    for live in (True, False):
        for feed in ("sip", "iex"):
            try:
                q["feed"] = feed
                b = api("GET", "/v2/stocks/bars", base=DATA_API, live=live, **q).get("bars", {}).get(sym, [])
                if b:
                    return b
            except Exception:
                continue
    return []


# ------------------------------------------------------------------ signal pieces
def range_ratio(today):
    """SPY high-low so far today / mean daily high-low of the prior 20 sessions."""
    d = stock_bars(PROXY, "1Day", (today - dt.timedelta(days=45)).isoformat())
    d = [b for b in d if b["t"][:10] < today.isoformat()][-20:]
    m = stock_bars(PROXY, "1Min", dt.datetime.combine(today, dt.time(9, 30), ET).isoformat())
    m = [b for b in m if b["t"][:10] == today.isoformat()]
    if len(d) < 15 or len(m) < 30:
        return None
    mean_rng = sum(b["h"] - b["l"] for b in d) / len(d)
    return (max(b["h"] for b in m) - min(b["l"] for b in m)) / mean_rng


# Dec 19 (Connor: "Drop the 2pm entirely, and implement the middling rule"): skip the 14:00 ET entry when SPY's volume
# since 10:30 is MIDDLING vs its prior-20-day norm for the same window (between VOL_LO and VOL_HI = the backtest's dev
# 20th/80th percentiles), i.e. trade only unusually quiet or unusually busy afternoons. NOTE: this FAILED its pre-
# registered test (research/volume_skip.py, volume_mid.py: 2019-23 -6%/trade on the traded days, 2024-26 +3 to +5%;
# t ~0.6-1.3). Adopted on Connor's call; skipped days are logged as SHADOW trades (planned strikes + credit) so
# automation/forward_check.py scores live-traded vs skipped days on real settlements. CONDOR_VOLUME_RULE=off disables.
VOL_LO, VOL_HI = 0.74, 1.14


def volume_ratio(today):
    """SPY volume 10:30 ET -> the latest bar available now, vs the same clock window on the prior 20 sessions."""
    # Dec 21 fix: the single-call stock_bars returned only the FIRST page (oldest bars), so today's bars were missing and
    # the ratio came back None. Page through, regular-session bars only.
    b, tok = [], None
    q = dict(symbols=PROXY, timeframe="5Min", start=dt.datetime.combine(today - dt.timedelta(days=40), dt.time(9, 30), ET).isoformat(),
             limit=10000, adjustment="raw", feed="sip")
    for _ in range(20):
        if tok:
            q["page_token"] = tok
        js = api("GET", "/v2/stocks/bars", base=DATA_API, live=True, **q)
        b += (js.get("bars") or {}).get(PROXY, [])
        tok = js.get("next_page_token")
        if not tok:
            break
    if not b:
        return None
    rows = []
    for x in b:
        t = dt.datetime.fromisoformat(x["t"].replace("Z", "+00:00")).astimezone(ET)
        rows.append((t.date(), t.strftime("%H:%M"), float(x["v"])))
    todays = [r for r in rows if r[0] == today and r[1] >= "10:30"]
    if not todays:
        return None
    cut = max(r[1] for r in todays)                      # last bar we can see (the free feed lags ~15 min)
    def win(d):
        return sum(v for dd, tm, v in rows if dd == d and "10:30" <= tm <= cut)
    prior = sorted({r[0] for r in rows if r[0] < today})[-20:]
    hist = [win(d) for d in prior if win(d) > 0]
    if len(hist) < 15:
        return None
    return win(today) / (sum(hist) / len(hist))


# Dec 22 (Connor: "Live from tomorrow"): dealer-gamma skip, research/pin_test.py (pre-registered; held-out 2025-26
# +109% -> +260%/yr at a 15% stake, better in every year 2023-26, monotone by quintile). NET_GEX = sum dollar-gamma x
# (call OI - put OI) / sum dollar-gamma x (call + put OI) over same-day SPXW strikes within 2% of spot; gamma from
# Black-Scholes with the strike's implied vol and the time left to 16:00 ET (as in the backtest). Skip when < GEX_CUT.
# Open interest + IVs from Tradier's sandbox chain (OI is once a day, so its 15-min delay doesn't matter). If the data
# can't be read the rule does NOT skip (fail-open) and the phone message says so. CONDOR_GEX_RULE=off disables.
GEX_CUT = float(os.environ.get("GEX_CUT") or -0.114)


def gex_signal(today, spx_spot):
    import math
    tok = os.environ.get("TRADIER_SANDBOX_TOKEN")
    if not tok:
        raise RuntimeError("TRADIER_SANDBOX_TOKEN not set")
    url = "https://sandbox.tradier.com/v1/markets/options/chains?" + urllib.parse.urlencode(dict(symbol="SPX", expiration=today.isoformat(), greeks="true"))
    j = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}", "Accept": "application/json"}), timeout=30).read())
    opts = [o for o in ((j.get("options") or {}).get("option") or []) if o.get("root_symbol") == "SPXW"]
    close = dt.datetime.combine(today, dt.time(16, 0), tzinfo=ET)
    T = max((close - dt.datetime.now(ET)).total_seconds() / 3600, 0.25) / 6.5 / 252
    num = den = 0.0; n = 0; near = tot = 0.0
    for o in opts:
        if o.get("open_interest") and abs(float(o["strike"]) / spx_spot - 1) <= 0.02:
            tot += float(o["open_interest"]); near += float(o["open_interest"]) if abs(float(o["strike"]) / spx_spot - 1) <= 0.0025 else 0
    gex_signal.pin = near / tot if tot else None
    gex_signal.magnet = None
    for o in opts:
        K = float(o["strike"]); oi = float(o.get("open_interest") or 0); g = o.get("greeks") or {}
        iv = g.get("mid_iv") or g.get("smv_vol")
        if not oi or abs(K / spx_spot - 1) > 0.02 or not iv:
            continue
        iv = float(iv)
        if iv <= 0:
            continue
        d1 = (math.log(spx_spot / K) + 0.5 * iv * iv * T) / (iv * math.sqrt(T))
        gam = math.exp(-d1 * d1 / 2) / math.sqrt(2 * math.pi) / (spx_spot * iv * math.sqrt(T)) * spx_spot ** 2
        num += gam * oi * (1 if o.get("option_type") == "call" else -1); den += gam * oi; n += 1
        if abs(K / spx_spot - 1) <= 0.01:                     # Dec 30: magnet strike (max gamma x OI within 1%), logged only
            acc = getattr(gex_signal, "_mag", {}); acc[K] = acc.get(K, 0) + gam * oi; gex_signal._mag = acc
    acc = getattr(gex_signal, "_mag", {}); gex_signal._mag = {}
    gex_signal.magnet = max(acc, key=acc.get) if acc else None
    if den <= 0 or n < 10:
        raise RuntimeError(f"too few SPXW strikes with OI and IV ({n})")
    return num / den, n


def contracts_today(today):
    out, tok = {}, None
    while True:
        q = dict(underlying_symbols=UND, expiration_date=today.isoformat(), limit=1000)
        if tok:
            q["page_token"] = tok
        js = api("GET", "/v2/options/contracts", **q)
        for c in js.get("option_contracts") or []:
            if c.get("tradable"):
                out[(c["type"][0].upper(), float(c["strike_price"]))] = c["symbol"]
        tok = js.get("next_page_token")
        if not tok:
            return out


def price_condor(today):
    """XSP spot by put-call parity, implied move from the ATM straddle, then the four legs and their credits."""
    C = contracts_today(today)
    if not C:
        raise RuntimeError("no tradable XSP contracts expiring today")
    spy = stock_bars(PROXY, "1Min", (dt.datetime.now(ET) - dt.timedelta(minutes=10)).isoformat())
    ref = spy[-1]["c"] if spy else None
    strikes = sorted({k for (_, k) in C if ("C", k) in C and ("P", k) in C})
    if ref:                                                   # XSP ~ SPX/10 trades within ~1% of SPY
        strikes = [k for k in strikes if abs(k / ref - 1) < 0.015] or strikes
    mid_k = strikes[len(strikes) // 2]
    near = sorted(strikes, key=lambda k: abs(k - mid_k))[:15]
    q, feed = option_quotes([C[("C", k)] for k in near] + [C[("P", k)] for k in near])
    mid = lambda s: (q[s][0] + q[s][1]) / 2
    par = {k: mid(C[("C", k)]) - mid(C[("P", k)]) for k in near}
    k0 = min(par, key=lambda k: abs(par[k]))
    spot = k0 + par[k0]
    atm = min(near, key=lambda k: abs(k - spot))
    move = mid(C[("C", atm)]) + mid(C[("P", atm)])
    # Dec 3 (Connor: whatever earns most long-run): short strikes = the listed strike NEAREST to spot -/+ k x move, as in
    # the real-quote backtest (it was rounding outward, a ~$1 wider range that earned less on real 2018-26 prices)
    tp, tc = spot - K_MOVE * move, spot + K_MOVE * move
    ps = min((k for k in strikes if k < spot), key=lambda k: abs(k - tp), default=None)
    cs = min((k for k in strikes if k > spot), key=lambda k: abs(k - tc), default=None)
    allk = sorted({k for (_, k) in C})
    gaps = [b - a for a, b in zip(strikes, strikes[1:]) if b > a]
    W = wing_for(spot, min(gaps) if gaps else 1.0)
    if ps is None or cs is None or ("P", ps - W) not in C or ("C", cs + W) not in C:
        # wings must be listed exactly W out; widen the search to the full strike list
        ps = min([k for k in allk if k < spot and ("P", k) in C and ("P", k - W) in C], key=lambda k: abs(k - tp), default=None)
        cs = min([k for k in allk if k > spot and ("C", k) in C and ("C", k + W) in C], key=lambda k: abs(k - tc), default=None)
        if ps is None or cs is None:
            raise RuntimeError(f"no ${W:g}-wide wings listed around 1 implied move")
    # Dec 14 (Connor): strike collisions with an earlier slot's open legs. Alpaca nets positions per contract and a
    # multi-leg order can't PARTLY close a position (the 2pm slot was blocked when its long 702 put landed on the 1pm
    # slot's short 702 put, x2 vs 1 held). Fix, always placeable and keeping the $-wing payoff of the backtest:
    #   - a LONG wing on a strike we're SHORT  -> cap this slot's contracts at the held short (the leg then FULLY
    #     closes it: buy_to_close, proven Dec 1); see max_qty below;
    #   - a SHORT strike on a strike we're LONG -> move that side (short + wing) one strike further out.
    held = open_option_positions(); g = min(gaps) if gaps else 1.0; notes = []
    sh = lambda t, k: held.get(C.get((t, k)), 0.0)
    for _ in range(3):
        if sh("P", ps) > 0 and ("P", ps - g) in C and ("P", ps - g - W) in C:
            notes.append(f"put side moved out from {ps:g} (held long)"); ps -= g
        else:
            break
    for _ in range(3):
        if sh("C", cs) > 0 and ("C", cs + g) in C and ("C", cs + g + W) in C:
            notes.append(f"call side moved out from {cs:g} (held long)"); cs += g
        else:
            break
    Wp, Wc = W, W
    caps = [-sh("P", ps - W)] if sh("P", ps - W) < 0 else []
    caps += [-sh("C", cs + W)] if sh("C", cs + W) < 0 else []
    max_qty = int(min(caps)) if caps else None
    if caps:
        notes.append(f"wing lands on an earlier short -> at most {max_qty} contract(s) so that leg fully closes it")
    legs = {"short_put": C[("P", ps)], "long_put": C[("P", ps - Wp)],
            "short_call": C[("C", cs)], "long_call": C[("C", cs + Wc)]}
    lq, feed2 = option_quotes(list(legs.values()))
    b = lambda n: lq[legs[n]][0]; a = lambda n: lq[legs[n]][1]
    natural = b("short_put") + b("short_call") - a("long_put") - a("long_call")
    midc = sum((1 if n.startswith("short") else -1) * (lq[legs[n]][0] + lq[legs[n]][1]) / 2 for n in legs)
    try:      # Dec 22: lever watch (logged only) -- put vs call premium at the short strikes, / straddle
        skew_x = ((lq[legs["short_put"]][0] + lq[legs["short_put"]][1]) / 2 - (lq[legs["short_call"]][0] + lq[legs["short_call"]][1]) / 2) / move
    except Exception:
        skew_x = None
    return dict(skew=skew_x, spot=round(spot, 2), move=round(move, 3), ps=ps, cs=cs, legs=legs, natural=round(natural, 2),
                mid=round(midc, 2), feed=feed2, wing=W, wp=Wp, wc=Wc, risk_w=max(Wp, Wc), notes=notes, max_qty=max_qty)


# ------------------------------------------------------------------ orders
def open_option_positions():
    """{symbol: signed qty} of open XSP option positions (an earlier slot's legs, same day)."""
    try:
        return {p["symbol"]: float(p["qty"]) for p in api("GET", "/v2/positions") if UND in p.get("symbol", "")
                and "option" in str(p.get("asset_class", "")).lower()}
    except Exception:
        return {}


def leg_body(legs, qty=1, held=None):
    """A later slot can BUY a strike the earlier slot is SHORT (e.g. 3pm wing = 2pm short strike). Alpaca then needs
    buy_to_close for that leg (Dec 1 error 42210000). Netting is economically identical: same strikes, same total
    max loss. Raises if a leg would only partly close (mixed open/close in one leg is not allowed)."""
    held = held or {}
    out = []
    for name, side in (("long_put", "buy"), ("short_put", "sell"), ("short_call", "sell"), ("long_call", "buy")):
        sym, h = legs[name], held.get(legs[name], 0.0)
        if side == "buy" and h < 0:
            if -h < qty:
                raise RuntimeError(f"leg {name} would partly close an earlier short ({-h:g} < {qty})")
            intent = "buy_to_close"
        elif side == "sell" and h > 0:
            if h < qty:
                raise RuntimeError(f"leg {name} would partly close an earlier long ({h:g} < {qty})")
            intent = "sell_to_close"
        else:
            intent = f"{side}_to_open"
        out.append({"symbol": sym, "ratio_qty": "1", "side": side, "position_intent": intent})
    return out


def place(legs, qty, credit):                     # negative limit = credit (the paper account's verified convention)
    return api("POST", "/v2/orders", {"order_class": "mleg", "qty": str(qty), "type": "limit", "time_in_force": "day",
                                      "limit_price": f"{-credit:.2f}",
                                      "legs": leg_body(legs, qty, open_option_positions())})


def cancel(oid):
    try:
        api("DELETE", f"/v2/orders/{oid}")
    except RuntimeError:
        pass
    time.sleep(2)
    return api("GET", f"/v2/orders/{oid}", nested="true")


def credit_of(st):
    lg = st.get("legs") or []
    return round(sum((1 if l.get("side") == "sell" else -1) * float(l.get("filled_avg_price") or 0) for l in lg), 4)


def work_order(e, qty):
    """Mid + START_PAD -> down in $0.01 steps every WAIT_S, floor = max(natural, CURRENT mid - MAX_GIVE, MIN_NAT);
    returns (status, credit, steps)."""
    price, steps = round(max(e["mid"], e["natural"]) + START_PAD, 2), 0
    e["mid0"] = e["mid"]
    while True:
        o = place(e["legs"], qty, price)
        t0 = time.time()
        while time.time() - t0 < WAIT_S:
            time.sleep(5)
            st = api("GET", f"/v2/orders/{o['id']}", nested="true")
            if st.get("status") == "filled":
                return "filled", credit_of(st), steps
            if st.get("status") in ("rejected", "canceled", "expired"):
                return f"order {st.get('status')}", None, steps
        st = cancel(o["id"])
        if st.get("status") == "filled":
            return "filled", credit_of(st), steps
        # Dec 14 audit: with 2+ contracts a multi-leg order can PARTLY fill before the cancel lands. Re-placing the
        # full size would then over-trade (e.g. 1 filled + 2 more). Keep the partial position and stop.
        if float(st.get("filled_qty") or 0) > 0:
            e["partial"] = f"{float(st['filled_qty']):g} of {qty}"   # phone only (public ledger: no quantities)
            return "filled", credit_of(st), steps
        steps += 1
        try:
            q, _ = option_quotes(list(e["legs"].values()))
            L = e["legs"]
            e["natural"] = round(q[L["short_put"]][0] + q[L["short_call"]][0] - q[L["long_put"]][1] - q[L["long_call"]][1], 2)
            # Dec 17 (Connor): the floor follows the CURRENT mid, not the first one. Friend 1's first quote (mid 0.27,
            # a stale spike from the free feed; the main account's quote seconds earlier was 0.15) fixed his floor at
            # 0.22 and he never filled. Still never more than MAX_GIVE under a fresh fair price, nor below MIN_NAT.
            fresh_mid = round((q[L["short_put"]][0] + q[L["short_put"]][1] + q[L["short_call"]][0] + q[L["short_call"]][1]
                               - q[L["long_put"]][0] - q[L["long_put"]][1] - q[L["long_call"]][0] - q[L["long_call"]][1]) / 2, 2)
            if fresh_mid > 0:
                e["mid"] = fresh_mid
        except Exception:
            pass
        floor = max(e["natural"], e["mid"] - MAX_GIVE, MIN_NAT)
        nxt = round(max(floor, min(price - STEP, e["mid"] + START_PAD)), 2)   # far above a fresh mid? drop to mid + pad
        if steps > MAX_STEPS:
            return "no fill (stayed within $0.05 of the mid)", None, steps
        price = nxt                      # at the floor it re-rests there; the floor moves with the fresh mid


# ------------------------------------------------------------------ reconcile (ratios only)
def reconcile(today, notify):
    done = set()
    if LEDGER.exists():
        done = {json.loads(l)["date"] for l in LEDGER.read_text().splitlines() if l.strip() and "ror" in json.loads(l)}
    pend = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []
    pend = [r for r in pend if r.get("status") == "filled" and r["date"] < today.isoformat() and r["date"] not in done]
    pend = list({r["date"]: r for r in pend}.values())          # one settlement per day (both slots settle together)
    for r in pend:
        # Dec 3 fix: the generic activities query returned FILLs and OPEXP but NOT the cash settlement of an
        # in-the-money expiry (OPASN + OPCSH, "assign ((strike)-(XSP_px))*100*qty"), so Dec 2 booked a loss as a win.
        # Query each type explicitly; add the option fees (OCC clearing / index contract fee, no symbol).
        # Dec 4: Alpaca books the cash settlement on the NEXT day's date, so match activities by the option's expiry
        # in its symbol (XSPyymmdd...) over a few days, not by activity date. Fees: OCC / index-contract fees on the
        # trade date.
        d0 = dt.date.fromisoformat(r["date"]); tag = UND + d0.strftime("%y%m%d")
        acts, fees = [], 0.0
        for t in ("FILL", "OPEXP", "OPASN", "OPEXC", "OPCSH"):
            # Dec 14 audit: page through (100 per page, newest first) -- the stock book's fills in the same window
            # could otherwise push the condor's trade-day fills off the first page.
            tok = None
            for _ in range(20):
                qp = dict(after=(d0 - dt.timedelta(days=1)).isoformat(), until=(d0 + dt.timedelta(days=5)).isoformat(),
                          page_size=100, **({"page_token": tok} if tok else {}))
                page = api("GET", f"/v2/account/activities/{t}", **qp) or []
                acts += page
                if len(page) < 100:
                    break
                tok = page[-1].get("id")
        for a in api("GET", "/v2/account/activities/FEE", date=r["date"]):
            if any(w in str(a.get("description", "")) for w in ("OCC", "Index Contract")):
                fees += float(a.get("net_amount") or 0)
        acts = [a for a in acts if str(a.get("symbol", "")).startswith(tag)]
        if not any(a.get("activity_type") != "FILL" for a in acts):
            continue                                            # not settled yet -- try again tomorrow
        fills = [a for a in acts if a.get("activity_type") == "FILL"]
        other = [a for a in acts if a.get("activity_type") != "FILL"]
        credit = sum((1 if a.get("side", "").startswith("sell") else -1) * float(a["price"]) * float(a["qty"]) * 100 for a in fills)
        settle = sum(float(a.get("net_amount") or 0) for a in other) + fees
        q = max(1.0, sum(float(a.get("qty") or 0) for a in fills if str(a.get("side", "")).startswith("sell")) / 2)
        risk = float(r.get("wing") or WING) * 100 * q - credit
        if not fills or risk <= 0:
            continue
        ror = round((credit + settle) / risk, 4)
        row = {"date": r["date"], "ror": ror, "events": sorted({a.get("activity_type") for a in other})}
        with LEDGER.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        notify(f"XSP condor {r['date']}: {'+' if ror >= 0 else ''}{ror * 100:.1f}% of the amount at risk "
               f"(credit ${credit:,.2f}, settlement ${settle:,.2f}, events {row['events']})")
        print(f"::notice::live condor {r['date']} settled: return on risk {ror * 100:+.1f}%")


def main():
    from automation.notifier import notify_success, notify_alert
    if not os.environ.get("ALPACA_LIVE_KEY"):
        print("::notice::live condor: no ALPACA_LIVE_KEY -- skipped"); return
    mode = (os.environ.get("CONDOR_LIVE") or "dry").strip().lower()
    mode = mode if mode in ("yes", "probe") else "dry"
    qty = max(1, int(os.environ.get("CONDOR_CONTRACTS") or 1))
    now = dt.datetime.now(ET)
    say = lambda m: notify_success(TITLE, m)
    try:
        if os.environ.get("CONDOR_RECONCILE", "1") == "1":   # only one job reconciles (two raced on Dec 3 -> duplicate rows)
            reconcile(now.date(), say)
    except Exception as ex:
        print(f"::warning::live condor reconcile failed: {str(ex)[:200]}")
    global K_MOVE, RANGE_CUT
    slots = [int(x) for x in (os.environ.get("CONDOR_SLOTS") or "14").replace(" ", "").split(",") if x in ("11", "14", "15")] or [14]
    if os.environ.get("CONDOR_RECONCILE_ONLY") == "1":
        print("::notice::live condor: reconcile-only run"); return
    slot = next((h for h in slots if SLOTS[h]["start"] <= now.time() <= SLOTS[h]["end"]), None)
    if slot is None:
        print(f"::notice::live condor: outside the entry windows {slots} ({now:%H:%M} ET) -- reconcile only"); return
    if slot == 15 and (os.environ.get("CONDOR_ALLOW_15") or "").lower() != "yes":
        # Dec 19 (Connor: "Drop the 2pm entirely"): the 15:00 ET slot is retired (real-quote XSP backtest about -4% to -6%
        # per trade in 2024-26). Sizing of the 14:00 slot is NOT changed: the stake is still divided by the slots listed in
        # CONDOR_SLOTS, so each trade keeps its old size. CONDOR_ALLOW_15=yes re-enables it.
        # Dec 21 (Connor: "Sure" to shadow-scoring it): on the MAIN account the retired slot is still priced at 15:00 and
        # logged as a SHADOW trade (no order, no phone message); automation/forward_check.py scores it weekly.
        if os.environ.get("CONDOR_LEDGER"):
            print("::notice::live condor: 15:00 ET slot retired (Dec 19) -- nothing to do"); return
        shadow15 = True
    else:
        shadow15 = False
    K_MOVE, RANGE_CUT = SLOTS[slot]["k"], SLOTS[slot]["cut"]
    if not api("GET", "/v2/clock").get("is_open"):
        print("::notice::live condor: market closed"); return
    if LEDGER.exists() and any(json.loads(l).get("date") == now.date().isoformat() and json.loads(l).get("mode") == mode
                               and json.loads(l).get("slot", 14) == slot
                               for l in LEDGER.read_text().splitlines() if l.strip()):
        print("::notice::live condor: already handled today"); return
    row = {"date": now.date().isoformat(), "mode": mode, "slot": slot}   # no quantity: public repo
    from automation.fed_calendar import fed_event, LAST_KNOWN
    ev = fed_event(now.date())
    if ev:
        row["status"] = f"skipped: {ev} day"
        if slot == 14 and not os.environ.get("CONDOR_LEDGER"):
            # Dec 30 (Connor: "collect as much data as possible"): log what the trade WOULD have been on calendar-skip days
            # (gamma reading, levers, shadow strikes) so the weekly report can score each calendar rule. No orders.
            try:
                e = price_condor(now.date())
                row["shadow"] = {"ps": e["ps"], "cs": e["cs"], "wp": e["wp"], "wc": e["wc"], "mid": round(e["mid"], 3),
                                 "natural": round(e["natural"], 3), "risk_w": e["risk_w"], "spot": round(e["spot"], 2)}
                try:
                    sb = stock_bars(PROXY, "1Min", (now - dt.timedelta(minutes=30)).isoformat())
                    row["shadow"]["spy"] = float(sb[-1]["c"]) if sb else None
                except Exception:
                    row["shadow"]["spy"] = None
                try:
                    gx, _n = gex_signal(now.date(), e["spot"] * 10); row["gex"] = round(gx, 3)
                except Exception:
                    pass
                try:
                    row["range_ratio"] = round(range_ratio(now.date()), 3)
                except Exception:
                    pass
            except Exception as ex:
                row["shadow_error"] = str(ex)[:120]
        _finish(row); notify_success(TITLE, f"{mode.upper()} {row['date']} {slot}:00 ET: skipped -- {ev} day"
                                                         + (" (2pm ET Fed release)" if ev.startswith("Fed") else
                                                            " (month-end rebalancing flows into the close)"))
        print(f"::notice::live condor: skipped ({ev} day)"); return
    if now.date().isoformat() > LAST_KNOWN:
        if not os.environ.get("CONDOR_LEDGER"):   # maintenance alert: main account only, never the friend's phone
            notify_alert(TITLE, "Fed calendar in automation/fed_calendar.py has run out -- extend it")
    eq = float(api("GET", "/v2/account").get("equity") or 0)
    # Dec 8: tiers by rule (automation/tiers.py) -- wing width and the contract cap follow the account size
    global WING_PCT
    from automation import tiers
    try:
        closes = tiers.daily_closes(lambda m, p, **q: api(m, p, **q))
    except Exception:
        closes = []
    tier, wpct, tier_note = tiers.wing_tier(eq, closes, tiers.current_tier(str(LEDGER)))
    WING_PCT = wpct / 100
    if shadow15:                                    # Dec 21: shadow the 15:00 search's best setup -- $3 wings
        WING_PCT = 0.0041
    if eq < FLOOR:
        row["status"] = "paused: account below the floor"
        _finish(row)
        notify_alert(TITLE, f"PAUSED {row['date']}: account ${eq:,.2f} is below the ${FLOOR:,.0f} floor -- "
                     "no condor until it is back above (add funds, or decide to stop). Nothing was traded.")
        print("::notice::live condor: paused -- account below the floor rule"); return
    rr = range_ratio(now.date())
    row["range_ratio"] = round(rr, 3) if rr is not None else None
    # Dec 19 evening (Connor: "too few trades... get rid of the new volume rule, but keep things in 1pm"): the rule is
    # OFF by default (CONDOR_VOLUME_RULE=on re-enables). The volume ratio is still logged on every 1pm trade so the
    # weekly report can keep watching high/low vs middling days without skipping anything.
    vol_on = slot == 14 and (os.environ.get("CONDOR_VOLUME_RULE") or "off").lower() == "on"
    try:
        vr = volume_ratio(now.date()) if slot == 14 else None
    except Exception:
        vr = None
    row["vol_ratio"] = round(vr, 3) if vr is not None else None
    sizing_note = ""
    try:
        e = price_condor(now.date())
    except Exception as ex:
        row["status"] = f"error: {str(ex)[:160]}"
        _finish(row); notify_alert(TITLE, f"{mode}: could not price today's condor: {ex}"); return
    gex_on = slot in (11, 14) and (os.environ.get("CONDOR_GEX_RULE") or "on").lower() != "off"
    gx, gx_note = None, ""
    if slot in (11, 14):
        try:
            gx, gn = gex_signal(now.date(), e["spot"] * 10)
            row["gex"] = round(gx, 3)
            row.setdefault("levers", {})["pin"] = round(gex_signal.pin, 3) if getattr(gex_signal, "pin", None) is not None else None
            if getattr(gex_signal, "magnet", None) and e.get("move"):
                row["levers"]["magnet_dist"] = round(abs(gex_signal.magnet - e["spot"] * 10) / (e["move"] * 10), 3)
            gx_note = f"; dealer gamma {gx:+.3f} (skip below {GEX_CUT:+.3f}; {gn} strikes)"
        except Exception as ex:
            gx_note = f"; dealer gamma n/a ({str(ex)[:80]}) -> not used today"
    if slot in (11, 14):      # Dec 22 lever watch: logged only, never used to trade (research/lever_meta.py: switching on flags lost)
        try:
            lv = row.setdefault("levers", {})
            lv["skew"] = round(e["skew"], 3) if e.get("skew") is not None else None
            b5 = stock_bars(PROXY, "5Min", dt.datetime.combine(now.date(), dt.time(9, 30), tzinfo=ET).isoformat())
            px = [float(x["c"]) for x in b5 if dt.datetime.fromisoformat(x["t"].replace("Z", "+00:00")).astimezone(ET).time() < dt.time(14, 0)]
            if len(px) >= 20:
                r5 = [math.log(px[i + 1] / px[i]) for i in range(len(px) - 1)]; mu = sum(r5) / len(r5)
                rv = math.sqrt(sum((x - mu) ** 2 for x in r5) / len(r5)) * math.sqrt(24)
                lv["rich_today"] = round((e["move"] / e["spot"]) / (0.8 * rv), 3) if rv > 0 else None
        except Exception:
            pass
    W = e["wing"]; WR = e["risk_w"]; row["wing"] = WR; row["wing_tier"] = tier   # wing = widest side (risk per contract)
    if e["notes"]:
        row["collision"] = True                       # details (strikes, contract cap) go to the phone only
    if tier_note:
        notify_success(TITLE, f"Tier change: {tier_note}")
    row.update(credit_frac_natural=round(e["natural"] / W, 3), credit_frac_mid=round(e["mid"] / W, 3), feed=e["feed"])
    pct = float(os.environ.get("CONDOR_STAKE_PCT") or 0) / 100 / len(slots)
    too_small = False
    ml = (WR - e["mid"]) * 100                         # max loss per contract at the mid credit (real fills ~ mid)
    bad_ml = not (0.40 * WR * 100 <= ml <= 0.98 * WR * 100)
    if pct > 0 and not bad_ml:
        cap = tiers.contract_cap(eq)
        want = int(pct * eq // ml)
        if want < 1 and slot != slots[0]:
            too_small = not shadow15                       # Dec 21: the shadow is scored per contract
        want = max(1, want)
        qty = min(want, cap)
        sizing_note = (f"; stake {pct * 100:.0f}% of ${eq:,.0f} / ${ml:,.0f} max loss = {want} contract(s)"
                       + (f", CAPPED at {cap} (the cap grows with the account: equity / $250)" if want > cap else ""))
        if e.get("max_qty") is not None and qty > e["max_qty"]:
            sizing_note += f", collision cap {e['max_qty']}"
            qty = max(1, e["max_qty"])
    plan = (f"XSP {e['spot']:.2f}, implied move {e['move']:.2f}; sell {e['ps']:g}/{e['cs']:g}, buy {e['ps'] - e['wp']:g}/"
            f"{e['cs'] + e['wc']:g} x{qty}; credit natural {e['natural']:.2f} / mid {e['mid']:.2f}; max loss ~${(WR - e['mid']) * 100 * qty:,.0f} at mid; "
            + (f"strike collision with the earlier slot: {'; '.join(e['notes'])}; " if e["notes"] else "") +
            f"SPY range so far {('%.2f' % rr) if rr is not None else 'n/a'}x its 20-day mean (skip >= {RANGE_CUT})"
            + (f"; SPY volume since 10:30 {vr:.2f}x normal" + (f" (skip if {VOL_LO}-{VOL_HI}x)" if vol_on else "") if vr is not None else "") + gx_note + sizing_note)
    acct = api("GET", "/v2/account")
    obp = float(acct.get("options_buying_power") or 0)
    need = (WR - max(e["mid"] - MAX_GIVE, 0)) * 100 * qty
    if bad_ml:
        row["status"] = "skipped: max loss per contract looks wrong (bad quotes?)"
    elif too_small:
        row["status"] = f"skipped: account too small for a second slot ({pct * 100:.0f}% of the account < 1 contract)"
    elif rr is not None and rr >= RANGE_CUT:
        row["status"] = "skipped: high range day"
    elif gex_on and gx is not None and gx < GEX_CUT:
        row["status"] = "skipped: dealers short gamma"   # (lever-watch values stay in row["levers"])
        try:
            sb = stock_bars(PROXY, "1Min", (now - dt.timedelta(minutes=30)).isoformat())
            spy_px = float(sb[-1]["c"]) if sb else None
        except Exception:
            spy_px = None
        row["shadow"] = {"ps": e["ps"], "cs": e["cs"], "wp": e["wp"], "wc": e["wc"], "mid": round(e["mid"], 3),
                         "natural": round(e["natural"], 3), "risk_w": WR, "spot": round(e["spot"], 2), "spy": spy_px}
    elif vol_on and vr is not None and VOL_LO < vr < VOL_HI:
        row["status"] = "skipped: middling volume"
        # shadow trade (strikes and per-$1 credits only -- no quantities): scored later by automation/forward_check.py
        row["shadow"] = {"ps": e["ps"], "cs": e["cs"], "wp": e["wp"], "wc": e["wc"], "mid": round(e["mid"], 3),
                         "natural": round(e["natural"], 3), "risk_w": WR}
    elif shadow15:
        row["status"] = "shadow: 15:00 slot retired"
        try:
            sb = stock_bars(PROXY, "1Min", (now - dt.timedelta(minutes=30)).isoformat())
            spy_px = float(sb[-1]["c"]) if sb else None
        except Exception:
            spy_px = None
        row["shadow"] = {"ps": e["ps"], "cs": e["cs"], "wp": e["wp"], "wc": e["wc"], "mid": round(e["mid"], 3),
                         "natural": round(e["natural"], 3), "risk_w": WR, "spot": round(e["spot"], 2), "spy": spy_px}
    elif e["mid"] < MIN_NAT * W:
        row["status"] = "skipped: credit too small"
    elif obp < need:
        row["status"] = "skipped: not enough options buying power"
    elif mode == "dry":
        row["status"] = "dry run"
    elif mode == "probe":
        try:
            o = place(e["legs"], 1, 0.95)
            st = cancel(o["id"])
            row["status"] = f"probe: order accepted ({st.get('status')})"
        except RuntimeError as ex:
            row["status"] = f"probe: order REJECTED: {str(ex)[:160]}"
    else:
        try:
            status, credit, steps = work_order(e, qty)
            row.update(status=status, steps=steps, credit_frac=round(credit / W, 3) if credit else None)
            if e.get("partial"):
                row["partial"] = True
                plan += f"\nPARTIAL FILL: {e['partial']} contracts filled before the cancel; kept, not re-placed"
            if credit is not None and credit <= 0:
                notify_alert(TITLE, f"filled at a DEBIT ({credit}) -- check the account now")
            plan += f"\nRESULT: {status}" + (f" at credit {credit:.2f} after {steps} steps" if credit else "")
        except RuntimeError as ex:
            row["status"] = f"error: {str(ex)[:160]}"
    _finish(row)
    if shadow15:
        print(f"::notice::live condor: 15:00 shadow logged (sell {e['ps']:g}/{e['cs']:g}, mid {e['mid']:.2f})"); return
    msg = f"{mode.upper()} {row['date']} {slot}:00 ET: {row['status']}\n{plan}\noptions buying power covers it: {obp >= need}"
    (notify_alert if row["status"].startswith(("error", "probe: order REJECTED")) else notify_success)(TITLE, msg)
    print(f"::notice::live condor ({mode}): {row['status']}; credit/width natural {row.get('credit_frac_natural')}, "
          f"range ratio {row.get('range_ratio')}")


def _finish(row):
    LEDGER.parent.mkdir(exist_ok=True)
    with LEDGER.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        tb = traceback.format_exc(); print(tb)
        print("::error::" + tb[-1000:].replace("\n", " | "))
        raise
