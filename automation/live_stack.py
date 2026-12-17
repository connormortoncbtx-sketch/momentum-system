"""
automation/live_stack.py
========================
REAL-MONEY momentum v2 (the shadow #7 v2 "stack") in Connor's live Alpaca account, with features that switch on as the
account grows (Connor, Oct 25, 2026). The design and weights are shadow #7 v2's (automation/shadow_stack.py, frozen on
2017-23 data); this file only turns its target into orders and scales it to the account:

  sleeves   SLOW 10.4%   shadow #4's slow 12-1 momentum holdings (data/shadow_slow_state.json), equal weight
            CONTRACT 23.8%  shadow #6's diversified contract-win book (data/shadow_filings_state.json, open
                         long_contract_div positions, weights 1/vol60 capped at 25%, held 10 sessions)
            ETFTREND 50.4%  41 ETFs, 63-day trend, 10% vol target each, month-end weights, capped at 1x
            CRYPTO 15.4%    16 coins above their 50-day average, 40% vol target each, capped at 1x -- held through
                         spot ETFs (IBIT/ETHA/BSOL/XRP) since crypto isn't available in Texas; other coins = cash
  sizing    vol target: leverage = 0.020698 / sd(last 8 weekly stack returns) from shadow #7's own history

  TIERS (decided from the live account each run; hysteresis so it doesn't flip back and forth)
  LITE   equity < $2,000 or a cash account: long-only, NO hedge, leverage capped at 1x (vol target may scale DOWN),
         fractional shares (stocks Alpaca can't fraction: whole shares if one share fits, else skipped and logged)
  FULL   margin account with equity >= $2,000 (drops back below $1,800): adds the IWM hedge (short, whole shares,
         0.798 x SLOW + 0.743 x CONTRACT exposure) and leverage up to LEV_CAP (default 2.0; the backtest allowed 3.0)
  CONDOR gated: only reported ("eligible at N contracts") until Connor approves after the January paper review
         (CONDOR_LIVE=yes); the live condor itself is not built yet.

Safety
  - LIVE_STACK_MODE (GitHub variable) must be "live" to place orders; anything else = dry run (plans and notifies only)
  - the account is assumed DEDICATED: every position in it is managed (anything not in the target is sold)
  - trades only when the gap to target is > max($1, 10% of the position) -- no churning a small account
  - total long exposure capped at 95% of Alpaca's buying power multiplier; crypto is never on margin
  - the repo is PUBLIC: dollar amounts and positions go to the phone (ntfy) only, never to the Actions log or git
Keys: ALPACA_LIVE_KEY / ALPACA_LIVE_SECRET (GitHub secrets). Runs daily ~10:15 ET (live_stack.yml).
"""
import datetime as dt
import json
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import automation.shadow_stack as SS  # noqa: E402

log = logging.getLogger("live_stack")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
DATA = ROOT / "data"
STATE = DATA / "live_stack_state.json"            # tier only -- no dollar amounts (public repo)
SLOW_STATE, FILINGS_STATE, STACK_STATE = DATA / "shadow_slow_state.json", DATA / "shadow_filings_state.json", DATA / "shadow_stack_state.json"
W2, BETA = SS.W2, SS.BETA
FULL_ON, FULL_OFF = 2000.0, 1800.0
LEV_CAP = float(os.environ.get("LEV_CAP", "2.0"))
LITE_LEV_CAP = 1.0
MIN_TRADE, BAND = 1.0, 0.10      # Alpaca's $1 minimum; then only re-trade a gap > 10% of the position
# Idle cash -> a T-bill ETF (Connor, Oct 28, 2026): the backtest (research/stack_v2.py) credits idle sleeve cash with
# T-bill interest; uninvested cash at Alpaca earns nothing. Whatever the sleeves leave unused (up to 95% of equity,
# after crypto ETFs; never bought with margin) is held in CASH_ETF and sold down first when the sleeves need it.
CASH_ETF = (os.environ.get("CASH_ETF") or "SGOV").strip().upper()
# CONTRACT-10 (Connor, Nov 28, 2026: "do what's best" on the Nov 24 proposal): the whole stock book becomes the
# contract-win book only -- research/contract_pick10.py + the Nov 24 grid, chosen on 2017-23 (dev Sharpe 1.53 with the
# $100M floor; holdout 0.95): contract value >= 5% of market cap, market cap >= $100M, held 5 sessions, weights 1/vol60
# capped at 25% each (sum <= 100%), at most 10 names (most recent first), the rest in SGOV, no leverage, no hedge,
# re-trade an existing name only when > 25% off target. Live from C10_START; the run before sends a preview.
# STACK_BOOK (GitHub variable) overrides: "contract10" or "mix" (the Oct 25 four-sleeve stack).
C10_START = dt.date(2026, 12, 1)
C10_REL, C10_MCAP, C10_HOLD, C10_MAX, C10_CAP, C10_BAND = 0.05, 1e8, 5, 10, 0.25, 0.25
JUDGE = DATA / "shadow_filings_judgements.jsonl"
NYSE_HOLIDAYS = [dt.date.fromisoformat(d) for d in (            # full-day closures; extend before 2028
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
    "2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
    "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24")]
CAP_DIV = 0.25
# Connor's live account (Texas) can't trade crypto (Alpaca offers it only in approved states; no crypto agreement
# exists on the account -- Oct 27, 2026). The crypto sleeve is held through US spot ETFs instead: same coin signals
# and weights; a coin without a tradable ETF stays in cash (Connor's choice, "faithful" -- research/crypto4.py tests
# the 4-coin renormalised alternative for January). CRYPTO_VIA=coins restores direct coins.
CRYPTO_VIA = (os.environ.get("CRYPTO_VIA") or "etf").strip().lower()
CRYPTO_ETF = {"BTC/USD": ["IBIT", "FBTC"], "ETH/USD": ["ETHA", "FETH"], "SOL/USD": ["BSOL", "FSOL", "GSOL"],
              "XRP/USD": ["XRP", "GXRP", "XRPZ"]}
CONDOR_MAXLOSS_SPY2, CONDOR_RISK = 170.0, 0.04   # SPY $2-wide condor, ~max loss per contract; risk per day at ~$4-5k
# Live XSP condor (automation/live_condor.py, Connor Nov 24, 2026): while CONDOR_LIVE is yes/probe/dry, keep $100 of
# cash per contract (a $1-wide condor's max loss) out of the stock/SGOV targets, and never touch option positions.
CONDOR_ON = (os.environ.get("CONDOR_LIVE") or "").strip().lower() in ("yes", "probe", "dry")
def condor_reserve(equity):
    """Cash kept for the condor: CONDOR_STAKE_PCT of equity (capped at CONDOR_MAX x $100 per slot), else $100 per
    contract, plus a $20-per-slot buffer. At least $100 per slot that can trade."""
    if not CONDOR_ON:
        return 0.0
    pct = float(os.environ.get("CONDOR_STAKE_PCT") or 0) / 100
    n_slots = len([x for x in (os.environ.get("CONDOR_SLOTS") or "14").split(",") if x.strip() in ("14", "15")]) or 1
    from automation import tiers                                                  # Dec 8: cap grows with equity
    wing_d = 2.0 if equity >= tiers.TIER2_EQUITY else 1.0                         # rough: $2 wings from tier 2
    cap = 100.0 * wing_d * tiers.contract_cap(equity) * n_slots                   # per-slot ceiling x slots
    # + $20 per slot (Dec 3, Connor): the 3pm slot was skipped with ~$10 too little options buying power -- the 2pm
    # credit / option fees don't count toward it the same day, so the bare 15%-per-slot reserve left no slack
    buf = 20.0 * n_slots
    return (min(max(pct * equity, 100.0), cap) + buf) if pct > 0 else 100.0 * max(1, int(os.environ.get("CONDOR_CONTRACTS") or 1)) + buf


# ------------------------------------------------------------------ sleeve targets (fractions of the sleeve)
def slow_weights():
    s = json.loads(SLOW_STATE.read_text()) if SLOW_STATE.exists() else {}
    h = [k for k, v in (s.get("holdings") or {}).items() if v]
    return {k: 1.0 / len(h) for k in h} if h else {}


def contract_weights():
    s = json.loads(FILINGS_STATE.read_text()) if FILINGS_STATE.exists() else {}
    pos = [o for o in s.get("open", []) if o.get("book") == "long_contract_div" and o.get("entry_date")]
    if not pos:
        return {}
    iv = {o["symbol"]: 1.0 / max(float(o.get("vol60") or 0.8), 0.2) for o in pos}
    tot = sum(iv.values())
    return {k: min(v / tot, CAP_DIV) for k, v in iv.items()}


def stack_book(today):
    b = (os.environ.get("STACK_BOOK") or "").strip().lower()
    return b if b in ("contract10", "mix", "core") else ("contract10" if today >= C10_START else "mix")


# CORE (Connor, Dec 16, 2026: "queue up VOO and GLDM as something we can switch to"): research/probes/spy_gold.py --
# 80/20 S&P/gold matched SPY's 2016-26 return (+13.6%/yr) with a -28% vs -34% max drawdown. Off until STACK_BOOK=core.
# CORE_MIX (GitHub variable) sets the mix, e.g. "VOO:80,GLDM:20" (default) or "VOO:70,GLDM:30". 95% of the invested
# equity (after the condor reserve) is split by the mix; contract names and SGOV are sold on the switch day.
# Rebalanced like the backtest: the first run of each month re-trades any gap > 10% of a position; other days only
# gaps > 25% (deposits, a big condor day), so it doesn't churn.
CORE_BAND_MONTHLY, CORE_BAND_DAILY = 0.10, 0.25
def core_weights():
    raw = (os.environ.get("CORE_MIX") or "VOO:80,GLDM:20").replace(" ", "")
    w = {}
    for part in raw.split(","):
        sym, _, pct = part.partition(":")
        if sym and pct:
            w[sym.upper()] = float(pct)
    tot = sum(w.values())
    if not w or tot <= 0:
        return {"VOO": 0.8, "GLDM": 0.2}
    return {k: v / tot for k, v in w.items()}


def core_targets(equity, w):
    tgt = {k: 0.95 * equity * v for k, v in w.items()}
    return tgt, dict(lev=1.0, lev_vt=1.0, stock_scale=1.0, hedge=0.0, idle=0.0)


def contract10_weights(today):
    """Contract-10 weights from shadow #6's open long_contract_div entries + the judge's contract value and market cap."""
    s = json.loads(FILINGS_STATE.read_text()) if FILINGS_STATE.exists() else {}
    pos = [o for o in s.get("open", []) if o.get("book") == "long_contract_div" and o.get("entry_date")]
    if not pos:
        return {}, {}
    jd = {}
    if JUDGE.exists():
        for line in JUDGE.read_text().splitlines():
            try:
                j = json.loads(line); jd[j["accession"]] = j
            except Exception:
                continue
    hol = NYSE_HOLIDAYS
    keep, why = [], {"no judge record": 0, "value < 5% of mcap": 0, "mcap < $100M": 0, "held 5 sessions": 0}
    for o in pos:
        j = jd.get(o["accession"])
        if not j:
            why["no judge record"] += 1; continue
        val, mc = float(j.get("dollar_value_usd") or 0), float(j.get("mcap") or 0)
        if mc < C10_MCAP:
            why["mcap < $100M"] += 1; continue
        if mc <= 0 or val / mc < C10_REL:
            why["value < 5% of mcap"] += 1; continue
        held = int(np.busday_count(dt.date.fromisoformat(o["entry_date"]), today, holidays=hol))
        if held >= C10_HOLD:                                   # entered at the open of day 0; out after 5 sessions
            why["held 5 sessions"] += 1; continue
        keep.append(o)
    keep = sorted(keep, key=lambda o: o["entry_date"])[-C10_MAX:]
    iv = {o["symbol"]: 1.0 / max(float(o.get("vol60") or 0.8), 0.2) for o in keep}
    tot = sum(iv.values())
    return {k: min(v / tot, C10_CAP) for k, v in iv.items()}, why


def contract10_targets(equity, w):
    tgt = {k: equity * v for k, v in w.items()}
    idle = 0.0
    if CASH_ETF and CASH_ETF != "NONE":
        idle = max(0.0, 0.95 * equity - sum(tgt.values()))
        if idle >= 5.0:
            tgt[CASH_ETF] = tgt.get(CASH_ETF, 0.0) + idle
        else:
            idle = 0.0
    return tgt, dict(lev=1.0, lev_vt=1.0, stock_scale=1.0, hedge=0.0, idle=idle)


def etf_weights(px, today):
    """ETF trend weights set at the last month-end close before today (research/trend_test.py rules, capped at 1x)."""
    px = px[px.index < pd.Timestamp(today)]
    ret = px.pct_change(); vol = ret.rolling(60, min_periods=40).std() * np.sqrt(252)
    me = [px.index[px.index <= m][-1] for m in px.resample("ME").last().index if (px.index <= m).any()]
    me = [d for d in me if d.month != pd.Timestamp(today).month or d.year != pd.Timestamp(today).year]
    d = me[-1]
    sig = np.sign(px.loc[d] / px.shift(63).loc[d] - 1).clip(lower=0)
    tgt = (sig * (0.10 / vol.loc[d]).clip(upper=2.0)).fillna(0)
    tgt = tgt / max((tgt != 0).sum(), 1) * 4
    if tgt.sum() > 1:
        tgt = tgt / tgt.sum()
    return {k: float(v) for k, v in tgt.items() if v > 0}


def crypto_weights(cp, today):
    """Coins above their 50-day average at the last complete daily close, 40% vol target each, capped at 1x."""
    cp = cp[cp.index < pd.Timestamp(today)]
    cr = cp.pct_change(); cv = cr.rolling(30, min_periods=20).std() * np.sqrt(365)
    last = cp.iloc[-1]; ma = cp.rolling(50, min_periods=50).mean().iloc[-1]
    w = ((last > ma).astype(float) * (0.40 / cv.iloc[-1]).clip(upper=1.5)).where(last.notna()).dropna()
    w = w / max(int(last.notna().sum()), 1)
    if w.sum() > 1:
        w = w / w.sum()
    return {k: float(v) for k, v in w.items() if v > 0}


def vol_target_leverage():
    s = json.loads(STACK_STATE.read_text()) if STACK_STATE.exists() else {}
    h = (s.get("v2") or {}).get("hist") or SS.VT_SEED
    sd = float(np.std(h[-8:], ddof=1))
    return float(np.clip(SS.VT_K / sd, SS.VT_LO, SS.VT_HI)) if sd > 0 else 1.0


# ------------------------------------------------------------------ tier + combined target
def decide_tier(equity, multiplier, prev):
    if multiplier < 2:
        return "LITE"
    if prev == "FULL":
        return "FULL" if equity >= FULL_OFF else "LITE"
    return "FULL" if equity >= FULL_ON else "LITE"


def resolve_crypto_etfs(tc):
    """{coin: ETF ticker} for the coins with a tradable ETF in this account (first candidate that is active+tradable)."""
    out = {}
    for coin, cands in CRYPTO_ETF.items():
        for t in cands:
            try:
                a = tc.get_asset(t)
                if a.tradable and str(a.status).lower().endswith("active") and "equity" in str(a.asset_class).lower():
                    out[coin] = t; break
            except Exception:
                continue
    return out


def targets(equity, tier, sleeves, lev_vt, multiplier, coin_etf=None):
    """{symbol: target $} (negative = short) and a summary. sleeves: {name: {symbol: weight within sleeve}}.
    coin_etf: hold each coin through this ETF instead (coins not in it go to cash)."""
    lev = min(lev_vt, LEV_CAP if tier == "FULL" else LITE_LEV_CAP)
    tgt = {}
    for name, sw in (("SLOW_h", sleeves["SLOW"]), ("CONTRACT_h", sleeves["CONTRACT"]), ("ETFTREND", sleeves["ETF"]),
                     ("CRYPTO", sleeves["CRYPTO"])):
        for sym, w in sw.items():
            tgt[sym] = tgt.get(sym, 0.0) + equity * lev * W2[name] * w
    hedge = 0.0
    if tier == "FULL":
        inv_slow, inv_con = sum(sleeves["SLOW"].values()), sum(sleeves["CONTRACT"].values())
        hedge = -equity * lev * (W2["SLOW_h"] * BETA["SLOW_h"] * inv_slow + W2["CONTRACT_h"] * BETA["CONTRACT_h"] * inv_con)
        tgt["IWM"] = tgt.get("IWM", 0.0) + hedge
    if coin_etf is not None:
        for k in [k for k in tgt if "/" in k]:
            v = tgt.pop(k)
            if k in coin_etf:
                tgt[coin_etf[k]] = tgt.get(coin_etf[k], 0.0) + v
    # what the account can carry: crypto is paid in cash (never on margin); stocks (long + short) up to 95% of the
    # margin multiplier x the equity left after crypto (Reg-T 50% on both sides). LITE: no margin at all.
    cry = sum(v for k, v in tgt.items() if "/" in k)
    stk = sum(abs(v) for k, v in tgt.items() if "/" not in k)
    room = 0.95 * (min(multiplier, 2.0) if tier == "FULL" else 1.0) * max(equity - cry, 0.0)
    scale = min(1.0, room / stk) if stk > 0 else 1.0
    tgt = {k: (v * scale if "/" not in k else v) for k, v in tgt.items()}
    idle = 0.0
    if CASH_ETF and CASH_ETF != "NONE":
        longs = sum(v for k, v in tgt.items() if v > 0)
        idle = max(0.0, 0.95 * equity - longs)
        if idle >= 5.0:
            tgt[CASH_ETF] = tgt.get(CASH_ETF, 0.0) + idle
        else:
            idle = 0.0
    return tgt, dict(lev=lev, lev_vt=lev_vt, stock_scale=scale, hedge=hedge * scale, idle=idle)


def plan_orders(tgt, cur, px, fractionable, band=None):
    """[(symbol, side, kind, amount)] kind 'notional' ($) or 'qty' (shares/coins). cur: {symbol: $ market value}.
    Stocks Alpaca can't fraction trade in whole shares (rounded to the nearest share of the TARGET)."""
    out, skipped = [], []
    for sym in sorted(set(tgt) | set(cur)):
        t, c = tgt.get(sym, 0.0), cur.get(sym, 0.0)
        p = px.get(sym)
        if t == 0 and abs(c) > 0.5:                           # not in the target any more: close it, price or not
            out.append((sym, "sell" if c > 0 else "buy", "all", 0.0)); continue
        if not p or p <= 0:
            if abs(t - c) > MIN_TRADE:
                skipped.append((sym, "no price"))
            continue
        crypto = "/" in sym
        if not crypto and (t < 0 or c < 0 or not fractionable.get(sym, False)):
            tq, cq = math.floor(abs(t) / p + 0.5), round(c / p)   # whole shares (shorts are always whole shares)
            if tq * p > 1.5 * abs(t):                          # don't overshoot a small target by more than 50%
                tq = math.floor(abs(t) / p)
            tq = tq if t >= 0 else -tq
            if t > 0 and tq == 0:
                skipped.append((sym, f"one share ${p:,.2f} > target ${t:,.2f}, not fractionable"))
            if tq != cq:
                out.append((sym, "buy" if tq > cq else "sell", "qty", float(abs(tq - cq))))
            continue
        d = t - c
        if abs(d) <= max(MIN_TRADE, (BAND if band is None else band) * max(abs(t), abs(c))) and not (t == 0 and c > 1.0):
            continue
        if d > 0:
            out.append((sym, "buy", "notional", round(d, 2)))
        else:
            q = abs(d) / p if t > 0 else None                 # full exit: sell the whole position
            out.append((sym, "sell", "qty" if q else "all", round(q, 6) if q else 0.0))
    out.sort(key=lambda o: o[1] != "sell")                      # sells first: frees cash for the buys
    return out, skipped



def protect_reserve(orders, cash, reserve, cur, px, fractionable):
    """Dec 3 (Connor): the condor's cash must be there every day. Projects the cash left after the planned orders
    (sells add, buys spend; whole-share rounding can overshoot a target by up to 50%) and trims buys until at least
    `reserve` stays in cash -- SGOV buys first (idle cash anyway), then whole-share buys (largest first), then the rest. Returns
    (orders, trimmed_count). Crypto orders are left alone (none at present)."""
    def val(o):
        sym, side, kind, amt = o
        if kind == "notional":
            return amt
        if kind == "all":
            return abs(cur.get(sym, 0.0))
        return amt * (px.get(sym) or 0.0)
    proj = cash + sum(val(o) for o in orders if o[1] == "sell") - sum(val(o) for o in orders if o[1] == "buy")
    if proj >= reserve:
        return orders, 0
    short, trimmed = reserve - proj, 0
    buys = [o for o in orders if o[1] == "buy" and "/" not in o[0]]
    rank = lambda o: (o[0] != CASH_ETF, o[2] != "qty", -val(o))
    keep = {id(o): o for o in orders}
    for o in sorted(buys, key=rank):
        if short <= 0:
            break
        sym, side, kind, amt = o
        if kind == "qty":
            p = px.get(sym) or 0.0
            cut = min(amt, math.ceil(short / p)) if p > 0 else amt
            new = (sym, side, kind, amt - cut); short -= cut * p
        else:
            cut = min(amt, short)
            new = (sym, side, kind, round(amt - cut, 2)); short -= cut
        trimmed += 1
        keep[id(o)] = new if new[3] > (0 if kind == "qty" else MIN_TRADE) else None
    out = [keep[id(o)] for o in orders if keep[id(o)] is not None]
    return out, trimmed

# ------------------------------------------------------------------ broker
def client():
    from alpaca.trading.client import TradingClient
    return TradingClient(os.environ["ALPACA_LIVE_KEY"], os.environ["ALPACA_LIVE_SECRET"], paper=False)


def prices(syms):
    from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
    from alpaca.data.requests import StockLatestTradeRequest, CryptoLatestTradeRequest
    from alpaca.data.enums import DataFeed
    out = {}
    st = [s for s in syms if "/" not in s]; cr = [s for s in syms if "/" in s]
    k, sec = os.environ["ALPACA_LIVE_KEY"], os.environ["ALPACA_LIVE_SECRET"]
    if st:
        r = StockHistoricalDataClient(k, sec).get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=st, feed=DataFeed.IEX))
        out.update({s: float(v.price) for s, v in r.items()})
    if cr:
        r = CryptoHistoricalDataClient().get_crypto_latest_trade(CryptoLatestTradeRequest(symbol_or_symbols=cr))
        out.update({s: float(v.price) for s, v in r.items()})
    return out


def wait_for_sells(tc, timeout=20):
    """Wait (up to timeout s) until no SELL orders are still open, so the buys that follow have the cash."""
    import time
    from alpaca.trading.requests import GetOrdersRequest
    from alpaca.trading.enums import QueryOrderStatus, OrderSide
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if not any(o.side == OrderSide.SELL for o in tc.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))):
                return
        except Exception:
            return
        time.sleep(1.5)


def submit(tc, sym, side, kind, amt, market_open):
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce
    crypto = "/" in sym
    if not crypto and not market_open:
        return "skipped: market closed"
    if kind == "all":
        tc.close_position(sym.replace("/", "") if crypto else sym)
        return "closed"
    kw = dict(symbol=sym, side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
              time_in_force=TimeInForce.GTC if crypto else TimeInForce.DAY)
    kw["notional" if kind == "notional" else "qty"] = amt
    o = tc.submit_order(MarketOrderRequest(**kw))
    return str(o.status)


def main():
    from automation.notifier import notify_success, notify_alert
    if not os.environ.get("ALPACA_LIVE_KEY"):
        print("::notice::live stack: no ALPACA_LIVE_KEY secret -- skipped"); return
    mode = (os.environ.get("LIVE_STACK_MODE") or "dry").strip().lower()
    live = mode == "live"
    today = dt.date.today()
    st0 = json.loads(STATE.read_text()) if STATE.exists() else {}
    if (os.environ.get("GITHUB_EVENT_NAME") == "schedule" and today.weekday() < 5
            and st0.get("last_run") == today.isoformat() and st0.get("mode") == mode):
        # Dec 3 (Connor): the backup cron waits behind the 09:15 run (same concurrency group, which holds the all-day
        # chain logger) and so fired at ~14:45 CT, trading names that qualified during the day near the close.
        # It is a backup: if the morning run already traded today, do nothing; new names wait for tomorrow's 09:15.
        print("::notice::live stack: backup run -- the 09:15 run already traded today, nothing to do"); return
    tc = client()
    acct = tc.get_account()
    equity, mult = float(acct.equity), float(acct.multiplier)
    try:                                                      # Dec 8: one-time phone notes at sustained size levels
        import urllib.request as _ur
        from automation import tiers as _tiers
        _h = json.loads(_ur.urlopen(_ur.Request("https://api.alpaca.markets/v2/account/portfolio/history?period=1M&timeframe=1D",
                        headers={"APCA-API-KEY-ID": os.environ["ALPACA_LIVE_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_LIVE_SECRET"]}), timeout=30).read())
        for _note in _tiers.milestone_notes([float(x) for x in (_h.get("equity") or []) if x][-11:]):
            notify_success("Momentum Alpha milestone", _note)
    except Exception as _e:
        print(f"milestone check: {str(_e)[:100]}")
    st = json.loads(STATE.read_text()) if STATE.exists() else {"tier": None}
    tier = decide_tier(equity, mult, st.get("tier"))
    start = today - dt.timedelta(days=420)
    sleeves = {"SLOW": slow_weights(), "CONTRACT": contract_weights(),
               "ETF": etf_weights(SS.etf_daily(start), today)}
    cp = SS.crypto_daily(start)
    sleeves["CRYPTO"] = crypto_weights(cp, today)
    _c = cp[cp.index < pd.Timestamp(today)]
    print(f"::notice::crypto sleeve: {len(sleeves['CRYPTO'])} of {_c.shape[1]} coins above their 50-day average "
          f"(last daily close {_c.index[-1]:%Y-%m-%d}); ETF sleeve: {len(sleeves['ETF'])} of {len(SS.ETFS)} ETFs in an uptrend")
    lev_vt = vol_target_leverage()
    market_open = bool(tc.get_clock().is_open)
    coin_etf = resolve_crypto_etfs(tc) if CRYPTO_VIA == "etf" else None
    if coin_etf is not None:
        held = [c for c in sleeves["CRYPTO"] if c in coin_etf]
        print(f"::notice::crypto via ETFs: {len(held)} of {len(sleeves['CRYPTO'])} trending coins have a tradable ETF "
              f"({', '.join(sorted(coin_etf.values()))} available); the rest of the sleeve stays in cash")
        if not market_open:
            print("::notice::market closed and no direct crypto -- nothing to trade"); return
    book = stack_book(today)
    eq_inv = max(equity - condor_reserve(equity), 0.0)
    w10, why10 = contract10_weights(today)
    print(f"::notice::contract-10: {len(w10)} names qualify (excluded: " + ", ".join(f"{k} {v}" for k, v in why10.items() if v) + ")")
    core_month = st0.get("core_month")
    if book == "core":
        if not market_open:
            print("::notice::core: market closed -- nothing to trade"); return
        wc = core_weights()
        tgt, info = core_targets(eq_inv, wc)
        monthly = core_month != today.strftime("%Y-%m")
        core_band = CORE_BAND_MONTHLY if monthly else CORE_BAND_DAILY
        print(f"::notice::core: " + ", ".join(f"{k} {v*100:.0f}%" for k, v in wc.items())
              + f" ({'monthly rebalance' if monthly else 'mid-month, 25% band'})")
    elif book == "contract10":
        if not market_open:
            print("::notice::contract-10: market closed -- nothing to trade"); return
        tgt, info = contract10_targets(eq_inv, w10)
    else:
        tgt, info = targets(eq_inv, tier, sleeves, lev_vt, mult, coin_etf)
    pos = [p for p in tc.get_all_positions() if "option" not in str(p.asset_class).lower()]   # the condor's legs
    norm = lambda p: (p.symbol[:-3] + "/USD") if "crypto" in str(p.asset_class).lower() and "/" not in p.symbol else p.symbol
    cur = {norm(p): float(p.market_value) for p in pos}
    px = prices(sorted(set(tgt) | set(cur)))
    frac = {}
    for s in [s for s in tgt if "/" not in s]:
        try:
            frac[s] = bool(tc.get_asset(s).fractionable)
        except Exception:
            frac[s] = False
    orders, skipped = plan_orders(tgt, cur, px, frac, band=C10_BAND if book == "contract10" else core_band if book == "core" else None)
    if CONDOR_ON:
        orders, n_trim = protect_reserve(orders, float(acct.cash), condor_reserve(equity), cur, px, frac)
        print(f"::notice::condor cash check: {'buys trimmed (' + str(n_trim) + ') to keep the reserve in cash' if n_trim else 'reserve intact after the planned orders'}")
    preview = ""
    if book == "mix" and today < C10_START and market_open:      # the switch's dry run, sent to the phone only
        t10, _ = contract10_targets(eq_inv, w10)
        px10 = prices(sorted(set(t10) | set(cur)))
        fr10 = dict(frac)
        for s_ in [s_ for s_ in t10 if s_ not in fr10]:
            try:
                fr10[s_] = bool(tc.get_asset(s_).fractionable)
            except Exception:
                fr10[s_] = False
        o10, _ = plan_orders(t10, cur, px10, fr10, band=C10_BAND)
        preview = (f"\n\nCONTRACT-10 PREVIEW (goes live {C10_START}; no orders today): "
                   + ", ".join(f"{k} {v / max(eq_inv, 1) * 100:.0f}%" for k, v in sorted(t10.items(), key=lambda x: -x[1]))
                   + f"\nswitch-day orders: {len(o10)} (" + ", ".join(f"{a} {b}" for a, b, *_ in o10[:25]) + ")")
    results = []
    waited = False
    for sym, side, kind, amt in orders:
        if not live:
            results.append((sym, side, kind, amt, "dry run")); continue
        if side == "buy" and not waited:                # sells first: let them fill so their cash funds the buys
            waited = True
            if any(r[1] == "sell" for r in results):
                wait_for_sells(tc)
        try:
            results.append((sym, side, kind, amt, submit(tc, sym, side, kind, amt, market_open)))
        except Exception as e:
            results.append((sym, side, kind, amt, f"error: {str(e)[:120]}"))
    condor = (f"XSP condor mode '{os.environ.get('CONDOR_LIVE')}', cash reserved for it" if CONDOR_ON
              else "gated (CONDOR_LIVE not set)")
    # public log: no dollars, no positions
    print(f"::notice::idle cash -> {CASH_ETF}: {'yes' if info.get('idle') else 'nothing idle'}")
    print(f"::notice::live stack ({mode}): tier {tier}, leverage {info['lev']:.2f}x (vol target {info['lev_vt']:.2f}), "
          f"stock scale {info['stock_scale']:.2f}, {len(orders)} orders planned, {len(skipped)} skipped, errors {sum('error' in r[4] for r in results)}; condor {condor.split(';')[0]}")
    if tier != st.get("tier") and st.get("tier") is not None:
        notify_alert("Live stack", f"TIER CHANGE {st.get('tier')} -> {tier} (equity ${equity:,.2f}, margin x{mult:g})")
    if book == "core" and live and not any("error" in r[4] for r in results):
        core_month = today.strftime("%Y-%m")             # this month's rebalance is done
    STATE.write_text(json.dumps({"tier": tier, "last_run": today.isoformat(), "mode": mode,
                                 **({"core_month": core_month} if core_month else {})}, indent=1))
    print(f"::notice::stock book: {book}")
    lines = [f"{'LIVE' if live else 'DRY RUN'} {today} [{book}]: equity ${equity:,.2f}, tier {tier}, leverage {info['lev']:.2f}x"
             + (f", IWM hedge ${info['hedge']:,.0f}" if tier == "FULL" else "")
             + (f", idle cash ${info['idle']:,.2f} -> {CASH_ETF}" if info.get("idle") else "")]
    lines += [f"{s} {sd} {('$' + format(a, ',.2f')) if k == 'notional' else (format(a, 'g') if k == 'qty' else 'ALL')} -> {r}"
              for s, sd, k, a, r in results]
    lines += [f"skipped {s}: {why}" for s, why in skipped]
    lines.append(f"condor: {condor}")
    msg = "\n".join(lines) + preview
    (notify_alert if any("error" in r[4] for r in results) else notify_success)("Live stack", msg[:3500])


if __name__ == "__main__":
    main()
