"""
automation/tiers.py -- account-size tiers that switch on by rule, with a buffer (Dec 8, 2026; Connor: handle hot
runs and dry spells by rule, not by mood).

1. Contract cap: max(CONDOR_MAX var, ceil(equity / $250)) per slot -- a safety ceiling that grows with the account
   instead of a fixed 2 that a fast run would outgrow. (Sizing itself is unchanged: stake % / max loss.)
2. Wing tier: 0.15% of the price ($1 XSP wings) -> 0.27% ($2 wings, the best-supported width in the backtest, Dec 7)
   once the account has CLOSED above TIER2_EQUITY ($1,100) on each of the last 10 trading days; back to 0.15% only if
   equity falls below 80% of that ($880). The current tier is read from the last live ledger row (wing_tier), so no
   dollar state is stored anywhere public. CONDOR_WING_PCT, if set, overrides everything (manual control).
3. Milestones that need a person (account rules / broker / instrument): a one-time phone note on the day the account
   has closed above the level for 10 straight trading days: $2,000 (Tradier margin-account rule), $5,000 (SPX
   planning), $20,000 (paid real-time option data).
"""
import json, math, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Dec 19 (Connor: accepts 15% per trade): $2 wings once one $2 condor (~$130 max loss at 0.5x-move shorts) is <= ~15%
# of the account -> $870 (was $1,100). Back to $1 below 80% of that ($696).
TIER2_EQUITY = float(os.environ.get("CONDOR_TIER2_EQUITY") or 870)
WING_PCTS = {1: 0.15, 2: 0.27}
MILESTONES = [(2000, "Account has held above ~$2,000 for 10 trading days: time to check the Tradier move (margin "
                     "account, Level 3, funding from Kelly) -- see the Tradier transition plan."),
              (5000, "Account has held above ~$5,000 for 10 trading days: start planning the XSP -> SPX switch "
                     "(lower fees per dollar, $5 strikes)."),
              (20000, "Account has held above ~$20,000 for 10 trading days: the paid real-time option feed "
                      "(~$99/month) now costs under ~0.5% a month -- worth reconsidering.")]


def contract_cap(equity):
    return max(int(os.environ.get("CONDOR_MAX") or 2), math.ceil(max(equity, 0) / 250))


def daily_closes(api, n=11):
    """Last n daily closing equities (oldest first), from Alpaca's portfolio history (not stored anywhere)."""
    h = api("GET", "/v2/account/portfolio/history", period="1M", timeframe="1D")
    eq = [float(x) for x in (h.get("equity") or []) if x]
    return eq[-n:]


def current_tier(ledger_path):
    tier = 1
    if os.path.exists(ledger_path):
        for line in open(ledger_path):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("wing_tier"):
                tier = int(r["wing_tier"])
    return tier


def wing_tier(equity, closes, prev):
    """-> (tier, wing_pct, note)"""
    if os.environ.get("CONDOR_WING_PCT"):
        return prev, float(os.environ["CONDOR_WING_PCT"]), "manual CONDOR_WING_PCT"
    last10 = closes[-10:]
    if prev == 1 and len(last10) == 10 and min(last10) >= TIER2_EQUITY:
        return 2, WING_PCTS[2], "tier 2 ($2 wings) switched on: 10 closes above the threshold"
    if prev == 2 and equity < 0.8 * TIER2_EQUITY:
        return 1, WING_PCTS[1], "tier 1 ($1 wings) restored: equity fell below 80% of the threshold"
    return prev, WING_PCTS[prev], ""


def milestone_notes(closes):
    """Notes for milestones crossed on THIS day: the 11th-last close was below, the last 10 all at/above."""
    if len(closes) < 11:
        return []
    return [msg for lvl, msg in MILESTONES if closes[-11] < lvl <= min(closes[-10:])]
