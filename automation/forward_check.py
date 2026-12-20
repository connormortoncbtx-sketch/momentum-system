"""
automation/forward_check.py -- two forward checks agreed Dec 18, 2026 (Connor: "First two are fine"), reported in the
weekly condor stake report and runnable on their own.

1 GAP TRACKER. Connor's thesis: XSP may be about to price like SPY (retail flow arriving now that index options are on
  broker APIs), which would bring the SPY-sized edge to XSP. History (ThetaData 2019-2026, and all 26 December 2026 entry
  minutes) says XSP's implied move sits ~12-15% BELOW SPY's. This reads the chain logger's snapshots (Alpaca indicative
  feed; in December it read -11.5% vs ThetaData's -13.6%, so it tracks well) at the live entry minutes 14:00 and 15:00 ET:
  gap = XSP ATM straddle / spot vs SPY's, as a %.
  PRE-REGISTERED trigger: the daily median gap above -5% on 20 consecutive logged trading days -> "thesis confirmed,
  revisit XSP sizing" (re-test with fresh quotes before acting).

2 FORWARD TEST. From Dec 18, 2026 the live account runs XSP on the 1pm-CT (14:00 ET) slot only, 1 contract
  (CONDOR_SLOTS=14, CONDOR_STAKE_PCT=5 -- set by Connor). PRE-REGISTERED rule: after 40 settled live trades, if the average
  return on risk AFTER fees (the ledger's reconciled "ror") is above +3% per trade -> scale up (re-run the stake report);
  otherwise stop XSP and wait for SPX size. Before 40 trades: report only, no decision.
"""
import glob, json, re, statistics as stt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "2026-12-18"
N_DECIDE, BAR = 40, 0.03
GAP_TRIGGER, GAP_DAYS = -5.0, 20


def gap_series():
    import pandas as pd
    fs = sorted(f for f in glob.glob(str(ROOT / "data/chain_log/*.csv.gz")) if re.search(r"/\d{4}-\d\d-\d\d\.csv\.gz$", f))
    if not fs:
        return None
    d = pd.concat(pd.read_csv(f, usecols=["date", "time", "und", "spot", "straddle_mid"]) for f in fs)
    d = d.drop_duplicates(["date", "time", "und"])
    d = d[d.time.isin(["14:00", "15:00"]) & d.und.isin(["SPY", "XSP"])]
    d["mv"] = d.straddle_mid / d.spot
    p = d.pivot_table(index=["date", "time"], columns="und", values="mv").dropna()
    p["gap"] = (p.XSP / p.SPY - 1) * 100
    return p.gap.groupby(level=0).median()


def gap_lines():
    g = gap_series()
    if g is None or not len(g):
        return ["XSP pricing gap: no chain snapshots yet"]
    last = g.tail(GAP_DAYS)
    streak = 0
    for v in reversed(list(g)):
        if v > GAP_TRIGGER:
            streak += 1
        else:
            break
    hit = streak >= GAP_DAYS
    return [f"XSP pricing vs SPY (implied move at entry): last {len(last)} days median {last.median():+.1f}% "
            f"(history -12 to -15%; latest day {g.iloc[-1]:+.1f}%) | days in a row above {GAP_TRIGGER:.0f}%: {streak}/{GAP_DAYS}"
            + (" -> TRIGGER: thesis confirmed, re-test XSP with fresh quotes" if hit else "")]


def forward_lines():
    p = ROOT / "data/live_condor_ledger.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    r = [x["ror"] for x in rows if "ror" in x and x.get("date", "") >= START]
    if not r:
        return [f"XSP forward test (1pm CT slot, 1 contract, from {START}): no settled trades yet"]
    avg = sum(r) / len(r)
    line = (f"XSP forward test: {len(r)}/{N_DECIDE} settled trades, average {avg * 100:+.1f}% of risk per trade after fees "
            f"(bar {BAR * 100:+.0f}%), median {stt.median(r) * 100:+.1f}%, wins {sum(x > 0 for x in r)}/{len(r)}")
    if len(r) >= N_DECIDE:
        line += " -> DECISION: " + ("SCALE UP (re-run the stake report)" if avg > BAR else "STOP XSP, wait for SPX size")
    return [line]


# 3 VOLUME WATCH (Dec 19, Connor: "nearly 3 years of trading is not insignificant"). Backtest: on the 1pm-CT slot,
#   2024-26 trades on high- or low-volume days (SPY volume 10:30 -> 14:00 ET vs its prior-20-day average; tails = <= 0.74x
#   or >= 1.14x, the dev-period 20th/80th percentiles) beat middling days by +4.7 pts/trade (t ~0.6), but 2019-23 showed
#   the opposite. Watch item only: each live trade is tagged with its bucket; compared at the 40-trade review. No rule.
VOL_LO, VOL_HI = 0.74, 1.14


def volume_buckets(dates):
    import os, json as _j, urllib.request as U, urllib.parse as P
    import pandas as pd
    k, s_ = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
    if not k or not dates:
        return {}
    start = (pd.Timestamp(min(dates)) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    out, tok = [], None
    while True:
        q = dict(timeframe="5Min", start=start, limit=10000, feed="iex" if os.environ.get("VOL_FEED") == "iex" else "sip")
        if tok:
            q["page_token"] = tok
        js = _j.loads(U.urlopen(U.Request("https://data.alpaca.markets/v2/stocks/SPY/bars?" + P.urlencode(q),
                                          headers={"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s_}), timeout=60).read())
        out += js.get("bars") or []; tok = js.get("next_page_token")
        if not tok:
            break
    b = pd.DataFrame(out)
    b["ts"] = pd.to_datetime(b.t).dt.tz_convert("America/New_York")
    b["d"] = b.ts.dt.strftime("%Y-%m-%d"); b["tm"] = b.ts.dt.strftime("%H:%M")
    v = b[(b.tm >= "10:30") & (b.tm < "14:00")].groupby("d").v.sum()
    rv = v / v.shift(1).rolling(20, min_periods=15).mean()
    return {d: ("low" if x <= VOL_LO else "high" if x >= VOL_HI else "middle") for d, x in rv.dropna().items() if d in dates}


def volume_lines():
    p = ROOT / "data/live_condor_ledger.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    r = {x["date"]: x["ror"] for x in rows if "ror" in x and x.get("date", "") >= START}
    try:
        bk = volume_buckets(set(r))
    except Exception as e:
        return [f"Volume watch: unavailable ({str(e)[:80]})"]
    if not bk:
        return ["Volume watch (high/low vs middling SPY volume): no tagged trades yet"]
    grp = {}
    for d, x in r.items():
        if d in bk:
            grp.setdefault("tails" if bk[d] != "middle" else "middle", []).append(x)
    f = lambda g: f"{len(grp.get(g, []))} trades, avg {sum(grp[g]) / len(grp[g]) * 100:+.1f}%" if grp.get(g) else "0 trades"
    return [f"Volume watch (no rule): high/low-volume days {f('tails')} | middling days {f('middle')} -- backtest 2024-26 said tails +4.7 pts better (weak)"]


def report():
    return gap_lines() + forward_lines() + volume_lines()


if __name__ == "__main__":
    for l in report():
        print("::notice::" + l)
