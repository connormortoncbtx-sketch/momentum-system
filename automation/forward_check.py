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
START = "2026-12-21"     # Dec 19: restarted for the new setup (0.5x-move shorts, $2 wings at $870+)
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


# 3 VOLUME RULE (Dec 19, Connor: "implement the middling rule"). Live since Dec 21: the 1pm-CT slot is skipped on days
#   with middling SPY volume (10:30 -> entry, 0.74x-1.14x its 20-day norm). It FAILED its pre-registered test, so it is
#   judged forward: traded (high/low volume) days are scored from the ledger; skipped middling days are scored as
#   SHADOW trades from their logged strikes and credit (entry at mid - 0.01, $2.21 fees) against the official S&P close.
#   Verdict at the review: the rule helps only if traded days beat the shadow days.
def _spx_closes():
    import urllib.request as U
    raw = U.urlopen(U.Request("https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500",
                              headers={"User-Agent": "Mozilla/5.0 (research script)"}), timeout=60).read().decode()
    out = {}
    for line in raw.splitlines()[1:]:
        d, v = line.split(",")
        if v not in (".", ""):
            out[d] = float(v) / 10
    return out


def shadow_ror(sh, settle):
    cr = sh["mid"] - 0.01
    ps, cs, wp, wc = sh["ps"], sh["cs"], sh["wp"], sh["wc"]
    pay = max(ps - settle, 0) - max(ps - wp - settle, 0) + max(settle - cs, 0) - max(settle - cs - wc, 0)
    risk = sh.get("risk_w", max(wp, wc)) - cr
    return max((cr - pay) / risk, -1) - 2.21 / (100 * risk)


def volume_lines():
    """Dec 19 evening: the volume rule is OFF; watch only. Each live 1pm trade logs vol_ratio (SPY volume 10:30 -> entry vs
    its 20-day norm); settled results are grouped high/low (<= 0.74x or >= 1.14x) vs middling."""
    p = ROOT / "data/live_condor_ledger.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    vr = {x["date"]: x["vol_ratio"] for x in rows if x.get("slot") == 14 and x.get("vol_ratio") is not None}
    grp = {}
    for x in rows:
        if "ror" in x and x["date"] in vr:
            v = vr[x["date"]]
            grp.setdefault("tails" if (v <= 0.74 or v >= 1.14) else "middle", []).append(x["ror"])
    f = lambda v: f"{len(v)} trades, avg {sum(v) / len(v) * 100:+.1f}%" if v else "0 trades"
    return [f"Volume watch (no rule): high/low-volume days {f(grp.get('tails', []))} | middling days {f(grp.get('middle', []))}"]


def shadow15_lines():
    """Dec 21: the retired 15:00 ET (2pm CT) slot, shadow-scored. Settlement: the XSP price in Alpaca's own cash-settlement
    records when the day has one (exact), else SPY's close x (XSP/SPY at entry) -- about 0.17 off on average."""
    import os, re, urllib.request as U, urllib.parse as P
    p = ROOT / "data/live_condor_ledger.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    sh = [x for x in rows if x.get("status", "").startswith("shadow: 15:00") and x.get("shadow")]
    if not sh:
        return ["2pm-CT shadow (retired slot): no shadow trades logged yet"]
    k, s_ = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
    out = []
    for x in sh:
        z = x["shadow"]
        if not (k and z.get("spy") and z.get("spot")):
            continue
        try:
            q = dict(timeframe="1Day", start=x["date"], end=x["date"], feed="sip")
            js = json.loads(U.urlopen(U.Request("https://data.alpaca.markets/v2/stocks/SPY/bars?" + P.urlencode(q),
                                                headers={"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s_}), timeout=60).read())
            close = js["bars"][0]["c"]
        except Exception:
            continue
        out.append(shadow_ror(z, close * z["spot"] / z["spy"]))
    f = lambda v: f"{len(v)} trades, avg {sum(v) / len(v) * 100:+.1f}%, wins {sum(r > 0 for r in v)}" if v else "none scored yet"
    return [f"2pm-CT shadow (retired slot, settlement estimated): {f(out)} -- comes back only via the 15:00 search"]


def report():
    return gap_lines() + forward_lines() + volume_lines() + shadow15_lines() + gex_lines() + calendar_lines() + lever_lines() + news_desk_lines()


def calendar_lines():
    """Dec 30: calendar skips (Fed decision / minutes days, month-end) shadow-scored like the gamma skips."""
    out = []
    for lab, pref in (("Fed-day skip", "skipped: Fed"), ("month-end skip", "skipped: month-end")):
        out += [l.replace("gamma-skip shadow", f"{lab} shadow").replace("dealers short gamma", lab) for l in _skip_shadow(pref)]
    return out


def gex_lines():
    return _skip_shadow("skipped: dealers short gamma")


def _skip_shadow(prefix):
    """Dec 22: days the dealer-gamma rule skipped, shadow-scored (settlement estimated: SPY close x XSP/SPY at entry).
    The rule earns its keep only if these skipped days keep scoring BELOW the traded days."""
    import os, urllib.request as U, urllib.parse as P
    p = ROOT / "data/live_condor_ledger.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    sh = [x for x in rows if x.get("status", "").startswith(prefix) and x.get("shadow")]
    if not sh:
        return ["gamma-skip shadow: no skipped days yet"]
    k, s_ = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
    out = []
    for x in sh:
        z = x["shadow"]
        if not (k and z.get("spy") and z.get("spot")):
            continue
        try:
            q = dict(timeframe="1Day", start=x["date"], end=x["date"], feed="sip")
            js = json.loads(U.urlopen(U.Request("https://data.alpaca.markets/v2/stocks/SPY/bars?" + P.urlencode(q),
                                                headers={"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s_}), timeout=60).read())
            close = js["bars"][0]["c"]
        except Exception:
            continue
        out.append(shadow_ror(z, close * z["spot"] / z["spy"]))
    f = lambda v: f"{len(v)} skipped days, avg {sum(v) / len(v) * 100:+.1f}% of risk, losers {sum(r < 0 for r in v)}" if v else "none scored yet"
    return [f"gamma-skip shadow (settlement estimated): {f(out)} -- the rule is right if this stays below the traded days"]


# Dec 22 LEVER WATCH (Connor: rolling 12/18/24-month "regime" view of the other skip levers). Watch ONLY: the
# walk-forward test (research/lever_meta.py) found switching levers on when they looked good over 12/18/24 months LOST
# money (XSP 2021-26: +19%/yr vs +44% leaving the rule alone). So a "would have helped" line here is NOT a switch signal.
LEVERS = {"skew": (lambda v: v > 0.078), "rich_today": (lambda v: v < 0.876), "pin": (lambda v: v < 0.109)}


def lever_lines():
    import datetime as _dt
    p = ROOT / "data/live_condor_ledger.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    lv = [x for x in rows if x.get("slot") == 14 and x.get("levers") and "ror" in x]   # traded days with a settled result
    if not lv:
        return ["Lever watch (no effect on trading): no settled days with lever readings yet"]
    out = []
    today = _dt.date.today()
    for name, fires in LEVERS.items():
        parts = []
        for mo in (12, 18, 24):
            lo = (today - _dt.timedelta(days=int(mo * 30.44))).isoformat()
            z = [x for x in lv if x["date"] >= lo and x["levers"].get(name) is not None]
            on = [x["ror"] for x in z if fires(x["levers"][name])]; off = [x["ror"] for x in z if not fires(x["levers"][name])]
            avg = lambda v: f"{sum(v) / len(v) * 100:+.1f}%" if v else "n/a"
            parts.append(f"{mo}m: would skip {len(on)}/{len(z)} days, those {avg(on)} vs kept {avg(off)}")
        out.append(f"Lever watch {name} (watch only, not a switch signal): " + " | ".join(parts))
    return out


def news_desk_lines():
    """Dec 30: the AI news desk (shadow) vs what the 1pm condor actually did on traded days."""
    p, q = ROOT / "data/news_desk_ledger.jsonl", ROOT / "data/live_condor_ledger.jsonl"
    nd = {json.loads(l)["date"]: json.loads(l) for l in p.read_text().splitlines() if l.strip()} if p.exists() else {}
    tr = [json.loads(l) for l in q.read_text().splitlines() if l.strip()] if q.exists() else []
    pairs = [(nd[x["date"]].get("score"), x["ror"]) for x in tr if x.get("slot") == 14 and "ror" in x and x["date"] in nd and nd[x["date"]].get("score") is not None]
    if not pairs:
        return [f"News desk (shadow, watch only): {len(nd)} day(s) scored, none paired with a settled trade yet"]
    b = {"calm (<=4)": [r for s, r in pairs if s <= 4], "normal (5)": [r for s, r in pairs if s == 5], "risky (>=6)": [r for s, r in pairs if s >= 6]}
    avg = lambda v: f"{sum(v) / len(v) * 100:+.1f}% (n {len(v)})" if v else "n/a"
    return ["News desk (shadow, watch only) -- condor result by the desk's 13:40 score: " + " | ".join(f"{k} {avg(v)}" for k, v in b.items())]
