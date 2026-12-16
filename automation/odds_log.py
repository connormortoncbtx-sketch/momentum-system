"""
automation/odds_log.py -- market-implied win odds vs what actually happened (Dec 16 2026, Connor; pre-registered O1).

Two logs (probabilities and outcomes only -- no dollars, strikes or sizes; public-repo safe):
  data/odds_paths.jsonl     LIVE account, one row per settled trading day: the minute-by-minute market odds that the
                            day's XSP position finishes profitable (position rebuilt from the fills held AT each minute,
                            expected move anchored to the real ATM straddle at each entry, decaying with sqrt(time
                            left) -- same method as the dashboard), checkpoints, and whether it actually won.
  data/odds_entry_cf.jsonl  EVERY slot-day the chain logger saw (traded or skipped): the live rule's condor priced from
                            the 14:00 / 15:00 ET snapshot, its market odds at entry, and the settled outcome.
Calibration (--report): market odds vs realised win rate, by checkpoint -> the edge in plain probability, and the
pre-registered exit question (when the market says X% late in the day, do we win more or less than X%?).
"""
import datetime as dt, json, math, os, statistics, sys, urllib.parse, urllib.request
from zoneinfo import ZoneInfo
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ET = ZoneInfo("America/New_York")
PATHS = os.path.join(ROOT, "data", "odds_paths.jsonl")
ENTRY = os.path.join(ROOT, "data", "odds_entry_cf.jsonl")
LEDGER = os.path.join(ROOT, "data", "live_condor_ledger.jsonl")
FEE_PER_LEG = 2.21 / 4
CHECKPOINTS = ["14:00", "14:30", "15:01", "15:15", "15:30", "15:45", "15:55"]     # ET


def ncdf(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))
def npdf(x): return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def sd_from_straddle(x, K, strad):
    if not strad > abs(x - K) + 1e-4: return 0.01
    f = lambda sd: sd * (2 * npdf((x - K) / sd) + (x - K) / sd * (2 * ncdf((x - K) / sd) - 1))
    lo, hi = 1e-3, 50.0
    for _ in range(60):
        m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) < strad else (lo, m)
    return (lo + hi) / 2


def pnl_at(S, legs, credit):
    return credit + sum(q * 100 * (max(0, S - k) if t == "C" else max(0, k - S)) for t, k, q in legs)


def p_win(x, sd, legs, credit):
    lo = min(k for _, k, _ in legs) - 3; hi = max(k for _, k, _ in legs) + 3
    grid = [round(lo + i * 0.01, 2) for i in range(int((hi - lo) / 0.01) + 1)]
    pl = [pnl_at(g, legs, credit) for g in grid]; c = lambda v: ncdf((v - x) / max(sd, 1e-3))
    w = sum((c(grid[i]) - c(grid[i - 1])) for i in range(1, len(grid)) if pl[i] > 0)
    return min(1.0, w + c(grid[0]) * (pl[0] > 0) + (1 - c(grid[-1])) * (pl[-1] > 0))


def mins_to_close(t):
    t = t.astimezone(ET); return max(0.5, 16 * 60 - (t.hour * 60 + t.minute))


def _get(base, path, **q):
    H = {"APCA-API-KEY-ID": os.environ["ALPACA_LIVE_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_LIVE_SECRET"]}
    return json.loads(urllib.request.urlopen(urllib.request.Request(base + path + "?" + urllib.parse.urlencode(q), headers=H), timeout=30).read())


def live_day(d, spx_close):
    """odds path for the LIVE position on day d (ISO date) -> row or None."""
    tag = "XSP" + d[2:].replace("-", "")
    fills = [f for f in _get("https://api.alpaca.markets", "/v2/account/activities/FILL", date=d, page_size=100)
             if str(f.get("symbol", "")).startswith(tag)]
    if not fills: return None
    entry = min(f["transaction_time"] for f in fills)
    bars = _get("https://data.alpaca.markets", "/v2/stocks/SPY/bars", timeframe="1Min", start=entry,
                end=f"{d}T21:00:00Z", limit=1000, feed="iex", adjustment="raw").get("bars") or []
    bars = [b for b in bars if mins_to_close(dt.datetime.fromisoformat(b["t"].replace("Z", "+00:00"))) >= 1]
    if not bars: return None
    ratio = (spx_close / 10) / bars[-1]["c"]                       # SPY -> XSP, pinned at the settlement
    anchors = []
    for em in sorted({f["transaction_time"][:16] for f in fills}):
        b0 = next((b for b in bars if b["t"][:16] >= em), bars[0]); x0 = b0["c"] * ratio; K0 = round(x0)
        cs, ps = f"{tag}C{int(K0 * 1000):08d}", f"{tag}P{int(K0 * 1000):08d}"
        end = (dt.datetime.fromisoformat(em + ":00+00:00") + dt.timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
        try:
            ob = _get("https://data.alpaca.markets", "/v1beta1/options/bars", symbols=f"{cs},{ps}", timeframe="1Min",
                      start=em + ":00Z", end=end, limit=1000).get("bars") or {}
            c0, p0 = (ob.get(cs) or [{}])[0].get("c"), (ob.get(ps) or [{}])[0].get("c")
            if c0 and p0:
                anchors.append(dict(t=em, sd=sd_from_straddle(x0, K0, c0 + p0), ml=mins_to_close(dt.datetime.fromisoformat(em + ":00+00:00"))))
        except Exception as e:
            print(f"{d}: anchor {em}: {str(e)[:80]}")
    if not anchors: return None
    path = []
    for b in bars:
        t = dt.datetime.fromisoformat(b["t"].replace("Z", "+00:00")); tl = (t + dt.timedelta(minutes=1)).isoformat()
        held, credit = {}, 0.0
        for f in fills:
            if f["transaction_time"] > tl: continue
            sym = f["symbol"]; ty = sym[len(tag)]; k = int(sym[-8:]) / 1000; sg = -1 if str(f["side"]).startswith("sell") else 1
            held[(ty, k)] = held.get((ty, k), 0) + sg * float(f["qty"])
            credit += -sg * float(f["price"]) * float(f["qty"]) * 100 - FEE_PER_LEG * float(f["qty"])
        legs = [(ty, k, q) for (ty, k), q in held.items() if abs(q) > 1e-9]
        if not legs: continue
        A = [a for a in anchors if a["t"] <= b["t"][:16]] or anchors[:1]; A = A[-1]
        sd = A["sd"] * math.sqrt(mins_to_close(t) / A["ml"])
        path.append([t.astimezone(ET).strftime("%H:%M"), round(p_win(b["c"] * ratio, sd, legs, credit), 4)])
    # outcome of the final position at the official settlement
    held, credit = {}, 0.0
    for f in fills:
        sym = f["symbol"]; ty = sym[len(tag)]; k = int(sym[-8:]) / 1000; sg = -1 if str(f["side"]).startswith("sell") else 1
        held[(ty, k)] = held.get((ty, k), 0) + sg * float(f["qty"])
        credit += -sg * float(f["price"]) * float(f["qty"]) * 100 - FEE_PER_LEG * float(f["qty"])
    win = pnl_at(spx_close / 10, [(ty, k, q) for (ty, k), q in held.items() if abs(q) > 1e-9], credit) > 0
    cps = {}
    for cp in CHECKPOINTS:
        v = [p for t, p in path if t <= cp]
        if v and path[0][0] <= cp: cps[cp] = v[-1]
    return dict(date=d, entry_odds=path[0][1] if path else None, checkpoints=cps, won=bool(win), path=path)


def entry_cf():
    """market odds at entry for the live rule's condor on every logged slot-day (traded or not)."""
    import automation.counterfactual as C
    done = {(r["date"], r["slot"]) for r in map(json.loads, open(ENTRY))} if os.path.exists(ENTRY) else set()
    spx = None; new = []
    for f in sorted(x for x in os.listdir(C.LOG) if x.startswith("strikes_")):
        d = f[8:18]
        if all((d, c["slot"]) in done for c in C.SLOTS.values()): continue
        spx = spx if spx is not None else C.spx_closes()
        if d not in spx: continue
        S = spx[d] / 10; R = [r for r in C.rows(os.path.join(C.LOG, f)) if r["und"] == "XSP"]
        for t, cfg in C.SLOTS.items():
            if (d, cfg["slot"]) in done: continue
            Q = {(r["type"], float(r["strike"])): (float(r["bid"] or 0), float(r["ask"] or 0)) for r in R if r["time"] == t}
            c = C.condor(Q, cfg["k"]) if Q else None
            if not c or c["mid"] <= 0.02: continue
            mid = {key: (b + a) / 2 for key, (b, a) in Q.items() if a > 0}
            ks = [k for k in sorted({x for (_, x) in Q}) if ("C", k) in mid and ("P", k) in mid]
            K = min(ks, key=lambda k: abs(k - c["spot"])); sd = sd_from_straddle(c["spot"], K, mid[("C", K)] + mid[("P", K)])
            W = c["W"]; legs = [("P", c["ps"], -1), ("P", c["ps"] - W, 1), ("C", c["cs"], -1), ("C", c["cs"] + W, 1)]
            credit = c["mid"] * 100 - 4 * FEE_PER_LEG
            from automation.fed_calendar import fed_event
            new.append(dict(date=d, slot=cfg["slot"], event=fed_event(dt.date.fromisoformat(d)) or "",
                            p_mkt=round(p_win(c["spot"], sd, legs, credit), 4), won=pnl_at(S, legs, credit) > 0))
    if new:
        with open(ENTRY, "a") as fh:
            for r in new: fh.write(json.dumps(r) + "\n")
    print(f"odds_entry_cf: +{len(new)} rows")


def live_paths():
    import automation.counterfactual as C
    have = {json.loads(l)["date"] for l in open(PATHS)} if os.path.exists(PATHS) else set()
    days = sorted({r["date"] for r in map(json.loads, open(LEDGER)) if r.get("ror") is not None} - have)
    if not days: print("odds_paths: nothing new"); return
    spx = C.spx_closes(); new = []
    for d in days:
        if d not in spx: continue
        try:
            r = live_day(d, spx[d])
            if r: new.append(r)
        except Exception as e:
            print(f"{d}: {str(e)[:120]}")
    if new:
        with open(PATHS, "a") as fh:
            for r in new: fh.write(json.dumps(r) + "\n")
    print(f"odds_paths: +{len(new)} days")


def report(lines_only=False):
    """calibration: market odds vs realised wins. Returns text lines (also used by the Sunday stake report)."""
    out = []
    E = [json.loads(l) for l in open(ENTRY)] if os.path.exists(ENTRY) else []
    E = [r for r in E if not r.get("event")]
    if E:
        pm = statistics.mean(r["p_mkt"] for r in E); wr = sum(r["won"] for r in E) / len(E)
        out.append(f"Market odds at entry (all {len(E)} slot-days, skips included): market {pm * 100:.1f}% vs won {wr * 100:.1f}% "
                   f"-> edge {(wr - pm) * 100:+.1f} pts")
    P = [json.loads(l) for l in open(PATHS)] if os.path.exists(PATHS) else []
    if P:
        v = [(r["entry_odds"], r["won"]) for r in P if r.get("entry_odds") is not None]
        if len(v) >= 3:
            out.append(f"Live, odds at entry ({len(v)} days): market {statistics.mean(p for p, _ in v) * 100:.1f}% vs won "
                       f"{sum(w for _, w in v) / len(v) * 100:.1f}%")
        for cp in ("15:01", "15:30", "15:45"):
            v = [(r["checkpoints"][cp], r["won"]) for r in P if cp in r.get("checkpoints", {})]
            if len(v) >= 3:
                out.append(f"Live, odds at {cp} ET ({len(v)} days): market {statistics.mean(p for p, _ in v) * 100:.1f}% vs won "
                           f"{sum(w for _, w in v) / len(v) * 100:.1f}%")
        low = [(r["checkpoints"][cp], r["won"]) for r in P for cp in ("15:30", "15:45") if cp in r.get("checkpoints", {}) and r["checkpoints"][cp] < 0.35]
        if low:
            pm, wr = statistics.mean(p for p, _ in low), sum(w for _, w in low) / len(low)
            verdict = ("won more than the market said -> holding looks right" if wr > pm else
                       "won less than the market said" + (" -> candidate for a late exit rule" if len(low) >= 15 and pm - wr >= 0.10 else " (too few cases to judge)"))
            out.append(f"Exit check -- late odds under 35% ({len(low)} cases): market {pm * 100:.1f}% vs won {wr * 100:.1f}% -- {verdict}")
    if not lines_only:
        for l in out or ["no calibration data yet"]:
            print("::notice::odds calibration: " + l)
    return out


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        entry_cf(); live_paths(); report()
