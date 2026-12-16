"""
automation/counterfactual.py -- forward counterfactual tracker for the XSP condor (Dec 7, 2026; Connor: test the
slot tilt and the Fed-minutes skip without a paper account, and base it on a live "typical fill").

For every trading day with a per-strike snapshot (data/chain_log/strikes_*.csv.gz, from Dec 8) and each slot
(14:00 ET k=1, 15:00 ET k=0.5), it rebuilds the condor the LIVE rule would pick (nearest listed strikes to
spot -/+ k x ATM-straddle move, wing = CONDOR_WING_PCT of the price), prices it from the logged quotes, fills it at the
live typical-fill rate, settles it at the official SPX close / 10, and logs the return on risk net of fees -- on
EVERY day, including days the live system skips. Flags: Fed decision / minutes / month-end, range-rule skip, and
whether the live system actually traded (to check the tracker against real results).

Typical fill: alpha = median over live fills of (fill - natural) / (mid - natural), per slot, clipped to [0, 1.25];
0.8 until a slot has 3 live fills. Fees: $2.21 per condor (live average). Ratios only -- no dollars, no positions.
Ledger: data/counterfactual_ledger.jsonl. Scoreboard: python automation/counterfactual.py --report
Runs after the 14:00 ET live job (the previous day's SPX close is posted by then).
"""
import csv, datetime as dt, gzip, io, json, math, os, statistics, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from automation.fed_calendar import fed_event

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "data", "chain_log")
OUT = os.path.join(ROOT, "data", "counterfactual_ledger.jsonl")
LIVE = os.path.join(ROOT, "data", "live_condor_ledger.jsonl")
SLOTS = {"14:00": dict(k=1.0, cut=1.4, slot=14), "15:00": dict(k=0.5, cut=1.5, slot=15)}
FEE = 2.21
WING_PCT = float(os.environ.get("CONDOR_WING_PCT") or 0.15) / 100


def rows(path):
    if not os.path.exists(path):
        return []
    return list(csv.DictReader(io.StringIO(gzip.open(path, "rt").read())))


def live_rows():
    return [json.loads(l) for l in open(LIVE)] if os.path.exists(LIVE) else []


def alpha_by_slot(live):
    out = {}
    for s in (14, 15):
        a = []
        for r in live:
            if r.get("slot") == s and r.get("status") == "filled" and r.get("credit_frac") is not None:
                nat, mid, f = r.get("credit_frac_natural"), r.get("credit_frac_mid"), r.get("credit_frac")
                if nat is not None and mid is not None and mid - nat > 0.005:
                    a.append(min(1.25, max(0.0, (f - nat) / (mid - nat))))
        out[s] = statistics.median(a) if len(a) >= 3 else 0.8
    return out


def spx_closes():
    try:
        txt = urllib.request.urlopen("https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv", timeout=30).read().decode()
    except Exception as e:
        print(f"SPX closes unavailable: {str(e)[:80]}"); return {}
    out = {}
    for line in txt.strip().splitlines()[1:]:
        p = line.split(",")
        try:
            out[dt.datetime.strptime(p[0], "%m/%d/%Y").date().isoformat()] = float(p[-1])
        except Exception:
            continue
    return out


def condor(quotes, k):
    """quotes {(type, strike): (bid, ask)} for one time -> the live rule's condor (spot, W, ps, cs, nat, mid)."""
    mid = {key: (b + a) / 2 for key, (b, a) in quotes.items() if a > 0}
    ks = sorted({x for (t, x) in mid if ("C", x) in mid and ("P", x) in mid})
    if len(ks) < 4:
        return None
    k0 = min(ks, key=lambda x: abs(mid[("C", x)] - mid[("P", x)]))
    near = sorted(ks, key=lambda x: abs(x - k0))[:4]
    spot = statistics.median(x + mid[("C", x)] - mid[("P", x)] for x in near)
    atm = min(ks, key=lambda x: abs(x - spot))
    move = mid[("C", atm)] + mid[("P", atm)]
    strikes = sorted({x for (_, x) in quotes})
    gaps = [b - a for a, b in zip(strikes, strikes[1:]) if b > a]
    inc = min(gaps) if gaps else 1.0
    W = max(inc, math.floor(spot * WING_PCT / inc + 0.5) * inc)
    puts = [x for x in strikes if x < spot and ("P", x) in quotes and ("P", x - W) in quotes]
    calls = [x for x in strikes if x > spot and ("C", x) in quotes and ("C", x + W) in quotes]
    if not puts or not calls:
        return None
    ps = min(puts, key=lambda x: abs(x - (spot - k * move))); cs = min(calls, key=lambda x: abs(x - (spot + k * move)))
    b = lambda t, x: quotes[(t, x)][0]; a = lambda t, x: quotes[(t, x)][1]
    nat = b("P", ps) + b("C", cs) - a("P", ps - W) - a("C", cs + W)
    m = mid[("P", ps)] + mid[("C", cs)] - mid[("P", ps - W)] - mid[("C", cs + W)]
    return dict(spot=spot, W=W, ps=ps, cs=cs, nat=nat, mid=m)


def run(days=None):
    live = live_rows()
    alpha = alpha_by_slot(live)
    done = {(r["date"], r["slot"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    files = sorted(f for f in os.listdir(LOG) if f.startswith("strikes_"))
    spx = None
    new = []
    for f in files:
        d = f[8:18]
        if days and d not in days:
            continue
        if all((d, s["slot"]) in done for s in SLOTS.values()):
            continue
        if spx is None:
            spx = spx_closes()
        if d not in spx:
            print(f"{d}: no official SPX close yet -- later"); continue
        S = spx[d] / 10
        R = [r for r in rows(os.path.join(LOG, f)) if r["und"] == "XSP"]
        for t, cfg in SLOTS.items():
            if (d, cfg["slot"]) in done:
                continue
            Q = {(r["type"], float(r["strike"])): (float(r["bid"] or 0), float(r["ask"] or 0)) for r in R if r["time"] == t}
            c = condor(Q, cfg["k"]) if Q else None
            ev = fed_event(dt.date.fromisoformat(d))
            lr = [r for r in live if r.get("date") == d and r.get("slot") == cfg["slot"]]
            rr = next((r.get("range_ratio") for r in lr if r.get("range_ratio") is not None), None)
            row = dict(date=d, slot=cfg["slot"], fed_decision=ev == "Fed decision", fed_minutes=ev == "Fed minutes",
                       month_end=ev == "month-end", range_ratio=rr, range_skip=(rr is not None and rr >= cfg["cut"]),
                       live_traded=any(r.get("status") == "filled" for r in lr), alpha=round(alpha[cfg["slot"]], 3))
            if c and c["mid"] > 0.02:
                W = c["W"]
                fill = max(0.0, c["nat"] + alpha[cfg["slot"]] * (c["mid"] - c["nat"]))
                loss = min(max(c["ps"] - S, 0), W) + min(max(S - c["cs"], 0), W)
                ror = (fill - loss - FEE / 100) / (W - fill)
                row.update(wing_pct=round(W / c["spot"] * 100, 3), credit_frac_mid=round(c["mid"] / W, 4),
                           credit_frac_fill=round(fill / W, 4), settle_loss_frac=round(loss / W, 4), ror=round(ror, 4))
            else:
                row.update(ror=None, note="no condor priced")
            new.append(row)
    if new:
        with open(OUT, "a") as fh:
            for r in new:
                fh.write(json.dumps(r) + "\n")
    print(f"::notice::counterfactual: {len(new)} new slot-days; typical fill alpha {alpha}")
    return new


def report():
    R = [json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else []
    R = [r for r in R if r.get("ror") is not None]
    live = {r["date"]: r["ror"] for r in live_rows() if "ror" in r}
    by = {}
    for r in R:
        by.setdefault(r["date"], {})[r["slot"]] = r

    def book(w14, w15, skip):
        g, n = 0.0, 0
        for d, s in sorted(by.items()):
            day = 0.0
            for slot, w in ((14, w14), (15, w15)):
                r = s.get(slot)
                if r and not skip(r):
                    day += w * r["ror"]
            g += math.log1p(day); n += 1
        return (math.exp(g) - 1) * 100, n

    live_rule = lambda r: r["fed_decision"] or r["fed_minutes"] or r["month_end"] or r["range_skip"]
    no_minutes = lambda r: r["fed_decision"] or r["month_end"] or r["range_skip"]
    lines = []
    for name, w14, w15, sk in (("live rules, 50/50", .15, .15, live_rule), ("live rules, 1:2 tilt", .10, .20, live_rule),
                               ("no Fed-minutes skip, 50/50", .15, .15, no_minutes),
                               ("no skips at all, 50/50", .15, .15, lambda r: False)):
        tot, n = book(w14, w15, sk)
        lines.append(f"{name:28s}: {tot:+.1f}% over {n} days")
    traded = []
    for d, s in by.items():
        t = [s[k] for k in s if s[k]["live_traded"]]
        if d in live and t:                       # combine slots the way the live ledger does: P&L / total at risk
            risk = [1 - r["credit_frac_fill"] for r in t]
            traded.append((d, sum(r["ror"] * w for r, w in zip(t, risk)) / sum(risk)))
    if traded:
        lines.append(f"tracker vs live on {len(traded)} traded days: tracker mean {statistics.mean(x for _, x in traded)*100:+.1f}% "
                     f"vs live mean {statistics.mean(live[d] for d, _ in traded)*100:+.1f}% return on risk")
    print("\n".join(lines))
    return lines


# ---- structure variants (PRE-REGISTERED Dec 16 2026, docs/2026-10_strategy_research.md "S1/S2"), priced next to the
# live rule on the same logged chains, same fill model, same settlement; ratios only -> counterfactual_variants.jsonl
VOUT = os.path.join(ROOT, "data", "counterfactual_variants.jsonl")


def price_legs(quotes, ps, pw, cs, cw):
    """credit (natural, mid) and the widest side for a put spread ps/pw + call spread cs/cw (pw < ps <= cs < cw)."""
    need = [("P", ps), ("P", pw), ("C", cs), ("C", cw)]
    if not all(k in quotes and quotes[k][1] > 0 for k in need):
        return None
    b = lambda t, x: quotes[(t, x)][0]; a = lambda t, x: quotes[(t, x)][1]; m = lambda t, x: sum(quotes[(t, x)]) / 2
    return dict(nat=b("P", ps) + b("C", cs) - a("P", pw) - a("C", cw), mid=m("P", ps) + m("C", cs) - m("P", pw) - m("C", cw),
                width=max(ps - pw, cw - cs))


def variants(quotes, k):
    """S1 iron butterfly and S2 skewed-up condor for one slot's chain (None if the chain can't price them)."""
    c = condor(quotes, k)
    if not c:
        return {}
    mid = {key: (b + a) / 2 for key, (b, a) in quotes.items() if a > 0}
    spot, W = c["spot"], c["W"]
    strikes = sorted({x for (_, x) in quotes})
    atm = min((x for x in strikes if ("C", x) in mid and ("P", x) in mid), key=lambda x: abs(x - spot))
    move = mid[("C", atm)] + mid[("P", atm)]
    near = lambda t, target, cond: min((x for x in strikes if (t, x) in quotes and cond(x)), key=lambda x: abs(x - target), default=None)
    out = {}
    pw = near("P", spot - move, lambda x: x < atm); cw = near("C", spot + move, lambda x: x > atm)       # S1
    if pw is not None and cw is not None:
        out["iron_fly"] = dict(ps=atm, pw=pw, cs=atm, cw=cw)
    ps = near("P", spot - 0.75 * k * move, lambda x: x < spot); cs = near("C", spot + 1.25 * k * move, lambda x: x > spot)   # S2
    if ps is not None and cs is not None:
        out["skew_up"] = dict(ps=ps, pw=ps - W, cs=cs, cw=cs + W)
    out["live_rule"] = dict(ps=c["ps"], pw=c["ps"] - W, cs=c["cs"], cw=c["cs"] + W)
    return out


def run_variants():
    live = live_rows(); alpha = alpha_by_slot(live)
    done = {(r["date"], r["slot"], r["variant"]) for r in map(json.loads, open(VOUT))} if os.path.exists(VOUT) else set()
    spx = None; new = []
    for f in sorted(x for x in os.listdir(LOG) if x.startswith("strikes_")):
        d = f[8:18]
        if all((d, cfg["slot"], v) in done for cfg in SLOTS.values() for v in ("iron_fly", "skew_up", "live_rule")):
            continue
        spx = spx if spx is not None else spx_closes()
        if d not in spx:
            continue
        S = spx[d] / 10
        R = [r for r in rows(os.path.join(LOG, f)) if r["und"] == "XSP"]
        for t, cfg in SLOTS.items():
            Q = {(r["type"], float(r["strike"])): (float(r["bid"] or 0), float(r["ask"] or 0)) for r in R if r["time"] == t}
            ev = fed_event(dt.date.fromisoformat(d))
            for name, L in (variants(Q, cfg["k"]) if Q else {}).items():
                if (d, cfg["slot"], name) in done:
                    continue
                pr = price_legs(Q, L["ps"], L["pw"], L["cs"], L["cw"])
                if not pr or pr["mid"] <= 0.02:
                    continue
                fill = max(0.0, pr["nat"] + alpha[cfg["slot"]] * (pr["mid"] - pr["nat"]))
                loss = (max(L["ps"] - S, 0) - max(L["pw"] - S, 0)) + (max(S - L["cs"], 0) - max(S - L["cw"], 0))
                risk = pr["width"] - fill
                if risk <= 0:
                    continue
                new.append(dict(date=d, slot=cfg["slot"], variant=name, event=ev or "", ror=round((fill - loss - FEE / 100) / risk, 4),
                                credit_frac=round(fill / pr["width"], 4), width=pr["width"]))
    if new:
        with open(VOUT, "a") as fh:
            for r in new:
                fh.write(json.dumps(r) + "\n")
    # scoreboard (ratios only)
    allr = [json.loads(l) for l in open(VOUT)] if os.path.exists(VOUT) else []
    for slot in (14, 15):
        line = []
        for v in ("live_rule", "iron_fly", "skew_up"):
            x = [r["ror"] for r in allr if r["slot"] == slot and r["variant"] == v and not r["event"]]
            if x:
                line.append(f"{v} n={len(x)} mean {statistics.mean(x)*100:+.1f}% win {sum(r > 0 for r in x)/len(x)*100:.0f}% worst {min(x)*100:+.0f}%")
        print(f"::notice::variants slot {slot}: " + " | ".join(line))


if __name__ == "__main__":
    if "--variants" in sys.argv:
        run_variants(); sys.exit(0)
    if "--report" in sys.argv:
        report()
    else:
        run([a for a in sys.argv[1:] if not a.startswith("--")] or None)
