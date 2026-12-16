"""
automation/chain_logger.py
==========================
Same-day option chain logger (Connor, Nov 24, 2026: "I'd rather just start collecting this data via Alpaca"). Builds
our own history of what same-day premium actually pays, so the thin-credit rule, $1 vs wider wings, other entry times
and real trading costs can be tested on our own data instead of a ThetaData month.

Runs as one long job started by the exact-time dispatcher's 09:15 CT live-stack trigger (GitHub cron runs hours late:
shadow #11 never caught a single slot from Nov 15-24 because of it). Every 15 minutes from 10:00 to 15:45 ET, for SPY,
QQQ and XSP same-day expiries, it takes one chain snapshot and records DERIVED values only (public repo; raw vendor
quotes are not redistributed):
  spot (XSP by put-call parity), ATM straddle mid / natural, and for each k in K_GRID (shorts k implied moves out) and
  each wing in WINGS ($): iron condor, put spread and call spread credits at natural and mid, the strikes, and the
  bid-ask width of the four legs as a share of the condor's mid credit.
Settlement (the 4pm close vs the strikes) is computed later in research from daily closes, so nothing is kept open.
It also starts shadow #11 (automation/shadow_premium.py) inside its noon / 2pm / 3pm windows, which its own cron misses.
Output: data/chain_log/YYYY-MM-DD.csv.gz (one row per underlying x time x k x wing).
Depth (Nov 30, scaling question): quoted sizes on the four legs at the natural prices (natural_depth = the smallest),
to find where each product's depth runs out (XSP -> SPY -> SPX switch points). Old files lack these columns.
Open interest (Nov 28): once a day, each same-day contract's open interest (OCC, as of the prior close) ->
data/chain_log/oi_YYYY-MM-DD.csv.gz (und, type, strike, open_interest) -- the input for a dealer-gamma estimate.
News (Nov 28, Connor: market-moving news isn't just the Fed -- wars, layoffs, CEO news...): each snapshot also counts
Alpaca news headlines (Benzinga) published in the last 15 minutes, in total and by keyword theme (war/geopolitics,
tariffs/trade, Fed/rates, layoffs, mega-cap CEO/company shocks, crisis words). Counts only (no headline text: vendor
content, public repo) -> data/chain_log/news_YYYY-MM-DD.csv.gz. For a pre-registered "news-shock skip" test later.
Keys: ALPACA_API_KEY / ALPACA_SECRET_KEY (data; paper key is enough). `--once` takes a single snapshot now (testing).
"""
import csv
import datetime as dt
import gzip
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
ET = ZoneInfo("America/New_York")
OUT = ROOT / "data" / "chain_log"
DATA, TRADE = "https://data.alpaca.markets", "https://paper-api.alpaca.markets"
UNDS = ("SPY", "QQQ", "XSP", "XND", "IWM", "DJX")   # DJX (Dow 1/100, cash-settled, daily expiries since May 2026, tradable on Alpaca) added Dec 4   # SPX: not served by Alpaca (checked Nov 30)   # XND = Nasdaq-100 micro index option (QQQ-sized, cash-settled), added Nov 30 to compare with QQQ/XSP; IWM (Russell 2000, daily expiries) added Nov 30
K_GRID = (0.5, 0.75, 1.0, 1.25, 1.5)
WINGS = (1, 2, 5)
FIRST, LAST = dt.time(10, 0), dt.time(15, 45)
SHADOW_AT = (dt.time(12, 5), dt.time(14, 5), dt.time(15, 5))
FIELDS = ["date", "time", "und", "feed", "spot", "straddle_mid", "straddle_nat", "k", "wing", "ps", "cs",
          "condor_nat", "condor_mid", "put_nat", "put_mid", "call_nat", "call_mid", "leg_spread_share", "n_quotes",
          "natural_depth", "short_put_bid_size", "short_call_bid_size", "long_put_ask_size", "long_call_ask_size",
          "atm_call_sizes"]


def get(base, path, **q):
    h = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"],
         "Accept": "application/json"}
    url = base + path + ("?" + urllib.parse.urlencode(q) if q else "")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"GET {path} -> {e.code}: {e.read().decode('utf-8', 'replace')[:200]}")


def chain(und, day):
    """{(type 'C'/'P', strike): (bid, ask)} for today's expiry, near the money; first feed that answers."""
    last = None
    for feed in ("opra", "indicative"):
        out, tok = {}, None
        try:
            while True:
                q = dict(feed=feed, limit=1000, expiration_date=(exp or day).isoformat())
                if tok:
                    q["page_token"] = tok
                js = get(DATA, f"/v1beta1/options/snapshots/{und}", **q)
                for sym, s in (js.get("snapshots") or {}).items():
                    lq = s.get("latestQuote") or {}
                    bp, ap = float(lq.get("bp") or 0), float(lq.get("ap") or 0)
                    if ap > 0:
                        tail = sym[-15:]                       # yymmdd + C/P + 8-digit strike x1000
                        out[(tail[6], int(tail[7:]) / 1000)] = (bp, ap, float(lq.get("bs") or 0), float(lq.get("as") or 0))
                tok = js.get("next_page_token")
                if not tok:
                    break
            if out:
                return out, feed
            last = f"{feed}: empty"
        except Exception as e:
            last = f"{feed}: {str(e)[:120]}"
    raise RuntimeError(f"no chain for {und} ({last})")


def spot_of(und, Q):
    """Put-call parity at the strike where call and put mids are closest (works for XSP, which has no stock quote)."""
    ks = [k for (t, k) in Q if t == "C" and ("P", k) in Q]
    mid = lambda x: (x[0] + x[1]) / 2
    par = {k: mid(Q[("C", k)]) - mid(Q[("P", k)]) for k in ks}
    k0 = min(par, key=lambda k: abs(par[k]))
    return k0 + par[k0]


def rows_for(und, now, Q, feed):
    S = spot_of(und, Q)
    ks = sorted({k for (t, k) in Q if ("C", k) in Q and ("P", k) in Q})
    atm = min(ks, key=lambda k: abs(k - S))
    c, p = Q[("C", atm)], Q[("P", atm)]
    M = (c[0] + c[1]) / 2 + (p[0] + p[1]) / 2
    nat_str = c[0] + p[0]
    out = []
    for k in K_GRID:
        lo, hi = S - k * M, S + k * M
        # Dec 7: nearest listed strike (below / above the price) to price -/+ k x move -- the live rule since Dec 3
        # (was rounding outward, so the logged k-grid no longer matched the live trades)
        puts = [x for x in ks if x < S and ("P", x) in Q]
        calls = [x for x in ks if x > S and ("C", x) in Q]
        if not puts or not calls:
            continue
        ps, cs = min(puts, key=lambda x: abs(x - lo)), min(calls, key=lambda x: abs(x - hi))
        for w in WINGS:
            lp, lc = ("P", ps - w), ("C", cs + w)
            if lp not in Q or lc not in Q:
                continue
            sp, sc_, bp_, bc = Q[("P", ps)], Q[("C", cs)], Q[lp], Q[lc]
            put_nat, put_mid = sp[0] - bp_[1], (sp[0] + sp[1]) / 2 - (bp_[0] + bp_[1]) / 2
            call_nat, call_mid = sc_[0] - bc[1], (sc_[0] + sc_[1]) / 2 - (bc[0] + bc[1]) / 2
            cmid = put_mid + call_mid
            spread = sum(x[1] - x[0] for x in (sp, sc_, bp_, bc))
            depth = min(sp[2], sc_[2], bp_[3], bc[3])               # contracts quoted at the natural prices
            out.append(dict(date=now.date().isoformat(), time=f"{now:%H:%M}", und=und, feed=feed, spot=round(S, 3),
                            straddle_mid=round(M, 4), straddle_nat=round(nat_str, 4), k=k, wing=w, ps=ps, cs=cs,
                            condor_nat=round(put_nat + call_nat, 4), condor_mid=round(cmid, 4),
                            put_nat=round(put_nat, 4), put_mid=round(put_mid, 4), call_nat=round(call_nat, 4),
                            call_mid=round(call_mid, 4),
                            leg_spread_share=round(spread / cmid, 4) if cmid > 0 else None, n_quotes=len(Q),
                            natural_depth=depth, short_put_bid_size=sp[2], short_call_bid_size=sc_[2],
                            long_put_ask_size=bp_[3], long_call_ask_size=bc[3], atm_call_sizes=f"{c[2]:g}/{c[3]:g}"))
    return out


def snapshot(now, day=None):
    rows, notes = [], []
    for und in UNDS:
        try:
            Q, feed = chain(und, day or now.date())
            r = rows_for(und, now, Q, feed)
            rows += r
            notes.append(f"{und} {len(Q)} quotes ({feed}), {len(r)} rows")
        except Exception as e:
            notes.append(f"{und} error: {str(e)[:120]}")
    return rows, notes


STRIKE_UNDS = ("SPY", "XSP")
STRIKE_AT = ("14:00", "15:00", "15:45", "15:55")   # ET; 15:55 is an extra mark for this file only
STRIKE_FIELDS = ["date", "time", "und", "feed", "type", "strike", "bid", "ask", "bid_size", "ask_size", "iv", "delta",
                 "gamma", "day_volume", "last"]


def strike_rows(und, now, day, exp=None, label=None):
    """Dec 4 (dealer-gamma / pinning tests, pre-registered D1-D2): every 0DTE contract within 3% of the price, with
    greeks, IV and the day's volume (0DTE open interest is mostly opened intraday, so volume matters)."""
    for feed in ("opra", "indicative"):
        out, tok = [], None
        try:
            while True:
                q = dict(feed=feed, limit=1000, expiration_date=(exp or day).isoformat())
                if tok:
                    q["page_token"] = tok
                js = get(DATA, f"/v1beta1/options/snapshots/{und}", **q)
                for sym, s in (js.get("snapshots") or {}).items():
                    tail = sym[-15:]
                    lq, g, db, lt = (s.get("latestQuote") or {}), (s.get("greeks") or {}), (s.get("dailyBar") or {}), (s.get("latestTrade") or {})
                    out.append(dict(date=day.isoformat(), time=f"{now:%H:%M}", und=label or und, feed=feed, type=tail[6],
                                    strike=int(tail[7:]) / 1000, bid=lq.get("bp"), ask=lq.get("ap"), bid_size=lq.get("bs"),
                                    ask_size=lq.get("as"), iv=s.get("impliedVolatility"), delta=g.get("delta"),
                                    gamma=g.get("gamma"), day_volume=db.get("v"), last=lt.get("p")))
                tok = js.get("next_page_token")
                if not tok:
                    break
            if out:
                mids = {(r["type"], r["strike"]): (float(r["bid"] or 0) + float(r["ask"] or 0)) / 2 for r in out}
                ks = sorted({k for (t, k) in mids if ("C", k) in mids and ("P", k) in mids})
                if ks:
                    k0 = min(ks, key=lambda k: abs(mids[("C", k)] - mids[("P", k)]))
                    spot = k0 + mids[("C", k0)] - mids[("P", k0)]
                    out = [r for r in out if abs(r["strike"] / spot - 1) <= 0.03]
                return out
        except Exception as e:
            print(f"strikes {und} {feed}: {str(e)[:120]}")
    return []


def save_strikes(now, day):
    rows = []
    for und in STRIKE_UNDS:
        rows += strike_rows(und, now, day)
    # Dec 16 (C9, pre-registered): the NEXT XSP expiry (1DTE) at the live entry times, logged as und "XSP1DTE"
    # (the existing 0DTE analyses filter und == "XSP", so they're unaffected). Scored against the next day's close.
    if now.strftime("%H:%M") in ("14:00", "15:00"):
        for k in range(1, 6):
            exp = day + dt.timedelta(days=k)
            if exp.weekday() >= 5:
                continue
            r1 = strike_rows("XSP", now, day, exp=exp, label="XSP1DTE")
            if r1:
                rows += r1
                break
    if rows and "--once" not in sys.argv:
        f = OUT / f"strikes_{day.isoformat()}.csv.gz"
        old = gzip.open(f, "rt").read() if f.exists() else ""
        buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=STRIKE_FIELDS)
        if not old:
            w.writeheader()
        w.writerows(rows)
        OUT.mkdir(parents=True, exist_ok=True)
        with gzip.open(f, "wt") as fh:
            fh.write(old + buf.getvalue())
    return len(rows)


VIX_SERIES = ("VIX1D", "VIX9D", "VIX", "VIX3M")


def save_vix_term():
    """Dec 4 (pre-registered D8): Cboe's published daily closes for the VIX term structure, appended once a day."""
    import urllib.request as ur
    f = ROOT / "data" / "vix_term.csv"
    have = set(l.split(",")[0] for l in f.read_text().splitlines()[1:]) if f.exists() else set()
    vals = {}
    for s in VIX_SERIES:
        try:
            txt = ur.urlopen(f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{s}_History.csv", timeout=30).read().decode()
            for line in txt.strip().splitlines()[1:]:
                parts = line.split(",")
                d = dt.datetime.strptime(parts[0], "%m/%d/%Y").date().isoformat()
                vals.setdefault(d, {})[s] = parts[-1]
        except Exception as e:
            print(f"vix term {s}: {str(e)[:100]}")
    new = [d for d in sorted(vals) if d not in have and len(vals[d]) == len(VIX_SERIES)]
    if new:
        with open(f, "a") as fh:
            if not have:
                fh.write("date," + ",".join(VIX_SERIES) + "\n")
            for d in new:
                fh.write(d + "," + ",".join(vals[d][s] for s in VIX_SERIES) + "\n")
    return len(new)


def save(rows, day):
    if not rows:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{day.isoformat()}.csv.gz"
    old = gzip.open(f, "rt").read() if f.exists() else ""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS)
    if not old:
        w.writeheader()
    w.writerows(rows)
    with gzip.open(f, "wt") as fh:
        fh.write(old + buf.getvalue())


def save_oi(day):
    """Open interest of today's expiries (public OCC data via Alpaca's contracts endpoint)."""
    rows = []
    for und in UNDS:
        tok = None
        while True:
            q = dict(underlying_symbols=und, expiration_date=day.isoformat(), limit=1000)
            if tok:
                q["page_token"] = tok
            try:
                js = get(TRADE, "/v2/options/contracts", **q)
            except Exception as e:
                print(f"open interest {und}: {str(e)[:120]}"); break
            for c in js.get("option_contracts") or []:
                if c.get("open_interest") not in (None, ""):
                    rows.append(dict(und=und, type=c["type"][0].upper(), strike=float(c["strike_price"]),
                                     open_interest=int(float(c["open_interest"])), oi_date=c.get("open_interest_date")))
            tok = js.get("next_page_token")
            if not tok:
                break
    if rows and "--once" not in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        with gzip.open(OUT / f"oi_{day.isoformat()}.csv.gz", "wt") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


THEMES = {
    "geopolitics": ("war", "invasion", "missile", "airstrike", "strike on", "military", "troops", "attack", "nuclear",
                    "ceasefire", "sanction", "conflict", "terror"),
    "trade": ("tariff", "trade war", "export ban", "import ban", "embargo", "trade deal"),
    "fed_rates": ("fed ", "federal reserve", "fomc", "powell", "warsh", "rate cut", "rate hike", "treasury yield",
                  "bond yield", "inflation"),
    "layoffs": ("layoff", "lay off", "job cuts", "cutting jobs", "workforce reduction"),
    "ceo_shock": ("ceo resign", "ceo steps down", "ceo departure", "ousted", "fired ceo", "accounting", "fraud",
                  "investigation", "subpoena", "recall", "guidance cut", "profit warning"),
    "crisis": ("crash", "plunge", "selloff", "sell-off", "circuit breaker", "halt", "default", "bankruptcy",
               "shutdown", "emergency", "downgrade", "bank run", "contagion"),
}
MEGA = ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "TSLA", "AVGO", "BRK.B", "JPM", "SPY", "QQQ")


def news_counts(t0, t1):
    """Headline counts in [t0, t1): total, mega-cap / index tagged, and per theme (headline text is not kept)."""
    out = {"news_n": 0, "news_mega": 0, **{f"news_{k}": 0 for k in THEMES}}
    tok = None
    for _ in range(20):
        q = dict(start=t0.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 end=t1.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), limit=50, include_content="false",
                 sort="asc")
        if tok:
            q["page_token"] = tok
        js = get(DATA, "/v1beta1/news", **q)
        for n in js.get("news") or []:
            h = (n.get("headline") or "").lower()
            out["news_n"] += 1
            if set(n.get("symbols") or []) & set(MEGA):
                out["news_mega"] += 1
            for k, words in THEMES.items():
                if any(w in h for w in words):
                    out[f"news_{k}"] += 1
        tok = js.get("next_page_token")
        if not tok:
            break
    return out


def save_news(row, day):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"news_{day.isoformat()}.csv.gz"
    old = gzip.open(f, "rt").read() if f.exists() else ""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(row))
    if not old:
        w.writeheader()
    w.writerow(row)
    with gzip.open(f, "wt") as fh:
        fh.write(old + buf.getvalue())


def market_open():
    try:
        return bool(get(TRADE, "/v2/clock").get("is_open"))
    except Exception:
        return True


def main():
    if not os.environ.get("ALPACA_API_KEY"):
        print("::notice::chain logger: no ALPACA_API_KEY -- skipped"); return
    if "--once" in sys.argv:
        now = dt.datetime.now(ET)
        day = now.date()
        if now.time() >= dt.time(16, 0) or day.weekday() >= 5:      # after the close: test on the next expiry
            day += dt.timedelta(days=1)
            while day.weekday() >= 5:
                day += dt.timedelta(days=1)
        rows, notes = snapshot(now, day)
        oi = save_oi(day)
        notes.append(f"strike rows {save_strikes(now, day)}")
        try:
            t1 = dt.datetime.now(ET)
            nc = news_counts(t1 - dt.timedelta(hours=24), t1)
            notes.append("news last 24h: " + ", ".join(f"{k[5:]} {v}" for k, v in nc.items()))
        except Exception as e:
            notes.append(f"news error: {str(e)[:120]}")
        print("::notice::chain logger test: " + "; ".join(notes) + f"; open interest rows {len(oi)} "
              f"(non-zero {sum(1 for r in oi if r['open_interest'] > 0)})")
        if rows:
            r = [x for x in rows if x["k"] == 1.0 and x["wing"] == 1]
            print("::notice::k=1, $1 wings: " + "; ".join(f"{x['und']} condor nat {x['condor_nat']} mid {x['condor_mid']} "
                                                         f"spread/credit {x['leg_spread_share']} depth {x['natural_depth']:g}" for x in r))
        return
    now = dt.datetime.now(ET)
    if now.time() > LAST or not market_open():
        print(f"::notice::chain logger: nothing to do ({now:%H:%M} ET, market open: {market_open()})"); return
    marks = [dt.datetime.combine(now.date(), dt.time(h, m), ET) for h in range(10, 16) for m in (0, 15, 30, 45)]
    marks = [m for m in marks if FIRST <= m.time() <= LAST]
    shadow = [dt.datetime.combine(now.date(), t, ET) for t in SHADOW_AT]
    # Dec 15 (Connor): later-entry test (pre-registered for the Feb-Mar review as C8) -- does entering after the
    # top-of-hour jolt (+20% bigger first 5-minute bar after 14:00 / 15:00 ET) raise net return? Extra full-chain
    # marks at :05 and :10 past each live slot, so the counterfactual can price :58 vs :05 vs :10 on the same day.
    extra = [dt.datetime.combine(now.date(), dt.time(h, m), ET) for h, m in ((14, 5), (14, 10), (15, 5), (15, 10), (15, 55))]
    events = sorted([(m, "snap") for m in marks] + [(s, "shadow") for s in shadow] + [(e, "strikes") for e in extra])
    done, total = 0, 0
    oi = save_oi(now.date())
    print(f"open interest: {len(oi)} contracts", flush=True)
    for when, kind in events:
        if dt.datetime.now(ET) > when + dt.timedelta(minutes=10):
            continue                                            # started late: skip what has passed
        time.sleep(max(0.0, (when - dt.datetime.now(ET)).total_seconds()))
        if kind == "shadow":
            r = subprocess.run([sys.executable, str(ROOT / "automation" / "shadow_premium.py")], capture_output=True, text=True)
            print(f"shadow #11 at {when:%H:%M}: exit {r.returncode}; " + " | ".join(
                l for l in (r.stdout + r.stderr).splitlines() if "::" in l or "ERROR" in l)[-400:])
            continue
        if not market_open():                                   # early close (e.g. the day after Thanksgiving)
            print(f"{when:%H:%M} market closed -- stopping"); break
        if kind == "strikes":
            print(f"{when:%H:%M} strikes: {save_strikes(dt.datetime.now(ET), now.date())} rows", flush=True); continue
        t = dt.datetime.now(ET)
        if f"{when:%H:%M}" in STRIKE_AT:
            notes_s = save_strikes(t, now.date())
            print(f"{when:%H:%M} strikes: {notes_s} rows", flush=True)
        rows, notes = snapshot(t)
        save(rows, now.date())
        try:
            nc = news_counts(t - dt.timedelta(minutes=15), t)
            save_news({"date": now.date().isoformat(), "time": f"{t:%H:%M}", **nc}, now.date())
            notes.append(f"news {nc['news_n']} (themes {sum(v for k, v in nc.items() if k not in ('news_n', 'news_mega'))})")
        except Exception as e:
            notes.append(f"news error: {str(e)[:80]}")
        done += 1; total += len(rows)
        print(f"{when:%H:%M} " + "; ".join(notes), flush=True)
    try:
        print(f"vix term structure: {save_vix_term()} new days")
    except Exception as e:
        print(f"vix term: {str(e)[:120]}")
    print(f"::notice::chain logger {now.date()}: {done} snapshots, {total} rows")


if __name__ == "__main__":
    main()
