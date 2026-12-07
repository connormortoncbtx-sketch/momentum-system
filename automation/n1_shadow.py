"""
automation/n1_shadow.py -- SHADOW ONLY (Dec 7, 2026; Connor: "whatever you think"). Each day after 15:00 ET, log what
the N1 pooled late-move model (pre-registered, research/condor_pooled_nn.py) would have said about today's two condor
entries: "would skip" if its prediction is in its top-10% zone. It changes nothing in the live system.
Judged at the Feb-Mar review on the 3pm-ET slot (the slot where it passed in both test periods): days it flags vs days
it doesn't, using the live ledger's return on risk.
Ledger: data/n1_shadow.jsonl (date, predictions, flags, range ratios -- no dollars). Bars: SPY 5-minute (SIP, IEX
fallback), unadjusted -- the model uses only ratios, so adjustment doesn't matter.
"""
import datetime as dt, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from automation.live_condor import ET, api, DATA_API
from automation.n1_model import load, predict, features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(ROOT, "data", "n1_shadow.jsonl")
ENTRY = {14: 54, 15: 66}


def vix_ratio(day):
    rows = [l.strip().split(",") for l in open(os.path.join(ROOT, "data", "vix_term.csv")).read().splitlines()[1:]]
    hdr = open(os.path.join(ROOT, "data", "vix_term.csv")).readline().strip().split(",")
    j = hdr.index("VIX")
    v = [(r[0], float(r[j])) for r in rows if r[0] < day.isoformat() and r[j]]
    v = v[-20:]
    return v[-1][1] / np.mean([x for _, x in v]) if len(v) == 20 else None


def session_bars(day):
    raw, start = [], dt.datetime.combine(day - dt.timedelta(days=45), dt.time(9, 30), ET).isoformat()
    end = dt.datetime.combine(day, dt.time(16, 0), ET).isoformat()
    for live in (True, False):
        for feed in ("sip", "iex"):
            try:
                raw, tok = [], None
                while True:                                   # paginate: the endpoint pages even under `limit`
                    q = dict(symbols="SPY", timeframe="5Min", start=start, end=end, limit=10000, adjustment="raw", feed=feed)
                    if tok:
                        q["page_token"] = tok
                    js = api("GET", "/v2/stocks/bars", base=DATA_API, live=live, **q)
                    raw += js.get("bars", {}).get("SPY", [])
                    tok = js.get("next_page_token")
                    if not tok:
                        break
                if len(raw) > 500:
                    break
            except Exception as e:
                print(f"bars {feed}: {str(e)[:80]}")
        if len(raw) > 500:
            break
    print(f"bars: {len(raw)}")
    by = {}
    for b in raw:
        t = dt.datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(ET)
        i = (t.hour * 60 + t.minute - 570) // 5
        if 0 <= i < 78:
            by.setdefault(t.date(), {})[i] = (b["o"], b["h"], b["l"], b["c"])
    out = []
    for d in sorted(by):
        if d > day:
            continue
        bars = by[d]
        need = 78 if d < day else max(ENTRY.values())
        if all(i in bars for i in range(need)):
            arr = np.array([bars.get(i, bars[need - 1]) for i in range(78)], float)
            out.append((d, arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]))
    return out


def run(day=None):
    day = day or dt.datetime.now(ET).date()
    days = session_bars(day)
    if not days or days[-1][0] != day or len(days) < 21:
        print(f"::notice::n1 shadow {day}: not enough bars ({len(days)} sessions)"); return None
    vr = vix_ratio(day)
    if vr is None:
        print(f"::notice::n1 shadow {day}: no VIX history"); return None
    row = {"date": day.isoformat(), "vix_ratio": round(vr, 3)}
    for hh, n in ENTRY.items():
        m = load(str(hh))
        X, S, rso = features(days, n, vr)
        p = predict(m, X, S)
        cut = 1.4 if hh == 14 else 1.5
        row.update({f"pred{hh}": round(p, 4), f"thr{hh}": round(float(m["thr"]), 4), f"model_skip{hh}": bool(p >= float(m["thr"])),
                    f"range{hh}": round(float(rso), 3), f"range_skip{hh}": bool(rso >= cut)})
    if "--dry" not in sys.argv:
        done = {json.loads(l)["date"] for l in open(LEDGER)} if os.path.exists(LEDGER) else set()
        if row["date"] not in done:
            with open(LEDGER, "a") as fh:
                fh.write(json.dumps(row) + "\n")
    say = lambda hh: "WOULD SKIP" if row[f"model_skip{hh}"] else "trade"
    print(f"::notice::n1 shadow {day}: 2pm-ET slot {say(14)} (pred {row['pred14']:+.3f} vs {row['thr14']:+.3f}); "
          f"3pm-ET slot {say(15)} (pred {row['pred15']:+.3f} vs {row['thr15']:+.3f}); range ratios {row['range14']}/{row['range15']}")
    return row


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:                                   # backfill: python automation/n1_shadow.py 2026-12-01 2026-12-02 ...
        for a in args:
            run(dt.date.fromisoformat(a))
    else:
        run()
