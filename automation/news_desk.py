"""
automation/news_desk.py -- idea #3, the AI afternoon news desk (Dec 30, 2026; Connor: "Sure"). SHADOW ONLY: no orders,
no effect on any trade.

At ~13:40 ET each trading day Claude reads the market headlines published since the previous close (Alpaca news API,
headlines only) and rates the risk that the S&P 500 makes an unusually large move between 14:00 ET and the close --
above all SCHEDULED afternoon catalysts (Fed speakers, Treasury auctions, policy events, megacap news due after 14:00).
Logged to data/news_desk_ledger.jsonl (score + Claude's own one-line summary; no headline text is stored). The weekly
report scores it against the condor's traded and shadow days. Only headlines time-stamped before the run are used, so
nothing after the 14:00 ET entry can leak in.
"""
import datetime as dt, json, os, pathlib, urllib.parse, urllib.request
from zoneinfo import ZoneInfo
ROOT = pathlib.Path(__file__).resolve().parents[1]; ET = ZoneInfo("America/New_York")
LEDGER = ROOT / "data/news_desk_ledger.jsonl"
MODEL = os.environ.get("LLM_MODEL") or "claude-haiku-4-5-20251001"
K, S = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")


def get(path, **q):
    r = urllib.request.Request("https://data.alpaca.markets" + path + "?" + urllib.parse.urlencode(q), headers={"APCA-API-KEY-ID": K, "APCA-API-SECRET-KEY": S})
    return json.loads(urllib.request.urlopen(r, timeout=30).read())


def headlines(t0, t1):
    out, tok = [], None
    for _ in range(30):
        q = dict(start=t0.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), end=t1.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 limit=50, include_content="false", sort="desc")
        if tok:
            q["page_token"] = tok
        js = get("/v1beta1/news", **q)
        for n in js.get("news") or []:
            ts = dt.datetime.fromisoformat(n["created_at"].replace("Z", "+00:00")).astimezone(ET)
            out.append(f"{ts:%m-%d %H:%M} [{','.join((n.get('symbols') or [])[:4])}] {n.get('headline', '')}")
        tok = js.get("next_page_token")
        if not tok or len(out) >= 400:
            break
    return out


PROMPT = """You are the afternoon risk desk for a strategy that SELLS a same-day S&P 500 iron condor at 14:00 ET and holds it
to the 16:00 close. It loses when the index makes an unusually large move after 14:00. The options market already
prices ordinary volatility; your job is to flag SPECIFIC reasons the 14:00-16:00 window may move more than usual today.

Today is {day} ({dow}). Below are market headlines published since yesterday's close up to {now} ET (newest first).
Look for: scheduled events AFTER 14:00 ET today (Fed officials speaking, Treasury auction results at 13:00, policy or
tariff announcements, court rulings, megacap or index-moving news expected this afternoon, geopolitical deadlines),
unresolved breaking stories that could escalate, and holiday / quarter-end / index-rebalance flows into the close.
Ignore things that already happened and were absorbed before 14:00 unless they are still developing.

Reply with ONLY a JSON object: {{"score": <0-10, 5 = a normal day>, "catalysts": ["<short, your own words>", ...],
"summary": "<one sentence, your own words>"}}

HEADLINES:
{h}"""


def main():
    now = dt.datetime.now(ET); day = now.date()
    if day.weekday() >= 5:
        return
    rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []
    if any(r.get("date") == day.isoformat() for r in rows) and os.environ.get("NEWS_DESK_DRY") != "1":
        print("::notice::news desk: already scored today"); return
    dry = os.environ.get("NEWS_DESK_DRY") == "1"
    if now.time() >= dt.time(14, 0) and not dry:
        print("::warning::news desk: too late (after the 14:00 ET entry) -- not scored today, to avoid look-ahead"); return
    prev = now - dt.timedelta(days=3 if day.weekday() == 0 else 1)
    t0 = prev.replace(hour=16, minute=0, second=0, microsecond=0)
    hs = headlines(t0, now)
    import anthropic
    msg = anthropic.Anthropic().messages.create(model=MODEL, max_tokens=400, messages=[{"role": "user", "content": PROMPT.format(
        day=day.isoformat(), dow=day.strftime("%A"), now=now.strftime("%H:%M"), h="\n".join(hs[:300]) or "(no headlines)")}])
    txt = msg.content[0].text.strip()
    try:
        j = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
    except Exception:
        j = {"score": None, "catalysts": [], "summary": "unparseable reply"}
    row = {"date": day.isoformat(), "scored_at": now.strftime("%H:%M"), "n_headlines": len(hs), "score": j.get("score"),
           "catalysts": [str(c)[:80] for c in (j.get("catalysts") or [])][:6], "summary": str(j.get("summary", ""))[:200], "model": MODEL}
    if dry:
        print(f"::notice::DRY RUN (not logged): {json.dumps(row)}"); return
    with open(LEDGER, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(f"::notice::news desk {day}: score {row['score']} from {len(hs)} headlines -- {row['summary']}")


if __name__ == "__main__":
    main()
