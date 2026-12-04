"""Counts only (no headlines): Alpaca news per 15-minute bucket for whole trading days, queried AFTER the fact, to compare
with what the chain logger recorded live. Also: time from created_at to first availability can't be seen directly, so
we compare the totals."""
import datetime as dt, json, os, urllib.request, urllib.parse, collections
H = {"APCA-API-KEY-ID": os.environ["K"], "APCA-API-SECRET-KEY": os.environ["S"]}
for day in ("2026-12-01", "2026-12-02", "2026-12-03"):
    q = dict(start=f"{day}T14:45:00Z", end=f"{day}T21:00:00Z", limit=50, include_content="false", sort="asc")
    tok, b, n, src = None, collections.Counter(), 0, collections.Counter()
    while True:
        if tok: q["page_token"] = tok
        js = json.loads(urllib.request.urlopen(urllib.request.Request("https://data.alpaca.markets/v1beta1/news?" + urllib.parse.urlencode(q), headers=H), timeout=30).read())
        for x in js.get("news") or []:
            t = dt.datetime.fromisoformat(x["created_at"].replace("Z", "+00:00")) - dt.timedelta(hours=5)
            b[f"{t.hour:02d}:{t.minute // 15 * 15:02d}"] += 1; n += 1; src[x.get("source")] += 1
        tok = js.get("next_page_token")
        if not tok: break
    print(f"::notice::{day} 09:45-16:00 ET: {n} headlines now (sources {dict(src)}); per 15 min: " + " ".join(f"{k} {v}" for k, v in sorted(b.items())))
