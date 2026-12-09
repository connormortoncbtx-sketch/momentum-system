"""Alpaca news archive coverage: headline counts, sources and minute timestamps in the 13:00-16:15 ET window for
sample days 2018-2026. Counts only (no headlines) in the public log."""
import collections, json, os, urllib.request, urllib.parse, datetime as dt
H = {"APCA-API-KEY-ID": os.environ["K"], "APCA-API-SECRET-KEY": os.environ["S"]}
def news(start, end):
    out, tok = [], None
    while True:
        q = dict(start=start, end=end, limit=50, include_content="false", sort="asc")
        if tok: q["page_token"] = tok
        js = json.loads(urllib.request.urlopen(urllib.request.Request("https://data.alpaca.markets/v1beta1/news?" + urllib.parse.urlencode(q), headers=H), timeout=30).read())
        out += js.get("news") or []
        tok = js.get("next_page_token")
        if not tok or len(out) > 2000: break
    return out
for d in ["2018-02-05", "2018-10-10", "2019-08-05", "2020-03-12", "2021-06-16", "2022-05-18", "2022-09-13", "2023-03-10",
          "2024-04-15", "2024-08-05", "2025-04-03", "2025-10-10", "2026-06-17", "2026-11-18", "2026-12-02"]:
    utc_off = 4 if 3 <= int(d[5:7]) <= 10 else 5          # rough EDT/EST
    s = f"{d}T{13 + utc_off:02d}:00:00Z"; e = f"{d}T{16 + utc_off:02d}:15:00Z"
    try:
        n = news(s, e)
    except Exception as ex:
        print(f"::notice::{d}: error {str(ex)[:80]}"); continue
    src = collections.Counter(x.get("source") for x in n)
    mins = collections.Counter(x.get("created_at", "")[14:16] for x in n)
    spread = len([m for m in mins if m not in ("00", "30")])
    syms = sum(1 for x in n if x.get("symbols"))
    print(f"::notice::{d}: {len(n)} headlines in 13:00-16:15 ET | sources {dict(src.most_common(3))} | minutes used {len(mins)} "
          f"(not :00/:30: {spread}) | with tickers {syms}")
