"""automation/probes/sp500_changes.py -- S&P 500 current members and the change history from Wikipedia's MediaWiki API
(action=parse; an official API, no page scraping). Writes data/sp500_current.csv and data/sp500_changes.csv (public)."""
import io, json, urllib.request, urllib.parse
import pandas as pd
url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(dict(action="parse", page="List of S&P 500 companies", prop="text", format="json", formatversion=2))
html = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "momentum-research/1.0 (research use)"}), timeout=60).read())["parse"]["text"]
t = pd.read_html(io.StringIO(html))
cur = next(x for x in t if any("Symbol" in str(c) for c in x.columns))
chg = next(x for x in t if any("Added" in str(c) for c in (x.columns.get_level_values(0) if hasattr(x.columns, "levels") else x.columns)))
cur.to_csv("data/sp500_current.csv", index=False)
chg.columns = ["_".join(str(x) for x in c if "Unnamed" not in str(x)).strip("_") if isinstance(c, tuple) else str(c) for c in chg.columns]
chg.to_csv("data/sp500_changes.csv", index=False)
print(f"::notice::current members {len(cur)}; change rows {len(chg)}; columns {list(chg.columns)}; oldest change {chg.iloc[-1, 0]}")
