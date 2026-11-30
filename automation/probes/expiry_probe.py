import os, json, datetime as dt, urllib.request, urllib.parse
H={"APCA-API-KEY-ID":os.environ["ALPACA_API_KEY"],"APCA-API-SECRET-KEY":os.environ["ALPACA_SECRET_KEY"]}
d0=dt.date(2026,12,1); d1=d0+dt.timedelta(days=13)
for u in ("SPY","QQQ","IWM","XSP","XND","FEZ","EWG","EWJ","INDA","EWY","EFA","VGK","DIA"):
    exps=set(); tok=None
    try:
     for _ in range(5):
        q=dict(underlying_symbols=u,expiration_date_gte=str(d0),expiration_date_lte=str(d1),limit=1000)
        if tok: q["page_token"]=tok
        js=json.loads(urllib.request.urlopen(urllib.request.Request("https://paper-api.alpaca.markets/v2/options/contracts?"+urllib.parse.urlencode(q),headers=H),timeout=30).read())
        exps|={c["expiration_date"] for c in js.get("option_contracts") or []}
        tok=js.get("next_page_token")
        if not tok: break
    except Exception as e:
        print(f"::notice::{u}: error {str(e)[:120]}"); continue
    days=sorted(exps)
    print(f"::notice::{u}: expiries Dec 1-14 -> {len(days)}: " + ", ".join(dt.date.fromisoformat(x).strftime('%a %d') for x in days))
