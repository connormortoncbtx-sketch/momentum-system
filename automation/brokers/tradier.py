"""
automation/brokers/tradier.py -- minimal Tradier client for the XSP condor (Dec 4, 2026; transition plan in the Project
doc claude/tradier_transition.md). Nothing live uses this yet.

Auth: Bearer token. TRADIER_ENV=sandbox (default; paper, 15-minute delayed data) or production.
  sandbox token -> secret TRADIER_SANDBOX_TOKEN, production -> TRADIER_TOKEN (never in chat or logs).
Endpoints used (Tradier Brokerage API v1):
  GET  /user/profile                                  -> account id(s)
  GET  /accounts/{id}/balances | /positions | /orders | /history
  GET  /markets/options/expirations?symbol=XSP | /markets/options/chains?symbol=XSP&expiration=YYYY-MM-DD
  GET  /markets/quotes?symbols=...
  POST /accounts/{id}/orders  class=multileg, symbol, type=credit|debit|even|market, duration=day, price,
       option_symbol[i], side[i] (buy_to_open|sell_to_open|buy_to_close|sell_to_close), quantity[i]; preview=true
  GET/DELETE /accounts/{id}/orders/{order_id}
"""
import json, os, urllib.parse, urllib.request

BASES = {"sandbox": "https://sandbox.tradier.com/v1", "production": "https://api.tradier.com/v1"}


class Tradier:
    def __init__(self, env=None, token=None, account=None):
        self.env = env or os.environ.get("TRADIER_ENV", "sandbox")
        self.base = BASES[self.env]
        self.token = token or os.environ["TRADIER_SANDBOX_TOKEN" if self.env == "sandbox" else "TRADIER_TOKEN"]
        self._account = account or os.environ.get("TRADIER_ACCOUNT")

    def req(self, method, path, form=None, **q):
        url = self.base + path + ("?" + urllib.parse.urlencode(q) if q else "")
        data = urllib.parse.urlencode(form).encode() if form is not None else None
        r = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": f"Bearer {self.token}", "Accept": "application/json",
            **({"Content-Type": "application/x-www-form-urlencoded"} if data else {})})
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                body = resp.read()
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{method} {path} -> {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")

    @staticmethod
    def _list(x):
        return [] if x in (None, "null") else (x if isinstance(x, list) else [x])

    # ---------------------------------------------------------------- account
    @property
    def account(self):
        if not self._account:
            p = self.req("GET", "/user/profile")["profile"]
            accts = self._list(p.get("account"))
            self._account = accts[0]["account_number"]
        return self._account

    def balances(self):
        return self.req("GET", f"/accounts/{self.account}/balances").get("balances", {})

    def positions(self):
        """{occ_symbol: signed qty}"""
        js = self.req("GET", f"/accounts/{self.account}/positions").get("positions")
        return {p["symbol"]: float(p["quantity"]) for p in self._list((js or {}).get("position") if isinstance(js, dict) else None)}

    def history(self, start, end, type_=None):
        q = dict(start=start, end=end, limit=500)
        if type_:
            q["type"] = type_
        js = self.req("GET", f"/accounts/{self.account}/history", **q).get("history")
        return self._list((js or {}).get("event") if isinstance(js, dict) else None)

    # ---------------------------------------------------------------- market data
    def expirations(self, und):
        js = self.req("GET", "/markets/options/expirations", symbol=und, includeAllRoots="true").get("expirations")
        return self._list((js or {}).get("date") if isinstance(js, dict) else None)

    def chain(self, und, expiration):
        """{(type 'C'/'P', strike): dict(symbol, bid, ask)}"""
        js = self.req("GET", "/markets/options/chains", symbol=und, expiration=expiration, greeks="false").get("options")
        out = {}
        for o in self._list((js or {}).get("option") if isinstance(js, dict) else None):
            out[(o["option_type"][0].upper(), float(o["strike"]))] = dict(symbol=o["symbol"], bid=float(o.get("bid") or 0),
                                                                           ask=float(o.get("ask") or 0), root=o.get("root_symbol"))
        return out

    # ---------------------------------------------------------------- orders
    def multileg(self, und, legs, price, kind="credit", preview=False, tag=None):
        """legs: [(occ_symbol, side, qty)], side in buy_to_open/sell_to_open/buy_to_close/sell_to_close.
        price: positive number; kind credit/debit/even."""
        form = {"class": "multileg", "symbol": und, "type": kind, "duration": "day", "price": f"{price:.2f}"}
        for i, (sym, side, qty) in enumerate(legs):
            form[f"option_symbol[{i}]"] = sym; form[f"side[{i}]"] = side; form[f"quantity[{i}]"] = str(int(qty))
        if preview:
            form["preview"] = "true"
        if tag:
            form["tag"] = tag
        return self.req("POST", f"/accounts/{self.account}/orders", form=form).get("order", {})

    def order(self, oid):
        return self.req("GET", f"/accounts/{self.account}/orders/{oid}").get("order", {})

    def cancel(self, oid):
        return self.req("DELETE", f"/accounts/{self.account}/orders/{oid}").get("order", {})
