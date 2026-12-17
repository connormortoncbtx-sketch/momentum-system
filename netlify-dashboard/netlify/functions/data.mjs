// Momentum Alpha private dashboard -- data endpoint (Netlify function, runs server-side).
//
// Security: the Alpaca keys live only in Netlify env vars and never reach the browser. Every request must carry
// `Authorization: Bearer <DASH_PASSWORD>`; wrong passwords wait 2 s and get 401. Only GET calls are made to Alpaca --
// this function cannot place or cancel orders. Nothing is cached or logged.
//
// Env vars (Netlify -> Site configuration -> Environment variables):
//   ALPACA_LIVE_KEY, ALPACA_LIVE_SECRET   live account keys (same as the GitHub secrets)
//   DASH_PASSWORD                          a long passphrase only Connor knows
//   GH_REPO                                optional, default connormortoncbtx-sketch/momentum-system (public ratios)
//   DASH_LEDGER                            optional, the condor ledger to show (default data/live_condor_ledger.jsonl;
//                                          a friend's site: data/live_condor_ledger_friend<N>.jsonl)
//   DASH_TITLE                             optional page title (default "Momentum Alpha")
import { timingSafeEqual, createHash } from "node:crypto";

const API = "https://api.alpaca.markets";
const DATA = "https://data.alpaca.markets";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const sha = (s) => createHash("sha256").update(String(s)).digest();

export function authorized(header, password) {
  if (!password || !header || !header.startsWith("Bearer ")) return false;
  return timingSafeEqual(sha(header.slice(7)), sha(password));
}

function etDate(tsSec) {   // YYYY-MM-DD in New York for a unix timestamp
  return new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York" }).format(new Date(tsSec * 1000));
}
function etTime(tsSec) {
  return new Intl.DateTimeFormat("en-GB", { timeZone: "America/New_York", hour: "2-digit", minute: "2-digit" }).format(new Date(tsSec * 1000));
}
function minusDay(d) {
  const x = new Date(d + "T12:00:00Z"); x.setUTCDate(x.getUTCDate() - 1);
  return x.toISOString().slice(0, 10);
}

// Daily history: Alpaca stamps each close at 00:00 ET of the NEXT calendar day -> relabel to the previous day.
export function dailySeries(h) {
  const out = [];
  (h.timestamp || []).forEach((t, i) => {
    const e = h.equity?.[i];
    if (e == null || e === 0) return;
    const hhmm = etTime(t);
    const d = hhmm === "00:00" ? minusDay(etDate(t)) : etDate(t);
    out.push({ d, equity: +e });
  });
  const m = new Map(); out.forEach((p) => m.set(p.d, p));       // de-dupe, keep last
  return [...m.values()].sort((a, b) => (a.d < b.d ? -1 : 1));
}

// Time-weighted (deposit-adjusted) index: r_t = (E_t - E_{t-1} - flows_t) / E_{t-1}
export function depositAdjusted(series, flows) {
  let idx = 1; const out = [];
  series.forEach((p, i) => {
    if (i === 0) { out.push({ ...p, idx: 1, r: 0, flow: 0 }); return; }
    const prev = series[i - 1];
    const f = Object.entries(flows).filter(([d]) => d > prev.d && d <= p.d).reduce((s, [, v]) => s + v, 0);
    const r = prev.equity > 0 ? (p.equity - prev.equity - f) / prev.equity : 0;
    idx *= 1 + r;
    out.push({ ...p, idx, r, flow: f });
  });
  return out;
}

// ---- win odds (Dec 16): settlement ~ Normal(XSP now, remaining move implied by the ATM straddle)
function ncdf(x) {                       // standard normal CDF (Abramowitz-Stegun 7.1.26)
  const t = 1 / (1 + 0.3275911 * Math.abs(x) / Math.SQRT2), y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
    - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x / 2);
  return x >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}
const npdf = (x) => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI);
export function sdFromStraddle(x, K, strad) {   // solve E|S-K| = strad for S ~ N(x, sd)
  if (!(strad > Math.abs(x - K) + 1e-4)) return 0.01;
  const f = (sd) => { const d = (x - K) / sd; return sd * (2 * npdf(d) + d * (2 * ncdf(d) - 1)); };
  let lo = 1e-3, hi = 50;
  for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (f(m) < strad) lo = m; else hi = m; }
  return (lo + hi) / 2;
}
export function odds(x, sd, grid, pl) {
  const cdf = (v) => ncdf((v - x) / Math.max(sd, 1e-3)); const best = Math.max(...pl), worst = Math.min(...pl);
  let win = 0, full = 0, loss = 0;
  for (let i = 1; i < grid.length; i++) {
    const w = cdf(grid[i]) - cdf(grid[i - 1]), p = pl[i];
    if (p > 0) win += w; if (p >= best - 1) full += w; if (p <= worst + 1) loss += w;
  }
  const lo = cdf(grid[0]), hi = 1 - cdf(grid[grid.length - 1]);
  if (pl[0] > 0) win += lo; if (pl[pl.length - 1] > 0) win += hi;
  if (pl[0] <= worst + 1) loss += lo; if (pl[pl.length - 1] <= worst + 1) loss += hi;
  return { win: Math.min(win, 1), full: Math.min(full, 1), loss: Math.min(loss, 1) };
}
const FEE_PER_LEG = 2.21 / 4;
const minsToClose = (d) => {               // minutes until 16:00 ET for a Date
  const p = new Intl.DateTimeFormat("en-GB", { timeZone: "America/New_York", hour: "2-digit", minute: "2-digit" }).format(d).split(":");
  return Math.max(0.5, 16 * 60 - (+p[0] * 60 + +p[1]));
};

export function condorPnlAt(S, legs, credit) {
  return credit + legs.reduce((s, l) => s + l.q * 100 * (l.t === "C" ? Math.max(0, S - l.k) : Math.max(0, l.k - S)), 0);
}

async function main(env, fetchFn = fetch) {
  const H = { "APCA-API-KEY-ID": env.ALPACA_LIVE_KEY, "APCA-API-SECRET-KEY": env.ALPACA_LIVE_SECRET };
  const get = async (base, path, q = {}) => {
    const u = new URL(base + path); Object.entries(q).forEach(([k, v]) => u.searchParams.set(k, v));
    const r = await fetchFn(u, { headers: H });
    if (!r.ok) throw new Error(`${path} ${r.status}`);
    return r.json();
  };
  const acts = async (type, q = {}) => {           // paginate account activities (newest first)
    let out = [], token = null;
    for (let i = 0; i < 30; i++) {
      const page = await get(API, `/v2/account/activities/${type}`, { page_size: 100, ...q, ...(token ? { page_token: token } : {}) });
      out = out.concat(page);
      if (page.length < 100) break;
      token = page[page.length - 1].id;
    }
    return out;
  };
  const today = new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York" }).format(new Date());
  const fetched_at = new Date().toISOString();
  const [acct, positions, daily, intraday, flowsRaw, fees, clock] = await Promise.all([
    get(API, "/v2/account"),
    get(API, "/v2/positions"),
    get(API, "/v2/account/portfolio/history", { period: "all", timeframe: "1D" }),
    get(API, "/v2/account/portfolio/history", { period: "1W", timeframe: "5Min", intraday_reporting: "market_hours" }).catch(() => ({})),
    Promise.all(["CSD", "CSW", "JNLC"].map((t) => acts(t).catch(() => []))).then((x) => x.flat()),
    acts("FEE").catch(() => []),
    get(API, "/v2/clock").catch(() => ({})),
  ]);
  const flows = {};
  for (const a of flowsRaw) {
    const d = String(a.date || a.transaction_time || "").slice(0, 10);
    if (d) flows[d] = (flows[d] || 0) + +(a.net_amount || 0);
  }
  let series = dailySeries(daily);
  const eqNow = +acct.equity;
  series = series.filter((p) => p.d < today);
  series.push({ d: today, equity: eqNow, live: true });
  const tw = depositAdjusted(series, flows);

  // SPY benchmark over the same days (daily closes)
  let spy = {};
  try {
    const bars = await get(DATA, "/v2/stocks/SPY/bars", { timeframe: "1Day", start: series[0].d, limit: 10000, adjustment: "all", feed: "iex" });
    (bars.bars || []).forEach((b) => (spy[b.t.slice(0, 10)] = b.c));
    const snap = await get(DATA, "/v2/stocks/SPY/snapshot", { feed: "iex" }).catch(() => null);
    if (snap?.latestTrade?.p) spy[today] = snap.latestTrade.p;
  } catch { spy = {}; }

  // intraday (trading hours only), last 5 sessions
  const intra = [];
  (intraday.timestamp || []).forEach((t, i) => {
    const e = intraday.equity?.[i];
    if (e) intra.push({ d: etDate(t), t: etTime(t), equity: +e });
  });
  // Dec 16: Alpaca's intraday history can sit a constant amount off the live account value (a condor's cash
  // settlement booked the next business day isn't folded into history yet) -> shift TODAY's points by the gap between
  // the live value and the last history point. Dec 17 (Connor): (1) with a condor open that gap also moves with the
  // position's mark and the history's few-minute lag, so the whole day wobbled (991 -> 993): with an option position
  // open, only a gap above 3% counts (pending-settlement size; mark noise is ~1%). (2) A same-day attempt that compared
  // yesterday's history with last_equity double-counted a settlement already in today's history ($692 vs ~$634) --
  // removed. The live value is the final point either way, so the line always ends at the real number.
  let intra_adjust = 0;
  const todays = intra.filter((p) => p.d === today);
  const optOpen = positions.some((p) => String(p.asset_class || "").includes("option"));
  if (todays.length && eqNow > 0) {
    const gap = eqNow - todays[todays.length - 1].equity;
    if (Math.abs(gap) / eqNow > (optOpen ? 0.03 : 0.005)) { intra_adjust = gap; todays.forEach((p) => (p.equity += gap)); }
  }
  if (todays.length && eqNow > 0 && clock?.is_open) {
    const tNow = etTime(Date.now() / 1000);
    if (tNow > todays[todays.length - 1].t) intra.push({ d: today, t: tNow, equity: eqNow, live: true });
  }

  // condor record from the public ledger (ratios only)
  const repo = env.GH_REPO || "connormortoncbtx-sketch/momentum-system";
  let ledger = [], kelly = null;
  try {
    const ledgerPath = env.DASH_LEDGER || "data/live_condor_ledger.jsonl";
    const txt = await (await fetchFn(`https://raw.githubusercontent.com/${repo}/main/${ledgerPath}`)).text();
    ledger = txt.split("\n").filter(Boolean).map((l) => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean);
    if (!env.DASH_LEDGER) kelly = await (await fetchFn(`https://raw.githubusercontent.com/${repo}/main/data/condor_kelly.json`)).json().catch(() => null);
  } catch { /* optional */ }
  const rors = ledger.filter((r) => r.ror != null).map((r) => ({ d: r.date, ror: r.ror }));

  // today's XSP position: live value via put-call parity on the 0DTE chain
  const tag = "XSP" + today.slice(2).replaceAll("-", "");
  const legs = positions.filter((p) => p.symbol.startsWith(tag)).map((p) => ({
    t: p.symbol[tag.length], k: +p.symbol.slice(-8) / 1000, q: +p.qty, mv: +p.market_value }));
  let condor = null;
  if (legs.length) {
    const fills = await get(API, "/v2/account/activities/FILL", { date: today }).catch(() => []);
    const xf = fills.filter((f) => String(f.symbol).startsWith(tag));
    const credit = xf.reduce((s, f) => s + (String(f.side).startsWith("sell") ? 1 : -1) * +f.price * +f.qty * 100, 0)
      - FEE_PER_LEG * xf.reduce((s, f) => s + +f.qty, 0);                       // fees, so P&L matches the account
    const entry = xf.map((f) => f.transaction_time).filter(Boolean).sort()[0];
    let xsp = null, strad = null, atmK = null, quote_asof = null;
    try {
      const js = await get(DATA, "/v1beta1/options/snapshots/XSP", { feed: "indicative", expiration_date: today, limit: 1000 });
      const q = {}, qt = {};
      Object.entries(js.snapshots || {}).forEach(([s, v]) => {
        const lq = v.latestQuote || {}; const tl = s.slice(-15);
        q[tl[6] + (+tl.slice(7) / 1000)] = ((+lq.bp || 0) + (+lq.ap || 0)) / 2;
        if (lq.t) qt[tl[6] + (+tl.slice(7) / 1000)] = lq.t;
      });
      const ks = [...new Set(Object.keys(q).map((k) => +k.slice(1)))].filter((k) => q["C" + k] && q["P" + k]);
      const guess = legs.reduce((s, l) => s + l.k, 0) / legs.length;
      const est = ks.sort((a, b) => Math.abs(a - guess) - Math.abs(b - guess)).slice(0, 4).map((k) => k + q["C" + k] - q["P" + k]).sort((a, b) => a - b);
      if (est.length) xsp = est[Math.floor(est.length / 2)];
      // as-of: the OLDEST quote among the strikes used for XSP (the conservative timestamp)
      const used = ks.slice(0, 4).flatMap((k) => [qt["C" + k], qt["P" + k]]).filter(Boolean).sort();
      if (used.length) quote_asof = used[0];
      if (xsp != null) { atmK = ks.slice().sort((a, b) => Math.abs(a - xsp) - Math.abs(b - xsp))[0]; strad = q["C" + atmK] + q["P" + atmK]; }
    } catch { /* quotes unavailable */ }
    const grid = []; const lo = Math.min(...legs.map((l) => l.k)) - 3, hi = Math.max(...legs.map((l) => l.k)) + 3;
    for (let s = lo; s <= hi + 1e-9; s += 0.01) grid.push(+s.toFixed(2));
    const pl = grid.map((s) => condorPnlAt(s, legs, credit));
    const best = Math.max(...pl), worst = Math.min(...pl);
    const top = grid.filter((s, i) => pl[i] >= best - 0.01);
    const be = grid.filter((s, i) => i > 0 && (pl[i - 1] < 0) !== (pl[i] < 0));
    // Win odds now + history since the first entry. History (Dec 16 fix): the position is rebuilt minute by minute from
    // the actual fills (legs + credit held AT that time), and the expected move is anchored to the real ATM straddle
    // (1-minute option bars) at each entry, decaying with sqrt(time left). The latest point uses live quotes.
    let odds_now = null, odds_hist = [], spy_bar_asof = null, lastAnchor = null;
    const best_ = Math.max(...pl), worst_ = Math.min(...pl);
    const legsAt = (iso) => {                      // position and credit (net of fees) held at time iso
      const m = new Map(); let cr = 0;
      for (const f of xf) {
        if (f.transaction_time > iso) continue;
        const sym = String(f.symbol), t = sym[tag.length], k = +sym.slice(-8) / 1000, sg = String(f.side).startsWith("sell") ? -1 : 1;
        m.set(t + k, { t, k, q: (m.get(t + k)?.q || 0) + sg * +f.qty });
        cr += -sg * +f.price * +f.qty * 100 - FEE_PER_LEG * +f.qty;
      }
      return { legs: [...m.values()].filter((l) => Math.abs(l.q) > 1e-9), credit: cr };
    };
    const gridFor = (L) => { const g = []; const lo = Math.min(...L.map((l) => l.k)) - 3, hi = Math.max(...L.map((l) => l.k)) + 3;
      for (let x = lo; x <= hi + 1e-9; x += 0.01) g.push(+x.toFixed(2)); return g; };
    if (xsp != null && strad) {
      const qTime = quote_asof ? new Date(quote_asof) : new Date();
      const sdNow = sdFromStraddle(xsp, atmK, strad);
      odds_now = odds(xsp, sdNow, grid, pl);
      try {
        if (entry) {
          const sb = await get(DATA, "/v2/stocks/SPY/bars", { timeframe: "1Min", start: entry, limit: 1000, feed: "iex", adjustment: "raw" });
          const bars = (sb.bars || []).filter((b) => minsToClose(new Date(b.t)) >= 1);   // trading minutes only (bar starts <= 15:59 ET)
          if (bars.length) {
            spy_bar_asof = bars[bars.length - 1].t;
            const ratio = xsp / bars[bars.length - 1].c;
            // anchors: the ATM straddle at each entry (distinct fill minutes), from 1-minute option bars
            const entries = [...new Set(xf.map((f) => String(f.transaction_time).slice(0, 16)))].sort();
            const anchors = [];
            for (const em of entries) {
              const b0 = bars.find((b) => b.t.slice(0, 16) >= em) || bars[0];
              const x0 = b0.c * ratio, K0 = Math.round(x0);
              const ymd = today.slice(2).replaceAll("-", ""), ks = String(Math.round(K0 * 1000)).padStart(8, "0");
              const cs = `XSP${ymd}C${ks}`, ps = `XSP${ymd}P${ks}`;
              try {
                // NB: Alpaca's `limit` counts bars across ALL symbols (sorted by symbol), so bound by time, not count
                const endIso = new Date(new Date(em + ":00Z").getTime() + 5 * 60000).toISOString();
                const ob = await get(DATA, "/v1beta1/options/bars", { symbols: `${cs},${ps}`, timeframe: "1Min", start: em + ":00Z", end: endIso, limit: 1000 });
                const c0 = ob.bars?.[cs]?.[0]?.c, p0 = ob.bars?.[ps]?.[0]?.c;
                if (c0 && p0) anchors.push({ t: em, sd: sdFromStraddle(x0, K0, c0 + p0), ml: minsToClose(new Date(em + ":00Z")) });
              } catch { /* no bars */ }
            }
            lastAnchor = anchors[anchors.length - 1] || null;
            // no real anchor -> no history (better a single live point than a misleading line)
            odds_hist = !anchors.length ? [] : bars.map((b) => {
              const t = new Date(b.t), A = anchors.filter((a) => a.t <= b.t.slice(0, 16)).pop() || anchors[0];
              const sd = A.sd * Math.sqrt(minsToClose(t) / A.ml);
              const P = legsAt(new Date(t.getTime() + 60000).toISOString());
              if (!P.legs.length) return null;
              const g = gridFor(P.legs), pp = g.map((x) => condorPnlAt(x, P.legs, P.credit));
              return { t: etTime(t.getTime() / 1000), p: odds(b.c * ratio, sd, g, pp).win };
            }).filter(Boolean);
          }
        }
      } catch { /* history optional */ }
      const mlQ = minsToClose(qTime), closed = !clock.is_open && etTime(Date.now() / 1000) >= "16:00";
      if (closed) {
        // after the bell: final quotes are noise; report the outcome at the last price, and end the line at 15:59
        const pn = condorPnlAt(xsp, legs, credit);
        odds_now = { win: pn > 0 ? 1 : 0, full: pn >= best_ - 1 ? 1 : 0, loss: pn <= worst_ + 1 ? 1 : 0, final: true };
      } else {
        if (mlQ < 5 && odds_hist.length && lastAnchor) {      // last minutes: straddle quotes are mostly spread noise
          odds_now = odds(xsp, lastAnchor.sd * Math.sqrt(Math.max(mlQ, 0.25) / lastAnchor.ml), grid, pl);
        }
        const lab = etTime(qTime.getTime() / 1000);
        odds_hist = odds_hist.filter((h) => h.t < lab);
        odds_hist.push({ t: lab, p: odds_now.win, now: true });
      }
    }
    condor = { quote_asof, spy_bar_asof, odds_now, odds_hist, legs, credit, xsp, pnl_now: xsp != null ? condorPnlAt(xsp, legs, credit) : null, mark: legs.reduce((s, l) => s + l.mv, 0) + credit,
               best, worst, best_lo: top[0], best_hi: top[top.length - 1], breakevens: be };
  }

  return {
    as_of: new Date().toISOString(), fetched_at, title: env.DASH_TITLE || "Momentum Alpha", market_open: !!clock.is_open, next_open: clock.next_open, next_close: clock.next_close,
    account: { equity: eqNow, last_equity: +acct.last_equity, cash: +acct.cash, options_bp: +acct.options_buying_power,
               long_mv: +acct.long_market_value },
    positions: positions.map((p) => ({ symbol: p.symbol, cls: p.asset_class, qty: +p.qty, mv: +p.market_value,
                                       upl: +p.unrealized_pl, uplpc: +p.unrealized_plpc })),
    daily: tw, spy, intraday: intra, intra_adjust, flows,
    fees_total: fees.reduce((s, f) => s + +(f.net_amount || 0), 0),
    fees_by_day: fees.reduce((m, f) => ((m[String(f.date).slice(0, 10)] = (m[String(f.date).slice(0, 10)] || 0) + +(f.net_amount || 0)), m), {}),
    condor_record: rors, kelly, condor_today: condor,
  };
}

export default async (req) => {
  const env = process.env;
  if (!authorized(req.headers.get("authorization"), env.DASH_PASSWORD)) {
    await sleep(2000);
    return new Response("unauthorized", { status: 401, headers: { "Cache-Control": "no-store" } });
  }
  try {
    const body = await main(env);
    return new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json", "Cache-Control": "no-store" } });
  } catch (e) {
    return new Response(JSON.stringify({ error: String(e.message || e) }), { status: 502, headers: { "Cache-Control": "no-store" } });
  }
};

export const config = { path: "/api/data" };
export { main };
