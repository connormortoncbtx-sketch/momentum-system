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

  // condor record from the public ledger (ratios only)
  const repo = env.GH_REPO || "connormortoncbtx-sketch/momentum-system";
  let ledger = [], kelly = null;
  try {
    const txt = await (await fetchFn(`https://raw.githubusercontent.com/${repo}/main/data/live_condor_ledger.jsonl`)).text();
    ledger = txt.split("\n").filter(Boolean).map((l) => JSON.parse(l));
    kelly = await (await fetchFn(`https://raw.githubusercontent.com/${repo}/main/data/condor_kelly.json`)).json().catch(() => null);
  } catch { /* optional */ }
  const rors = ledger.filter((r) => r.ror != null).map((r) => ({ d: r.date, ror: r.ror }));

  // today's XSP position: live value via put-call parity on the 0DTE chain
  const tag = "XSP" + today.slice(2).replaceAll("-", "");
  const legs = positions.filter((p) => p.symbol.startsWith(tag)).map((p) => ({
    t: p.symbol[tag.length], k: +p.symbol.slice(-8) / 1000, q: +p.qty, mv: +p.market_value }));
  let condor = null;
  if (legs.length) {
    const fills = await get(API, "/v2/account/activities/FILL", { date: today }).catch(() => []);
    const credit = fills.filter((f) => String(f.symbol).startsWith(tag))
      .reduce((s, f) => s + (String(f.side).startsWith("sell") ? 1 : -1) * +f.price * +f.qty * 100, 0);
    let xsp = null;
    try {
      const js = await get(DATA, "/v1beta1/options/snapshots/XSP", { feed: "indicative", expiration_date: today, limit: 1000 });
      const q = {};
      Object.entries(js.snapshots || {}).forEach(([s, v]) => {
        const lq = v.latestQuote || {}; const tl = s.slice(-15);
        q[tl[6] + (+tl.slice(7) / 1000)] = ((+lq.bp || 0) + (+lq.ap || 0)) / 2;
      });
      const ks = [...new Set(Object.keys(q).map((k) => +k.slice(1)))].filter((k) => q["C" + k] && q["P" + k]);
      const guess = legs.reduce((s, l) => s + l.k, 0) / legs.length;
      const est = ks.sort((a, b) => Math.abs(a - guess) - Math.abs(b - guess)).slice(0, 4).map((k) => k + q["C" + k] - q["P" + k]).sort((a, b) => a - b);
      if (est.length) xsp = est[Math.floor(est.length / 2)];
    } catch { /* quotes unavailable */ }
    const grid = []; const lo = Math.min(...legs.map((l) => l.k)) - 3, hi = Math.max(...legs.map((l) => l.k)) + 3;
    for (let s = lo; s <= hi + 1e-9; s += 0.01) grid.push(+s.toFixed(2));
    const pl = grid.map((s) => condorPnlAt(s, legs, credit));
    const best = Math.max(...pl), worst = Math.min(...pl);
    const top = grid.filter((s, i) => pl[i] >= best - 0.01);
    const be = grid.filter((s, i) => i > 0 && (pl[i - 1] < 0) !== (pl[i] < 0));
    condor = { legs, credit, xsp, pnl_now: xsp != null ? condorPnlAt(xsp, legs, credit) : null, mark: legs.reduce((s, l) => s + l.mv, 0) + credit,
               best, worst, best_lo: top[0], best_hi: top[top.length - 1], breakevens: be };
  }

  return {
    as_of: new Date().toISOString(), market_open: !!clock.is_open, next_open: clock.next_open, next_close: clock.next_close,
    account: { equity: eqNow, last_equity: +acct.last_equity, cash: +acct.cash, options_bp: +acct.options_buying_power,
               long_mv: +acct.long_market_value },
    positions: positions.map((p) => ({ symbol: p.symbol, cls: p.asset_class, qty: +p.qty, mv: +p.market_value,
                                       upl: +p.unrealized_pl, uplpc: +p.unrealized_plpc })),
    daily: tw, spy, intraday: intra, flows,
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
