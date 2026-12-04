"""
automation/xsp_watch.py -- real-time XSP to the phone during the last hour (Dec 4, Connor: phone apps show XSP 15 minutes
late; he doesn't want to open Fidelity).

XSP itself isn't served by Alpaca, but 0DTE XSP options are European and settle on XSP, so put-call parity gives it:
  XSP ~= K + call_mid(K) - put_mid(K)  (rates are negligible over an hour), median over the strikes nearest the price.
Pushes (low priority, to the phone only -- dollars never go to the public log): XSP now, and what today's position would
pay if it settled there. Runs only on days with an open XSP position expiring today. Every 3 minutes until 15:45 ET,
then every minute to the close.
"""
import datetime as dt, os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from automation.live_condor import ET, UND, api, contracts_today, option_quotes, open_option_positions
from automation.notifier import notify, NotifyPriority

END = dt.time(16, 0, 30)


def legs_today(today):
    tag = UND + today.strftime("%y%m%d")
    pos = {s: q for s, q in open_option_positions().items() if s.startswith(tag)}
    fills = [a for a in api("GET", "/v2/account/activities/FILL", date=today.isoformat()) if str(a.get("symbol", "")).startswith(tag)]
    credit = sum((1 if str(a.get("side", "")).startswith("sell") else -1) * float(a["price"]) * float(a["qty"]) * 100 for a in fills)
    legs = [(s[len(tag)], float(s[-8:]) / 1000, q) for s, q in pos.items()]      # (C/P, strike, signed qty)
    return legs, credit


def pnl_at(S, legs, credit):
    return credit + sum(q * 100 * (max(0.0, S - k) if t == "C" else max(0.0, k - S)) for t, k, q in legs)


def xsp_now(chain, guess):
    ks = sorted({k for (t, k) in chain if ("C", k) in chain and ("P", k) in chain}, key=lambda k: abs(k - guess))[:4]
    syms = [chain[("C", k)] for k in ks] + [chain[("P", k)] for k in ks]
    q, feed = option_quotes(syms)
    est = []
    for k in ks:
        (cb, ca), (pb, pa) = q[chain[("C", k)]], q[chain[("P", k)]]
        if ca > 0 and pa > 0:
            est.append(k + (cb + ca) / 2 - (pb + pa) / 2)
    return statistics.median(est) if est else None


def main():
    now = dt.datetime.now(ET); today = now.date()
    if now.time() < dt.time(14, 30):     # the 3pm workflow's early backup cron -- the 15:00 entry run starts the watch
        print("::notice::xsp watch: before 14:30 ET -- leaving it to the 3pm run"); return
    legs, credit = legs_today(today)
    if not legs:
        print("::notice::xsp watch: no XSP position expiring today -- nothing to watch"); return
    chain = contracts_today(today)
    grid = [x / 100 for x in range(int(min(k for _, k, _ in legs) * 100) - 300, int(max(k for _, k, _ in legs) * 100) + 301)]
    pl = [pnl_at(S, legs, credit) for S in grid]
    best = max(pl)
    top = [S for S, p in zip(grid, pl) if p >= best - 0.01]
    be = [grid[i] for i in range(1, len(grid)) if (pl[i - 1] < 0) != (pl[i] < 0)]
    summary = (f"best +${best:.0f} at {top[0]:.2f}-{top[-1]:.2f}; breakeven " + " / ".join(f"{b:.2f}" for b in be)
               + f"; worst ${min(pl):.0f}")
    guess = statistics.mean(k for _, k, _ in legs)
    n = 0
    while dt.datetime.now(ET).time() < END:
        t = dt.datetime.now(ET)
        try:
            x = xsp_now(chain, guess)
            if x:
                guess = x; p = pnl_at(x, legs, credit)
                notify(f"XSP {x:.2f} ({t:%H:%M} ET)", f"if it settled here: {'+' if p >= 0 else '-'}${abs(p):.0f}\n{summary}",
                       priority=NotifyPriority.LOW, tags=["chart_with_upwards_trend"])
                n += 1
        except Exception as e:
            print(f"tick {t:%H:%M:%S}: {str(e)[:120]}")
        step = 60 if t.time() >= dt.time(15, 45) else 180
        time.sleep(max(5, step - (dt.datetime.now(ET) - t).total_seconds()))
    print(f"::notice::xsp watch: {n} updates sent")


if __name__ == "__main__":
    main()
