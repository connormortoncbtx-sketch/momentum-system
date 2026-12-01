"""
research/condor_calendar_skip.py -- calendar skip rules for the same-day condor (Dec 1, 2026; Connor: keep finding the
bad/skip days). Data: research_data/results/condor_skip_nn_preds.parquet (2020-26 daily condor return on risk, 2pm and
3pm, SPY and QQQ), AFTER the live range rule (take_H_0).
PRE-REGISTERED candidate skip days (written before running):
  C-a monthly options expiration Fridays (3rd Friday)     C-b quarterly "quad witching" (3rd Fri of Mar/Jun/Sep/Dec)
  C-c last trading day of the month                         C-d first trading day of the month
  C-e trading day right before or after a full market holiday   C-f Mondays   C-g Fridays
PASS for a candidate: mean return on risk on those days below the other days by t < -2 in BOTH 2020-23 and 2024-26,
pooled over 2pm/3pm SPY condors, AND skipping them raises the Sharpe in both periods. QQQ reported for context.
"""
import os
import numpy as np
import pandas as pd

RD = os.environ.get("RESEARCH_DATA", "research_data")
HOL = pd.to_datetime(["2020-01-01","2020-01-20","2020-02-17","2020-04-10","2020-05-25","2020-07-03","2020-09-07","2020-11-26",
       "2020-12-25","2021-01-01","2021-01-18","2021-02-15","2021-04-02","2021-05-31","2021-07-05","2021-09-06","2021-11-25",
       "2021-12-24","2022-01-17","2022-02-21","2022-04-15","2022-05-30","2022-06-20","2022-07-04","2022-09-05","2022-11-24",
       "2022-12-26","2023-01-02","2023-01-16","2023-02-20","2023-04-07","2023-05-29","2023-06-19","2023-07-04","2023-09-04",
       "2023-11-23","2023-12-25","2024-01-01","2024-01-15","2024-02-19","2024-03-29","2024-05-27","2024-06-19","2024-07-04",
       "2024-09-02","2024-11-28","2024-12-25","2025-01-01","2025-01-09","2025-01-20","2025-02-17","2025-04-18","2025-05-26",
       "2025-06-19","2025-07-04","2025-09-01","2025-11-27","2025-12-25","2026-01-01","2026-01-19","2026-02-16","2026-04-03",
       "2026-05-25","2026-06-19","2026-07-03","2026-09-07","2026-11-26","2026-12-25"])


def main():
    p = pd.read_parquet(f"{RD}/results/condor_skip_nn_preds.parquet")
    p["d"] = pd.to_datetime(p.d)
    und = p["und"] if "und" in p else np.where(p.is_qqq == 1, "QQQ", "SPY")
    p["und_"] = und
    p = p[p.slot.isin(["2pm_condor", "3pm_condor"]) & p.take_H_0.astype(bool)].copy()
    days = pd.DatetimeIndex(sorted(p.d.unique()))
    s = pd.Series(days, index=days)
    ym = days.to_period("M")
    third_fri = {d for d in days if d.weekday() == 4 and 15 <= d.day <= 21}
    flags = {
        "C-a monthly OPEX Friday": set(third_fri),
        "C-b quad witching": {d for d in third_fri if d.month in (3, 6, 9, 12)},
        "C-c last trading day of month": set(s.groupby(ym).max()),
        "C-d first trading day of month": set(s.groupby(ym).min()),
        "C-e day before/after a holiday": {d for d in days if any(abs((d - h).days) <= (3 if d.weekday() in (0, 4) else 1)
                                                             and abs(np.busday_count(min(d, h).date(), max(d, h).date())) <= 1
                                                             for h in HOL)},
        "C-f Mondays": {d for d in days if d.weekday() == 0},
        "C-g Fridays": {d for d in days if d.weekday() == 4},
    }
    rows = []
    for name, fl in flags.items():
        for u in ("SPY", "QQQ"):
            for per, a, z in (("2020-23", "2020-01-01", "2023-12-31"), ("2024-26", "2024-01-01", "2026-12-31")):
                x = p[(p.und_ == u) & (p.d >= a) & (p.d <= z)]
                m = x.d.isin(fl)
                on, off = x.y[m], x.y[~m]
                t = (on.mean() - off.mean()) / np.sqrt(on.var() / len(on) + off.var() / len(off)) if len(on) > 5 else np.nan
                dly = lambda q: q.groupby(x.d[q.index]).mean()
                sh = lambda r: r.mean() / r.std() * np.sqrt(252)
                base = dly(x.y); skip = dly(x.y.where(~m, 0.0))
                rows.append(dict(rule=name, und=u, period=per, n_on=int(m.sum()), mean_on=on.mean() * 100,
                                 mean_off=off.mean() * 100, t=t, full_loss_on=(on <= -0.9).mean() * 100,
                                 full_loss_off=(off <= -0.9).mean() * 100, sharpe_base=sh(base), sharpe_skip=sh(skip)))
    R = pd.DataFrame(rows)
    R.to_csv(f"{RD}/results/condor_calendar_skip.csv", index=False)
    pd.set_option("display.width", 220)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
