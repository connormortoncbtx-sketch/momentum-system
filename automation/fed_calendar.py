"""
automation/fed_calendar.py -- scheduled 2pm-ET Fed releases (the live condor's entry time).
Source: federalreserve.gov FOMC calendar, revised Nov 12, 2026 (Oct 26-27, 2027 is a strategy meeting with NO policy
decision; the December 2027 meeting moved to Nov 16-17). Decisions are announced at 2:00 pm ET on the meeting's second
day. Minutes are released at 2:00 pm ET three weeks after each decision (computed from that rule; the Fed occasionally
shifts a release around holidays -- check the calendar page when extending). EXTEND BEFORE NOV 2027.
"""
import datetime as dt

DECISION_DAYS = {"2026-12-09", "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15",
                 "2027-11-17"}
MINUTES_DAYS = {(dt.date.fromisoformat(d) + dt.timedelta(days=21)).isoformat() for d in DECISION_DAYS}
LAST_KNOWN = max(DECISION_DAYS | MINUTES_DAYS)


# Full-day NYSE closures (same list as live_stack.NYSE_HOLIDAYS); extend before 2028.
NYSE_HOLIDAYS = {dt.date.fromisoformat(d) for d in (
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
    "2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
    "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24")}


def is_month_end(day):
    """True on the last NYSE trading day of the month (condor skip, research/condor_calendar_skip.py, Dec 1, 2026)."""
    d = day if isinstance(day, dt.date) else dt.date.fromisoformat(day)
    n = d + dt.timedelta(days=1)
    while n.weekday() >= 5 or n in NYSE_HOLIDAYS:
        n += dt.timedelta(days=1)
    return n.month != d.month


def fed_event(day):
    """'Fed decision' / 'Fed minutes' / None for a date or ISO string."""
    d = day if isinstance(day, str) else day.isoformat()
    if d in DECISION_DAYS:
        return "Fed decision"
    if d in MINUTES_DAYS:
        return "Fed minutes"
    return "month-end" if is_month_end(d) else None
