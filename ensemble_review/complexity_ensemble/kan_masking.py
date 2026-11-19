"""Calendar-only target observation selection, shared by fitting and preflight."""
from __future__ import annotations


def monthly_week_dates(available_dates):
    """Keep the earliest nonempty calendar week of each year/month.

    Weeks are days 1–7, 8–14, 15–21, 22–28 and 29–month end.
    A partially observed week keeps only its available days; it is never
    supplemented from another week. Entirely missing months stay missing.
    """
    months = {}
    for day in available_dates:
        weeks = months.setdefault((day.year, day.month), {})
        weeks.setdefault((day.day - 1) // 7, set()).add(day)
    return {day for weeks in months.values() for day in weeks[min(weeks)]}
