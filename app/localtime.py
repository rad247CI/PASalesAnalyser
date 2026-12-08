"""Call times are stored in UTC (as in the source file). People think in Australian local time,
so dates are shown, filtered and grouped in CALL_TIMEZONE (default Australia/Sydney)."""
import os
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo


def local_zone():
    return ZoneInfo(os.environ.get("CALL_TIMEZONE", "Australia/Sydney"))


def to_local(utc_naive):
    """Stored UTC time (naive) -> local time (aware)."""
    if utc_naive is None:
        return None
    return utc_naive.replace(tzinfo=timezone.utc).astimezone(local_zone())


def local_date(utc_naive):
    return to_local(utc_naive).date() if utc_naive else None


def local_midnight_utc(day):
    """Start of a local calendar day, as a naive UTC time for comparing with stored times."""
    local = datetime.combine(day, time.min, tzinfo=local_zone())
    return local.astimezone(timezone.utc).replace(tzinfo=None)


def local_day_range_utc(start_day=None, end_day=None):
    """Naive UTC bounds [start, end) covering local days start_day..end_day inclusive."""
    start = local_midnight_utc(start_day) if start_day else None
    end = local_midnight_utc(end_day + timedelta(days=1)) if end_day else None
    return start, end
