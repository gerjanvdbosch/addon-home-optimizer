from datetime import UTC, datetime, time, timedelta

import numpy as np
import pandas as pd
from dateutil.tz import tzlocal

# The system's own zone, with its DST rules: what to_local_time() applies to a
# single instant, for a whole index at once. datetime.now().astimezone().tzinfo
# is not it - that is today's fixed offset, an hour off past a DST change.
LOCAL_TIMEZONE = tzlocal()

QUARTERS_PER_HOUR = 4
QUARTERS_PER_DAY = 24 * QUARTERS_PER_HOUR


def parse_datetime(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)

    return dt.astimezone(UTC)


def to_local_time(dt: datetime) -> datetime:
    # astimezone() without an argument applies the system's local rules to this
    # instant, so each timestamp gets the UTC offset valid at that moment - a
    # fixed "current" offset would shift everything past a DST change by an hour.
    # Via to_pydatetime(): pandas Timestamps (also passed in here) do not accept
    # astimezone() without a target zone.
    return pd.Timestamp(dt).to_pydatetime().astimezone()


def local_day_start(dt: datetime, days: int = 0) -> datetime:
    """Local midnight of the day `days` after dt's local date, carrying the UTC
    offset valid at that midnight itself (so a day containing a DST change is
    23 or 25 hours long, as it really is)."""

    local_date = to_local_time(dt).date() + timedelta(days=days)

    return datetime.combine(local_date, time.min).astimezone()


def quarter_of_day(index: pd.DatetimeIndex) -> np.ndarray:
    """The quarter hour of the day on the index's own clock, 00:00 = 0."""

    return np.asarray(index.hour * QUARTERS_PER_HOUR + index.minute // 15)


def on_steps(series: pd.Series, step: timedelta) -> pd.Series:
    """A forecast of means, by the start of the period each holds over, on
    shorter steps: straight between them, never below zero, and the last one held
    over the rest of its period - otherwise 30-minute data ending at 23:30 would
    leave the day's final 23:45 step without a value."""

    grid = series.clip(lower=0.0).resample(step).interpolate(method="time")

    if len(series) > 1:
        period = series.index.to_series().diff().median()
        tail = pd.date_range(
            grid.index[-1] + step, series.index[-1] + period - step, freq=step
        )
        if len(tail):
            grid = pd.concat([grid, pd.Series(grid.iloc[-1], index=tail)])

    return grid.clip(lower=0.0)
