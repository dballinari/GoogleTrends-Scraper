"""Stitching and rescaling of partial Google Trends downloads.

Google Trends normalises every query so that its maximum is 100, and only
returns daily data for short time ranges. To build a long daily series we

1. download the whole range once, at a lower (weekly or monthly) frequency,
2. download the range in shorter sub-periods at daily frequency, and
3. rescale each sub-period so that its weekly/monthly totals match the
   low-frequency series (the scaling factor is the median of the ratios, which
   is robust to Google's sampling noise).

Keywords are limited to five per query, so longer keyword lists are split into
groups that all contain the first keyword. That shared "anchor" keyword is used
to put the groups on the same scale.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, timedelta
from typing import TypeVar

import numpy as np
import pandas as pd

from .exceptions import RescalingError
from .parsing import HOURLY, MONTHLY, WEEKLY

T = TypeVar("T")
D = TypeVar("D", bound=date)


def _median_ratio(numerator: pd.DataFrame | pd.Series, denominator: pd.DataFrame | pd.Series) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.asarray(numerator, dtype=float) / np.asarray(denominator, dtype=float)
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    if ratios.size == 0:
        return math.nan
    return float(np.median(ratios))


def normalize(data: pd.DataFrame) -> pd.DataFrame:
    """Scale ``data`` so that its maximum over all columns and dates is 100."""
    max_value = data.max().max()
    if not np.isfinite(max_value) or max_value <= 0:
        return data
    return 100 * data / float(max_value)


def to_daily(data: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sub-daily (hourly) data to daily totals."""
    return data.resample("D").sum(min_count=1)


def _period_end(start: pd.Timestamp, frequency: str) -> pd.Timestamp:
    if frequency == WEEKLY:
        return start + pd.Timedelta(days=7)
    if frequency == MONTHLY:
        return start + pd.DateOffset(months=1)
    raise ValueError(f"Unsupported reference frequency: {frequency!r}")


def scale_to_reference(daily: pd.DataFrame, reference: pd.DataFrame, frequency: str) -> pd.DataFrame:
    """Rescale a daily series so that its totals match a lower-frequency series.

    Each row of ``reference`` covers the period from its date up to (excluding)
    the next row's date, which is how Google labels weekly and monthly data.
    Only periods fully covered by ``daily`` are used to compute the factor. If
    there are none (e.g. a daily chunk shorter than a week), the partially
    covered periods are used, extrapolating the daily total to the full period.

    Args:
        daily: Daily trend data, indexed by date.
        reference: Weekly or monthly trend data for the same keywords.
        frequency: ``"weekly"`` or ``"monthly"`` (the frequency of ``reference``).

    Returns:
        ``daily`` multiplied by the median ratio of the period totals.
    """
    if daily.empty:
        return daily
    starts = reference.index
    first_day, last_day = daily.index.min(), daily.index.max()
    full_ref, full_daily, part_ref, part_daily = [], [], [], []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else _period_end(start, frequency)
        if end <= first_day or start > last_day:
            continue
        window = daily.loc[(daily.index >= start) & (daily.index < end)]
        if window.empty:
            continue
        n_days = (end - start).days
        total = window.sum(min_count=1)
        if len(window) == n_days:
            full_ref.append(reference.loc[start])
            full_daily.append(total)
        else:
            part_ref.append(reference.loc[start])
            part_daily.append(total * n_days / len(window))
    factor = _median_ratio(pd.DataFrame(full_ref), pd.DataFrame(full_daily)) if full_ref else math.nan
    if math.isnan(factor) and part_ref:
        factor = _median_ratio(pd.DataFrame(part_ref), pd.DataFrame(part_daily))
    if math.isnan(factor):
        raise RescalingError(
            "Could not rescale a sub-period: it does not overlap with the low-frequency data, "
            "or all values are zero."
        )
    return daily * factor


def stitch_subperiods(
    chunks: Sequence[pd.DataFrame], reference: pd.DataFrame, frequency: str
) -> pd.DataFrame:
    """Rescale daily sub-period downloads against ``reference`` and join them.

    The result is normalised so that its maximum is 100.
    """
    chunks = [c for c in chunks if not c.empty]
    if not chunks:
        return pd.DataFrame(columns=reference.columns, index=pd.DatetimeIndex([], name="date"), dtype=float)
    if frequency == HOURLY:
        return normalize(pd.concat(chunks).sort_index())
    scaled = [scale_to_reference(c, reference, frequency) for c in chunks]
    data = pd.concat(scaled).sort_index()
    data = data[~data.index.duplicated(keep="first")]
    return normalize(data)


def merge_keyword_groups(groups: Sequence[pd.DataFrame], anchor: str) -> pd.DataFrame:
    """Put keyword groups sharing the column ``anchor`` on a common scale.

    Every group is rescaled so that its ``anchor`` column matches the one of the
    first group, then all columns are joined and normalised to a maximum of 100.
    """
    if not groups:
        raise ValueError("No keyword groups to merge.")
    base = groups[0]
    merged = [base]
    for group in groups[1:]:
        factor = _median_ratio(base[anchor], group[anchor].reindex(base.index))
        if math.isnan(factor):
            raise RescalingError(
                f"Could not combine keyword groups: the anchor keyword {anchor!r} has no "
                "data. Put a keyword with non-zero search interest first."
            )
        merged.append((group * factor).drop(columns=anchor))
    return normalize(pd.concat(merged, axis=1))


def keyword_groups(keywords: Sequence[T], group_size: int) -> list[list[T]]:
    """Split ``keywords`` into groups of at most ``group_size`` elements.

    Every group starts with the first keyword, which serves as the anchor to
    rescale the groups against each other.
    """
    if group_size < 2 and len(keywords) > 1:
        raise ValueError("group_size must be at least 2 to combine several keywords.")
    keywords = list(keywords)
    if len(keywords) <= group_size:
        return [keywords]
    anchor, rest = keywords[0], keywords[1:]
    step = group_size - 1
    return [[anchor, *rest[i : i + step]] for i in range(0, len(rest), step)]


def split_period(start: date, end: date, max_days: int) -> list[tuple[date, date]]:
    """Split the inclusive range ``start``..``end`` into near-equal sub-periods.

    Every sub-period has at most ``max_days`` days; together they cover the
    full range without overlapping.
    """
    if end < start:
        raise ValueError("end must not be before start.")
    if max_days < 1:
        raise ValueError("max_days must be positive.")
    n_days = (end - start).days + 1
    n_periods = math.ceil(n_days / max_days)
    length = math.ceil(n_days / n_periods)
    periods = []
    current = start
    while current <= end:
        period_end = min(current + timedelta(days=length - 1), end)
        periods.append((current, period_end))
        current = period_end + timedelta(days=1)
    return periods


def previous_weekday(day: D, weekday: int) -> D:
    """Round ``day`` down to the closest date falling on ``weekday`` (Monday=0)."""
    return day - timedelta(days=(day.weekday() - weekday) % 7)


def next_weekday(day: D, weekday: int) -> D:
    """Round ``day`` up to the closest date falling on ``weekday`` (Monday=0)."""
    return day + timedelta(days=(weekday - day.weekday()) % 7)
