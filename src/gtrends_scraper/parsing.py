"""Parsing of the CSV files exported by Google Trends."""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .exceptions import ParseError

#: Value Google Trends uses for "more than zero, but less than one".
LESS_THAN_ONE = "<1"
#: Numeric value substituted for :data:`LESS_THAN_ONE`.
LESS_THAN_ONE_VALUE = 0.5

DAILY = "daily"
WEEKLY = "weekly"
MONTHLY = "monthly"
HOURLY = "hourly"


def _looks_like_date(value: str) -> bool:
    try:
        pd.Timestamp(value.strip())
    except (ValueError, TypeError):
        return False
    return True


def _find_header(lines: Sequence[str]) -> int:
    """Return the index of the header row of the time-series table.

    Google prepends a few metadata lines (e.g. ``Category: All categories``)
    followed by an empty line. The header is the first row that is directly
    followed by a row starting with a date.
    """
    for i in range(len(lines) - 1):
        header = next(csv.reader([lines[i]]), [])
        row = next(csv.reader([lines[i + 1]]), [])
        if len(header) >= 2 and len(row) >= 2 and _looks_like_date(row[0]):
            return i
    raise ParseError("Could not find the time-series table in the Google Trends CSV file.")


def _column_name(raw: str) -> str:
    # Google labels columns like "foo: (United States)" or "foo: (Worldwide)".
    name = raw.strip()
    if ": (" in name and name.endswith(")"):
        name = name[: name.rindex(": (")]
    return name


def infer_frequency(index: pd.DatetimeIndex) -> str:
    """Infer the sampling frequency of a Google Trends time series."""
    if len(index) < 2:
        return DAILY
    step = pd.Series(index).diff().dropna().median()
    if step < pd.Timedelta(days=1):
        return HOURLY
    if step == pd.Timedelta(days=1):
        return DAILY
    if step == pd.Timedelta(days=7):
        return WEEKLY
    if pd.Timedelta(days=28) <= step <= pd.Timedelta(days=31):
        return MONTHLY
    raise ParseError(f"Unsupported spacing between observations: {step}.")


def parse_trends_csv(text: str, keywords: Sequence[str] | None = None) -> tuple[pd.DataFrame, str]:
    """Parse a ``multiTimeline.csv`` file exported by Google Trends.

    Args:
        text: Content of the CSV file.
        keywords: If given and of the same length as the number of series in
            the file, the columns are renamed to these keywords.

    Returns:
        A tuple ``(data, frequency)``. ``data`` is a float DataFrame indexed by
        date. ``frequency`` is one of ``"daily"``, ``"weekly"``, ``"monthly"``
        or ``"hourly"``. Values reported as ``"<1"`` are set to 0.5. An empty
        DataFrame is returned when Google has no data for the query.
    """
    lines = [line for line in text.lstrip("﻿").splitlines() if line.strip()]
    try:
        header = _find_header(lines)
    except ParseError:
        if not any(_looks_like_date(next(csv.reader([ln]), [""])[0]) for ln in lines):
            # Only metadata and no table: Google found no data for the query.
            empty = pd.DataFrame(columns=list(keywords or []), dtype=float)
            empty.index = pd.DatetimeIndex([], name="date")
            return empty, DAILY
        raise

    data = pd.read_csv(io.StringIO("\n".join(lines[header:])), dtype=str)
    date_column = data.columns[0]
    try:
        index = pd.DatetimeIndex(pd.to_datetime(data[date_column].str.strip()), name="date")
    except (ValueError, TypeError) as exc:
        raise ParseError(f"Could not parse the dates in column {date_column!r}.") from exc
    if index.tz is not None:
        index = index.tz_localize(None)

    values = data.drop(columns=date_column)
    values = values.apply(lambda col: col.str.strip().replace(LESS_THAN_ONE, LESS_THAN_ONE_VALUE))
    values = values.apply(pd.to_numeric, errors="coerce").astype(float)
    values.index = index
    if keywords is not None and len(keywords) == values.shape[1]:
        values.columns = list(keywords)
    else:
        values.columns = [_column_name(c) for c in values.columns]
    values = values.replace([np.inf, -np.inf], np.nan)
    return values.sort_index(), infer_frequency(index)
