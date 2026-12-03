"""A stand-in for Google Trends that serves CSV files computed from known daily data."""

from __future__ import annotations

from datetime import date, datetime
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd


def true_series(start: str = "2015-01-01", end: str = "2020-12-31", seed: int = 0) -> pd.DataFrame:
    """Daily 'search volumes' for a few keywords with trends, seasonality and noise."""
    index = pd.date_range(start, end, freq="D")
    rng = np.random.default_rng(seed)
    t = np.arange(len(index))
    weekly = 1 + 0.3 * np.sin(2 * np.pi * t / 7)
    data = {}
    for i, keyword in enumerate(["foo", "bar", "baz", "qux", "quux", "corge", "grault"]):
        level = 1000 * (i + 1) * (1 + 0.5 * np.sin(2 * np.pi * t / 365 + i))
        data[keyword] = level * weekly * rng.lognormal(0, 0.05, len(index))
    return pd.DataFrame(data, index=index)


def to_csv(data: pd.DataFrame, label: str, region: str | None) -> str:
    where = region or "Worldwide"
    scaled = 100 * data / data.max().max()
    rounded = scaled.round().astype(int).astype(str)
    rounded = rounded.mask((scaled > 0) & (scaled < 0.5), "<1")
    lines = ["Category: All categories", ""]
    lines.append(",".join([label, *[f"{c}: ({where})" for c in data.columns]]))
    for day, row in rounded.iterrows():
        fmt = "%Y-%m" if label == "Month" else "%Y-%m-%d"
        lines.append(",".join([day.strftime(fmt), *row.tolist()]))
    return "\n".join(lines) + "\n"


class FakeGoogle:
    """Implements the ``CsvFetcher`` protocol on top of :func:`true_series`."""

    def __init__(self, data: pd.DataFrame | None = None, daily_limit: int = 269, fail_first: int = 0) -> None:
        self.data = true_series() if data is None else data
        self.daily_limit = daily_limit
        self.fail_first = fail_first
        self.urls: list[str] = []
        self.closed = False

    def fetch_csv(self, url: str) -> str:
        from gtrends_scraper.exceptions import ScrapingError

        self.urls.append(url)
        if self.fail_first > 0:
            self.fail_first -= 1
            raise ScrapingError("simulated failure")
        query = parse_qs(urlparse(url).query)
        keywords = query["q"][0].split(",")
        assert len(keywords) <= 5, "Google accepts at most five keywords"
        start, end = (datetime.strptime(d, "%Y-%m-%d").date() for d in query["date"][0].split(" "))
        region = query.get("geo", [None])[0]
        return self.csv_for(keywords, start, end, region)

    def csv_for(self, keywords: list[str], start: date, end: date, region: str | None) -> str:
        window = self.data.loc[str(start) : str(end), keywords]
        n_days = (end - start).days + 1
        if n_days <= self.daily_limit:
            return to_csv(window, "Day", region)
        if n_days <= 5 * 365:
            # Google's weeks run from Sunday to Saturday and are labelled by the Sunday.
            sundays = window.index - pd.to_timedelta((window.index.dayofweek + 1) % 7, unit="D")
            weekly = window.groupby(sundays).sum()
            return to_csv(weekly, "Week", region)
        monthly = window.resample("MS").sum()
        return to_csv(monthly, "Month", region)

    def close(self) -> None:
        self.closed = True
