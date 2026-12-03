"""High-level interface: :class:`GoogleTrendsScraper` and :func:`get_trends`."""

from __future__ import annotations

import contextlib
import logging
import random
import time
from collections.abc import Sequence
from datetime import date, datetime
from types import TracebackType
from typing import Any

import pandas as pd

from .browser import CsvFetcher, PlaywrightBrowser
from .exceptions import RateLimitError, ScrapingError
from .parsing import DAILY, HOURLY, parse_trends_csv
from .rescaling import (
    keyword_groups,
    merge_keyword_groups,
    next_weekday,
    normalize,
    previous_weekday,
    split_period,
    stitch_subperiods,
    to_daily,
)
from .urls import explore_url

logger = logging.getLogger(__name__)

#: Google Trends compares at most this many keywords in one query.
MAX_KEYWORDS = 5
#: Longest range (in days) downloaded in one go. Google returns daily data for
#: ranges up to roughly nine months; staying well below keeps that reliable.
MAX_DAYS = 200

DateLike = str | date | datetime | pd.Timestamp


class GoogleTrendsScraper:
    """Scrape daily Google Trends data over arbitrarily long time ranges.

    The browser is started on the first request. Close it with :meth:`close`,
    or use the scraper as a context manager::

        with GoogleTrendsScraper(sleep=2) as scraper:
            data = scraper.get_trends("foo", "2018-01-01", "2019-03-31", region="US")

    Args:
        sleep: Base pause in seconds between requests. The actual pause is
            random, between ``sleep`` and ``2 * sleep``, to look less like a bot.
        headless: Run the browser without a visible window.
        date_format: ``strptime`` format of the date strings passed to
            :meth:`get_trends`. ``date``/``datetime`` objects are accepted too.
        max_retries: How often a failed download is retried before giving up.
            Waiting time doubles after each failure.
        max_days: Longest range downloaded at daily frequency in one request.
        language: Language of the Google Trends interface.
        browser: Custom object with ``fetch_csv(url)`` and ``close()`` methods.
            Defaults to a :class:`~gtrends_scraper.browser.PlaywrightBrowser`.
        **browser_options: Passed on to :class:`~gtrends_scraper.browser.PlaywrightBrowser`
            (e.g. ``channel="chrome"`` or ``executable_path=...``).
    """

    def __init__(
        self,
        sleep: float = 1.0,
        headless: bool = True,
        date_format: str = "%Y-%m-%d",
        max_retries: int = 5,
        max_days: int = MAX_DAYS,
        language: str = "en-US",
        browser: CsvFetcher | None = None,
        **browser_options: Any,
    ) -> None:
        if sleep < 0:
            raise ValueError("sleep must not be negative.")
        if max_retries < 0:
            raise ValueError("max_retries must not be negative.")
        if browser is not None and browser_options:
            raise TypeError("browser_options cannot be combined with a custom browser.")
        self.sleep = sleep
        self.date_format = date_format
        self.max_retries = max_retries
        self.max_days = max_days
        self.language = language
        self.browser: CsvFetcher = browser or PlaywrightBrowser(
            headless=headless, language=language, **browser_options
        )
        self._last_request: float | None = None

    # ------------------------------------------------------------------ lifecycle
    def __enter__(self) -> GoogleTrendsScraper:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the browser. The scraper restarts it if it is used again."""
        self.browser.close()

    def __del__(self) -> None:
        # Never raise during garbage collection.
        with contextlib.suppress(Exception):
            self.close()

    # ------------------------------------------------------------------ public API
    def get_trends(
        self,
        keywords: str | Sequence[str],
        start: DateLike,
        end: DateLike,
        region: str | None = None,
        category: int | None = None,
    ) -> pd.DataFrame:
        """Download daily Google Trends data.

        Args:
            keywords: A keyword or a list of keywords. With more than five
                keywords, several queries are combined using the first keyword
                as a common reference.
            start: First day (string in ``date_format``, or a date).
            end: Last day, inclusive.
            region: Geo code such as ``"US"`` or ``"CH-ZH"``; ``None`` for worldwide.
            category: Numeric Google Trends category, e.g. ``7`` for Finance.

        Returns:
            A DataFrame indexed by date (``DatetimeIndex`` named ``"date"``) with
            one float column per keyword. Values are scaled so that the largest
            value over all keywords and days is 100.
        """
        keywords = [keywords] if isinstance(keywords, str) else list(keywords)
        if not keywords:
            raise ValueError("At least one keyword is required.")
        if len(set(keywords)) != len(keywords):
            raise ValueError("Keywords must be unique.")
        start_date, end_date = self._to_date(start), self._to_date(end)
        if end_date < start_date:
            raise ValueError("end must not be before start.")

        groups = [
            self._get_group(group, start_date, end_date, region, category)
            for group in keyword_groups(keywords, MAX_KEYWORDS)
        ]
        data = groups[0] if len(groups) == 1 else merge_keyword_groups(groups, keywords[0])
        data = data.reindex(columns=keywords)
        data = data.loc[(data.index >= pd.Timestamp(start_date)) & (data.index <= pd.Timestamp(end_date))]
        data.index.name = "date"
        return data

    # ------------------------------------------------------------------ internals
    def _to_date(self, value: DateLike) -> date:
        if isinstance(value, datetime):  # includes pandas.Timestamp
            return value.date()
        if isinstance(value, date):
            return value
        return datetime.strptime(value, self.date_format).date()

    def _get_group(
        self,
        keywords: list[str],
        start: date,
        end: date,
        region: str | None,
        category: int | None,
    ) -> pd.DataFrame:
        # Whole period, padded to full weeks, at whatever frequency Google chooses.
        url = explore_url(
            keywords, previous_weekday(start, 6), next_weekday(end, 5), region, category, self.language
        )
        reference, frequency = self._download(url, keywords)
        if frequency == DAILY:
            return normalize(reference)
        if frequency == HOURLY:
            return normalize(to_daily(reference))

        chunks = []
        for sub_start, sub_end in split_period(start, end, self.max_days):
            sub_url = explore_url(keywords, sub_start, sub_end, region, category, self.language)
            chunk, chunk_frequency = self._download(sub_url, keywords)
            if chunk_frequency == HOURLY:
                chunk = to_daily(chunk)
            elif chunk_frequency != DAILY and not chunk.empty:
                raise ScrapingError(
                    f"Expected daily data for {sub_start}..{sub_end} but got {chunk_frequency} data. "
                    "Try a smaller max_days."
                )
            chunks.append(chunk)
        return stitch_subperiods(chunks, reference, frequency)

    def _pause(self) -> None:
        if self._last_request is not None and self.sleep > 0:
            wait = self.sleep * (1 + random.random())
            elapsed = time.monotonic() - self._last_request
            if wait > elapsed:
                time.sleep(wait - elapsed)
        self._last_request = time.monotonic()

    def _download(self, url: str, keywords: list[str]) -> tuple[pd.DataFrame, str]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if attempt:
                backoff = max(self.sleep, 1.0) * 2**attempt
                if isinstance(last_error, RateLimitError):
                    backoff *= 5
                logger.warning(
                    "Request failed (%s); retrying in %.0fs (%d/%d)",
                    last_error,
                    backoff,
                    attempt,
                    self.max_retries,
                )
                time.sleep(backoff)
            self._pause()
            try:
                text = self.browser.fetch_csv(url)
            except ScrapingError as exc:
                last_error = exc
                continue
            return parse_trends_csv(text, keywords)
        raise ScrapingError(f"Giving up on {url} after {self.max_retries + 1} attempts") from last_error


def get_trends(
    keywords: str | Sequence[str],
    start: DateLike,
    end: DateLike,
    region: str | None = None,
    category: int | None = None,
    **scraper_options: Any,
) -> pd.DataFrame:
    """One-off convenience wrapper around :meth:`GoogleTrendsScraper.get_trends`.

    Starts a browser, downloads the data and closes the browser again.
    ``scraper_options`` are passed to :class:`GoogleTrendsScraper`.
    """
    with GoogleTrendsScraper(**scraper_options) as scraper:
        return scraper.get_trends(keywords, start, end, region=region, category=category)
