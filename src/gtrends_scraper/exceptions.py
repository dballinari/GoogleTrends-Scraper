"""Exceptions raised by :mod:`gtrends_scraper`."""

from __future__ import annotations


class GoogleTrendsError(Exception):
    """Base class for all errors raised by this package."""


class ScrapingError(GoogleTrendsError):
    """Google Trends data could not be downloaded, even after retrying."""


class RateLimitError(ScrapingError):
    """Google Trends answered with HTTP 429 (too many requests)."""


class ExploreUnavailableError(ScrapingError):
    """Google did not serve the classic Explore page this package scrapes.

    Google is replacing the classic Explore page with a new one that only works
    for signed-in users. Retrying does not help.
    """


class ParseError(GoogleTrendsError):
    """A file downloaded from Google Trends could not be parsed."""


class RescalingError(GoogleTrendsError):
    """Partial downloads could not be put on a common scale."""
