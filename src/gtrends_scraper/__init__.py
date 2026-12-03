"""Scrape daily Google Trends data over long time periods."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .browser import PlaywrightBrowser, login
from .exceptions import (
    ExploreUnavailableError,
    GoogleTrendsError,
    ParseError,
    RateLimitError,
    RescalingError,
    ScrapingError,
)
from .scraper import GoogleTrendsScraper, get_trends

try:
    __version__ = version("gtrends-scraper")
except PackageNotFoundError:  # pragma: no cover - running from a source checkout
    __version__ = "0.0.0"

__all__ = [
    "ExploreUnavailableError",
    "GoogleTrendsError",
    "GoogleTrendsScraper",
    "ParseError",
    "PlaywrightBrowser",
    "RateLimitError",
    "RescalingError",
    "ScrapingError",
    "__version__",
    "get_trends",
    "login",
]
