"""Construction of Google Trends "Explore" URLs."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from urllib.parse import quote, urlencode

EXPLORE_URL = "https://trends.google.com/trends/explore"
HOME_URL = "https://trends.google.com/trends/"
EXPLORE_HOST = "https://trends.google.com/"
#: Google sign-in page that returns to the new Explore page afterwards.
LOGIN_URL = "https://accounts.google.com/ServiceLogin?continue=https://trends.google.com/explore"
DATE_FORMAT = "%Y-%m-%d"


def explore_url(
    keywords: Sequence[str],
    start: date,
    end: date,
    region: str | None = None,
    category: int | None = None,
    language: str = "en-US",
) -> str:
    """Build the URL of the Google Trends Explore page for a query.

    Args:
        keywords: Up to five search terms.
        start: First day of the time range.
        end: Last day of the time range (inclusive).
        region: Geo code such as ``"US"`` or ``"US-NY"``. ``None`` means worldwide.
        category: Numeric Google Trends category (e.g. ``7`` for Finance).
        language: Interface language. English keeps the CSV headers predictable.
    """
    if not keywords:
        raise ValueError("At least one keyword is required.")
    for keyword in keywords:
        if "," in keyword:
            raise ValueError(f"Keywords cannot contain commas: {keyword!r}")
    params: list[tuple[str, str]] = []
    if category is not None:
        params.append(("cat", str(category)))
    params.append(("date", f"{start.strftime(DATE_FORMAT)} {end.strftime(DATE_FORMAT)}"))
    if region:
        params.append(("geo", region))
    params.append(("q", ",".join(k.strip() for k in keywords)))
    params.append(("hl", language))
    return f"{EXPLORE_URL}?{urlencode(params, quote_via=quote, safe=',')}"
