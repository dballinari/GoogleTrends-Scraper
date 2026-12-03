"""Smoke test against the real Google Trends. Run with ``GTRENDS_LIVE=1 pytest -m live``."""

import pytest

from gtrends_scraper import GoogleTrendsScraper

pytestmark = [pytest.mark.live, pytest.mark.browser]


def test_live_daily_series():
    with GoogleTrendsScraper(sleep=5, max_retries=1) as scraper:
        data = scraper.get_trends(["python", "java"], "2023-01-01", "2023-12-31", region="US")
    assert len(data) == 365
    assert list(data.columns) == ["python", "java"]
    assert data.max().max() == pytest.approx(100)
    assert data.notna().all().all()
