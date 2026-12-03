from datetime import date
from urllib.parse import parse_qs, urlparse

import pytest

from gtrends_scraper.urls import explore_url


def test_basic_url():
    url = explore_url(["foo"], date(2019, 1, 1), date(2019, 3, 31))
    assert url == "https://trends.google.com/trends/explore?date=2019-01-01%202019-03-31&q=foo&hl=en-US"


def test_region_category_and_encoding():
    url = explore_url(["c++", "AT&T", "café", "two words"], date(2019, 1, 1), date(2019, 1, 2), "CH", 7)
    query = parse_qs(urlparse(url).query)
    assert query["q"] == ["c++,AT&T,café,two words"]
    assert query["geo"] == ["CH"]
    assert query["cat"] == ["7"]
    assert "c%2B%2B" in url and "AT%26T" in url


def test_category_zero_is_kept():
    assert "cat=0" in explore_url(["foo"], date(2019, 1, 1), date(2019, 1, 2), category=0)


def test_rejects_commas_and_empty():
    with pytest.raises(ValueError):
        explore_url(["a,b"], date(2019, 1, 1), date(2019, 1, 2))
    with pytest.raises(ValueError):
        explore_url([], date(2019, 1, 1), date(2019, 1, 2))
