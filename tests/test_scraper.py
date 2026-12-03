from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

import gtrends_scraper
from gtrends_scraper import ExploreUnavailableError, GoogleTrendsScraper, ScrapingError
from gtrends_scraper.rescaling import normalize

from .fake_google import FakeGoogle


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("gtrends_scraper.scraper.time.sleep", lambda _: None)


def correlation(a: pd.Series, b: pd.Series) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def assert_close_to_truth(result: pd.DataFrame, truth: pd.DataFrame, tolerance: float = 0.03) -> None:
    expected = normalize(truth)
    assert result.index.equals(expected.index)
    assert list(result.columns) == list(expected.columns)
    relative_error = (result - expected).abs().to_numpy().mean() / 100
    assert relative_error < tolerance, relative_error
    for column in expected:
        assert correlation(result[column], expected[column]) > 0.98


def test_short_range_is_one_daily_request():
    fake = FakeGoogle()
    scraper = GoogleTrendsScraper(sleep=0, browser=fake)
    result = scraper.get_trends("foo", "2019-02-01", "2019-03-15", region="US")
    assert len(fake.urls) == 1
    assert "geo=US" in fake.urls[0]
    assert_close_to_truth(result, fake.data.loc["2019-02-01":"2019-03-15", ["foo"]])


def test_long_weekly_range_is_stitched():
    fake = FakeGoogle()
    scraper = GoogleTrendsScraper(sleep=0, browser=fake)
    result = scraper.get_trends(["foo", "bar"], "2017-03-15", "2019-06-30")
    # 1 weekly request + ceil(838 / 200) = 5 daily requests
    assert len(fake.urls) == 6
    assert result.index.name == "date"
    assert result.notna().all().all()
    assert_close_to_truth(result, fake.data.loc["2017-03-15":"2019-06-30", ["foo", "bar"]])


def test_very_long_monthly_range_is_stitched():
    fake = FakeGoogle()
    scraper = GoogleTrendsScraper(sleep=0, browser=fake)
    result = scraper.get_trends("foo", date(2015, 1, 10), datetime(2020, 12, 20))
    assert_close_to_truth(result, fake.data.loc["2015-01-10":"2020-12-20", ["foo"]])


def test_more_than_five_keywords():
    fake = FakeGoogle()
    keywords = ["foo", "bar", "baz", "qux", "quux", "corge", "grault"]
    result = GoogleTrendsScraper(sleep=0, browser=fake).get_trends(keywords, "2019-01-01", "2019-04-30")
    assert len(fake.urls) == 2  # the fake asserts at most five keywords per request
    assert_close_to_truth(result, fake.data.loc["2019-01-01":"2019-04-30", keywords])


def test_custom_date_format():
    fake = FakeGoogle()
    scraper = GoogleTrendsScraper(sleep=0, browser=fake, date_format="%d.%m.%Y")
    result = scraper.get_trends("foo", "01.02.2019", "28.02.2019")
    assert result.index[0] == pd.Timestamp("2019-02-01")
    assert result.index[-1] == pd.Timestamp("2019-02-28")


def test_retries_then_succeeds():
    fake = FakeGoogle(fail_first=2)
    result = GoogleTrendsScraper(sleep=0, browser=fake, max_retries=2).get_trends(
        "foo", "2019-01-01", "2019-01-31"
    )
    assert len(fake.urls) == 3
    assert len(result) == 31


def test_gives_up_after_max_retries():
    fake = FakeGoogle(fail_first=10)
    with pytest.raises(ScrapingError, match="Giving up"):
        GoogleTrendsScraper(sleep=0, browser=fake, max_retries=1).get_trends(
            "foo", "2019-01-01", "2019-01-31"
        )
    assert len(fake.urls) == 2


def test_explore_unavailable_is_not_retried():
    class NewExploreOnly(FakeGoogle):
        def fetch_csv(self, url):
            self.urls.append(url)
            raise ExploreUnavailableError("sign-in required")

    fake = NewExploreOnly()
    scraper = GoogleTrendsScraper(sleep=0, browser=fake, max_retries=5)
    with pytest.raises(ExploreUnavailableError):
        scraper.get_trends("foo", "2019-01-01", "2019-01-31")
    assert len(fake.urls) == 1


def test_no_data_gives_empty_frame():
    class NoData(FakeGoogle):
        def fetch_csv(self, url):
            return ""

    result = GoogleTrendsScraper(sleep=0, browser=NoData()).get_trends("zzz", "2019-01-01", "2019-01-31")
    assert result.empty
    assert list(result.columns) == ["zzz"]


@pytest.mark.parametrize(
    ("keywords", "start", "end"),
    [
        ([], "2019-01-01", "2019-01-02"),
        (["a", "a"], "2019-01-01", "2019-01-02"),
        ("a", "2019-01-02", "2019-01-01"),
    ],
)
def test_invalid_arguments(keywords, start, end):
    with pytest.raises(ValueError):
        GoogleTrendsScraper(sleep=0, browser=FakeGoogle()).get_trends(keywords, start, end)


def test_context_manager_closes_browser():
    fake = FakeGoogle()
    with GoogleTrendsScraper(sleep=0, browser=fake) as scraper:
        scraper.get_trends("foo", "2019-01-01", "2019-01-10")
    assert fake.closed


def test_get_trends_helper(monkeypatch):
    fake = FakeGoogle()
    monkeypatch.setattr("gtrends_scraper.scraper.PlaywrightBrowser", lambda **_: fake)
    result = gtrends_scraper.get_trends("foo", "2019-01-01", "2019-01-10", sleep=0)
    assert len(result) == 10
    assert fake.closed


def test_browser_options_conflict():
    with pytest.raises(TypeError):
        GoogleTrendsScraper(browser=FakeGoogle(), channel="chrome")
