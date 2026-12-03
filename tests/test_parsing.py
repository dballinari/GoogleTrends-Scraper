import pandas as pd
import pytest

from gtrends_scraper.exceptions import ParseError
from gtrends_scraper.parsing import DAILY, HOURLY, MONTHLY, WEEKLY, infer_frequency, parse_trends_csv

DAILY_CSV = """Category: All categories

Day,foo: (United States),bar baz: (United States)
2019-01-01,10,<1
2019-01-02,100,3
2019-01-03,55,0
"""


def test_parses_daily_csv_with_metadata_header():
    data, frequency = parse_trends_csv(DAILY_CSV)
    assert frequency == DAILY
    assert list(data.columns) == ["foo", "bar baz"]
    assert data.index.name == "date"
    assert data.index[0] == pd.Timestamp("2019-01-01")
    assert data.loc["2019-01-01", "bar baz"] == 0.5
    assert data.dtypes.eq(float).all()


def test_renames_columns_to_keywords():
    data, _ = parse_trends_csv(DAILY_CSV, ["foo", "bar  baz"])
    assert list(data.columns) == ["foo", "bar  baz"]


def test_handles_bom_and_crlf():
    data, frequency = parse_trends_csv("﻿" + DAILY_CSV.replace("\n", "\r\n"))
    assert frequency == DAILY
    assert len(data) == 3


def test_weekly_and_monthly_frequency():
    weekly = "Week,foo: (Worldwide)\n2019-01-06,1\n2019-01-13,2\n2019-01-20,3\n"
    monthly = "Category: All categories\n\nMonth,foo: (Worldwide)\n2019-01,1\n2019-02,2\n2019-03,3\n"
    assert parse_trends_csv(weekly)[1] == WEEKLY
    data, frequency = parse_trends_csv(monthly)
    assert frequency == MONTHLY
    assert data.index[1] == pd.Timestamp("2019-02-01")


def test_unknown_date_column_name_is_fine():
    data, frequency = parse_trends_csv("Time,foo: (US)\n2019-01-01,1\n2019-01-02,2\n")
    assert frequency == DAILY
    assert list(data["foo"]) == [1.0, 2.0]


def test_no_data_returns_empty_frame():
    data, _ = parse_trends_csv("Category: All categories\n", ["foo"])
    assert data.empty
    assert list(data.columns) == ["foo"]
    assert parse_trends_csv("", ["foo"])[0].empty


def test_garbage_raises():
    with pytest.raises(ParseError):
        parse_trends_csv("a,b\n2019-01-01\nfoo,bar,baz\n2019-01-02")


def test_infer_frequency():
    assert infer_frequency(pd.date_range("2020-01-01", periods=5, freq="h")) == HOURLY
    assert infer_frequency(pd.date_range("2020-01-01", periods=5, freq="D")) == DAILY
    assert infer_frequency(pd.DatetimeIndex(["2020-01-01"])) == DAILY
    with pytest.raises(ParseError):
        infer_frequency(pd.date_range("2020-01-01", periods=5, freq="3D"))
