from datetime import date
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from gtrends_scraper.exceptions import RescalingError
from gtrends_scraper.parsing import MONTHLY, WEEKLY
from gtrends_scraper.rescaling import (
    keyword_groups,
    merge_keyword_groups,
    next_weekday,
    normalize,
    previous_weekday,
    scale_to_reference,
    split_period,
    stitch_subperiods,
)


def test_keyword_groups_share_anchor_and_respect_limit():
    assert keyword_groups(["a", "b"], 5) == [["a", "b"]]
    groups = keyword_groups(list("abcdefghij"), 5)
    assert groups == [list("abcde"), list("afghi"), list("aj")]
    assert all(len(g) <= 5 and g[0] == "a" for g in groups)
    assert {k for g in groups for k in g} == set("abcdefghij")


def test_split_period_covers_range_without_overlap():
    periods = split_period(date(2020, 1, 1), date(2020, 12, 31), 200)
    assert periods[0][0] == date(2020, 1, 1)
    assert periods[-1][1] == date(2020, 12, 31)
    assert all((e - s).days + 1 <= 200 for s, e in periods)
    for (_, prev_end), (next_start, _) in pairwise(periods):
        assert (next_start - prev_end).days == 1


def test_split_period_keeps_single_last_day():
    # 201 days with max 200 -> two near-equal periods, nothing dropped.
    periods = split_period(date(2020, 1, 1), date(2020, 7, 19), 200)
    days = sum((e - s).days + 1 for s, e in periods)
    assert days == 201
    assert split_period(date(2020, 1, 1), date(2020, 1, 1), 200) == [(date(2020, 1, 1), date(2020, 1, 1))]
    with pytest.raises(ValueError):
        split_period(date(2020, 1, 2), date(2020, 1, 1), 10)


def test_weekday_rounding():
    wednesday = date(2024, 1, 3)
    assert previous_weekday(wednesday, 6) == date(2023, 12, 31)  # Sunday
    assert next_weekday(wednesday, 5) == date(2024, 1, 6)  # Saturday
    assert previous_weekday(wednesday, 2) == wednesday == next_weekday(wednesday, 2)


def _sunday_weeks(daily: pd.DataFrame) -> pd.DataFrame:
    sundays = daily.index - pd.to_timedelta((daily.index.dayofweek + 1) % 7, unit="D")
    return daily.groupby(sundays).sum()


def test_scale_to_reference_recovers_weekly_scale():
    index = pd.date_range("2020-01-05", "2020-06-27", freq="D")  # Sunday .. Saturday
    truth = pd.DataFrame({"x": np.linspace(10, 50, len(index))}, index=index)
    reference = _sunday_weeks(truth) * 0.37
    chunk = truth.loc["2020-02-10":"2020-03-20"] * 5.0  # arbitrary scale, partial weeks at both ends
    scaled = scale_to_reference(chunk, reference, WEEKLY)
    expected = truth.loc["2020-02-10":"2020-03-20"] * 0.37
    pd.testing.assert_frame_equal(scaled, expected)


def test_scale_to_reference_monthly_and_short_chunk_fallback():
    index = pd.date_range("2020-01-01", "2020-12-31", freq="D")
    truth = pd.DataFrame({"x": np.full(len(index), 2.0)}, index=index)
    reference = truth.resample("MS").sum() * 3
    scaled = scale_to_reference(truth.loc["2020-03-01":"2020-05-31"], reference, MONTHLY)
    assert np.allclose(scaled["x"], 6.0)
    # A five-day chunk covers no full week: extrapolate the partial week.
    weekly = _sunday_weeks(truth)
    short = scale_to_reference(truth.loc["2020-03-02":"2020-03-06"] * 10, weekly, WEEKLY)
    assert np.allclose(short["x"], 2.0)


def test_scale_to_reference_raises_without_usable_overlap():
    reference = pd.DataFrame({"x": [0.0]}, index=pd.DatetimeIndex(["2020-01-05"]))
    daily = pd.DataFrame({"x": [1.0, 2.0]}, index=pd.date_range("2020-01-06", periods=2))
    with pytest.raises(RescalingError):
        scale_to_reference(daily, reference, WEEKLY)


def test_stitch_subperiods_ignores_empty_chunks_and_normalizes():
    index = pd.date_range("2020-01-05", "2020-03-28", freq="D")
    truth = pd.DataFrame({"x": np.arange(1, len(index) + 1, dtype=float)}, index=index)
    reference = _sunday_weeks(truth)
    chunks = [truth.iloc[:40] * 2, truth.iloc[0:0], truth.iloc[40:] * 7]
    stitched = stitch_subperiods(chunks, reference, WEEKLY)
    pd.testing.assert_frame_equal(stitched, normalize(truth))
    assert stitch_subperiods([], reference, WEEKLY).empty


def test_merge_keyword_groups_uses_anchor():
    index = pd.date_range("2020-01-01", periods=10)
    a = pd.Series(np.arange(1, 11, dtype=float), index=index)
    first = pd.DataFrame({"a": a, "b": 2 * a})
    second = pd.DataFrame({"a": a / 4, "c": a})  # c is 4 * a on the common scale
    merged = merge_keyword_groups([first, second], "a")
    assert list(merged.columns) == ["a", "b", "c"]
    assert merged.max().max() == 100
    assert np.allclose(merged["c"], 2 * merged["b"])


def test_merge_keyword_groups_zero_anchor():
    index = pd.date_range("2020-01-01", periods=3)
    first = pd.DataFrame({"a": [0.0, 0, 0], "b": [1.0, 2, 3]}, index=index)
    second = pd.DataFrame({"a": [0.0, 0, 0], "c": [1.0, 2, 3]}, index=index)
    with pytest.raises(RescalingError, match="anchor"):
        merge_keyword_groups([first, second], "a")


def test_normalize_handles_all_zero():
    zero = pd.DataFrame({"x": [0.0, 0.0]})
    pd.testing.assert_frame_equal(normalize(zero), zero)
