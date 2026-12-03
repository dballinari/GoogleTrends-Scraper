import pandas as pd
import pytest

from gtrends_scraper import cli

from .fake_google import FakeGoogle


def test_cli_writes_csv(tmp_path, monkeypatch):
    fake = FakeGoogle()
    monkeypatch.setattr("gtrends_scraper.scraper.PlaywrightBrowser", lambda **_: fake)
    out = tmp_path / "trends.csv"
    code = cli.main(
        ["foo", "bar", "-s", "2019-01-01", "-e", "2019-01-31", "-g", "US", "--sleep", "0", "-o", str(out)]
    )
    assert code == 0
    data = pd.read_csv(out, index_col="date", parse_dates=True)
    assert list(data.columns) == ["foo", "bar"]
    assert len(data) == 31
    assert fake.closed


def test_cli_reports_errors(monkeypatch, capsys):
    monkeypatch.setattr("gtrends_scraper.scraper.PlaywrightBrowser", lambda **_: FakeGoogle())
    assert cli.main(["foo", "-s", "2019-02-01", "-e", "2019-01-01", "--sleep", "0"]) == 1
    assert "error:" in capsys.readouterr().err


def test_cli_passes_browser_options(monkeypatch):
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs)
        return FakeGoogle()

    monkeypatch.setattr("gtrends_scraper.scraper.PlaywrightBrowser", factory)
    cli.main(
        [
            "foo",
            "-s",
            "2019-01-01",
            "-e",
            "2019-01-05",
            "--sleep",
            "0",
            "--show-browser",
            "--channel",
            "chrome",
        ]
    )
    assert seen["headless"] is False
    assert seen["channel"] == "chrome"


def test_cli_profile_is_passed_to_browser(monkeypatch):
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs)
        return FakeGoogle()

    monkeypatch.setattr("gtrends_scraper.scraper.PlaywrightBrowser", factory)
    cli.main(["foo", "-s", "2019-01-01", "-e", "2019-01-05", "--sleep", "0", "--profile", "prof"])
    assert seen["user_data_dir"] == "prof"


def test_cli_login(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "login", lambda profile, channel=None: calls.append((profile, channel)))
    assert cli.main(["--login", "--profile", "prof", "--channel", "chrome"]) == 0
    assert calls == [("prof", "chrome")]


@pytest.mark.parametrize("argv", [["--login"], ["foo"], ["-s", "2019-01-01", "-e", "2019-01-02"]])
def test_cli_rejects_incomplete_arguments(argv):
    with pytest.raises(SystemExit):
        cli.main(argv)
