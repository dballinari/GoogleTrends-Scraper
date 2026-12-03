"""A persistent browser profile keeps cookies (and so a Google sign-in) between runs.

Separate module from ``test_browser`` because Playwright allows one running instance per thread.
"""

from __future__ import annotations

import os

import pytest

from gtrends_scraper import PlaywrightBrowser, ScrapingError

from .test_browser import server  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.browser


def test_persistent_profile_keeps_cookies(server, tmp_path):  # noqa: F811
    profile = tmp_path / "profile"
    for expected in (None, "yes"):
        instance = PlaywrightBrowser(
            timeout=3, executable_path=os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE"), user_data_dir=profile
        )
        instance.warm_up_url = None
        try:
            instance.start()
        except ScrapingError as exc:
            pytest.skip(f"Chromium is not available: {exc}")
        try:
            assert instance.fetch_csv(f"{server}/explore?q=foo").startswith("Category")
            page = instance._page
            assert "HeadlessChrome" not in page.evaluate("navigator.userAgent")
            cookie = page.evaluate("document.cookie.split('; ').find(c => c.startsWith('signed='))")
            assert (cookie.split("=")[1] if cookie else None) == expected
            page.evaluate("document.cookie = 'signed=yes; max-age=3600'")
        finally:
            instance.close()
