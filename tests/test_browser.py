"""Drive a real Chromium against a local page that mimics the Google Trends Explore page.

Set ``PLAYWRIGHT_CHROMIUM_EXECUTABLE`` to use a specific browser binary.
"""

from __future__ import annotations

import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gtrends_scraper import (
    ExploreUnavailableError,
    GoogleTrendsScraper,
    PlaywrightBrowser,
    RateLimitError,
    ScrapingError,
)

pytestmark = pytest.mark.browser

CSV = (
    "Category: All categories\\n\\nDay,foo: (United States)\\n"
    "2019-01-01,40\\n2019-01-02,100\\n2019-01-03,<1\\n"
)

EXPLORE_PAGE = f"""<!doctype html><html><body>
<widget type="fe_line_chart"><div class="widget-actions">
  <button class="widget-actions-item export" style="display:none">download</button>
</div></widget>
<script>
  const button = document.querySelector('.export');
  // The real page renders the chart asynchronously.
  setTimeout(() => {{ button.style.display = 'inline'; }}, 300);
  button.addEventListener('click', () => {{
    const blob = new Blob(["{CSV}"], {{type: 'text/csv'}});
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'multiTimeline.csv';
    link.click();
  }});
</script></body></html>"""

NO_DATA_PAGE = "<html><body><p>Hmm, your search doesn't have enough data to show here.</p></body></html>"
BROKEN_PAGE = "<html><body><p>Oops! Something went wrong.</p></body></html>"
SIGN_IN_PAGE = (
    "<html><body><p>Sign in to try the new Explore</p>"
    "<p>Classic Explore is expiring soon, but you can still use it for a little longer.</p></body></html>"
)
THROTTLED_PAGE = (
    "<html><body><p>Oops! Something went wrong.</p>"
    "<script>fetch('/trends/api/widgetdata/multiline?req=1')</script></body></html>"
)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/trends/explore"):
            # Google redirecting the classic page to the new Explore page.
            self.send_response(302)
            self.send_header("Location", "/explore")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        routes = {
            "/explore": (200, EXPLORE_PAGE),
            "/nodata": (200, NO_DATA_PAGE),
            "/broken": (200, BROKEN_PAGE),
            "/throttled": (200, THROTTLED_PAGE),
            "/signin": (200, SIGN_IN_PAGE),
        }
        status, body = routes.get(self.path.split("?")[0], (429, "Too Many Requests"))
        payload = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture(scope="module")
def browser():
    instance = PlaywrightBrowser(timeout=3, executable_path=os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE"))
    instance.warm_up_url = None
    try:
        instance.start()
    except ScrapingError as exc:
        pytest.skip(f"Chromium is not available: {exc}")
    yield instance
    instance.close()


def test_downloads_csv(server, browser):
    text = browser.fetch_csv(f"{server}/explore?q=foo")
    assert text.startswith("Category: All categories")
    assert "2019-01-03,<1" in text


def test_hides_headless_user_agent(browser):
    assert "HeadlessChrome" not in browser._page.evaluate("navigator.userAgent")
    assert browser._page.evaluate("navigator.webdriver") is None


def test_no_data_returns_empty_string(server, browser):
    assert browser.fetch_csv(f"{server}/nodata") == ""


def test_rate_limit_and_missing_button(server, browser):
    with pytest.raises(RateLimitError):
        browser.fetch_csv(f"{server}/other")
    with pytest.raises(ScrapingError):
        browser.fetch_csv(f"{server}/broken")


def test_throttled_api_calls_raise_rate_limit(server, browser):
    with pytest.raises(RateLimitError, match="widgetdata/multiline: 429"):
        browser.fetch_csv(f"{server}/throttled")


def test_debug_snapshot(server, browser, tmp_path, monkeypatch):
    monkeypatch.setenv("GTRENDS_DEBUG_DIR", str(tmp_path))
    with pytest.raises(ScrapingError):
        browser.fetch_csv(f"{server}/broken")
    saved = sorted(p.suffix for p in tmp_path.iterdir())
    assert saved == [".html", ".png"]


def test_scraper_end_to_end_with_real_browser(server, browser, monkeypatch):
    monkeypatch.setattr("gtrends_scraper.scraper.explore_url", lambda *args: f"{server}/explore")
    scraper = GoogleTrendsScraper(sleep=0, browser=browser)
    data = scraper.get_trends("foo", "2019-01-01", "2019-01-03")
    assert data["foo"].tolist() == [40.0, 100.0, 0.5]


def test_sign_in_wall_raises_explore_unavailable(server, browser):
    with pytest.raises(ExploreUnavailableError, match="sign-in prompt"):
        browser.fetch_csv(f"{server}/signin")


def test_redirect_to_new_explore_raises_explore_unavailable(server, browser):
    with pytest.raises(ExploreUnavailableError, match="classic Explore"):
        browser.fetch_csv(f"{server}/trends/explore?q=foo")
