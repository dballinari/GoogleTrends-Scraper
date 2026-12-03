"""Headless browser that downloads CSV files from the Google Trends web page."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import urlparse

from .exceptions import ExploreUnavailableError, RateLimitError, ScrapingError
from .urls import HOME_URL

if TYPE_CHECKING:
    from playwright.sync_api import Browser, BrowserContext, Page, Playwright

logger = logging.getLogger(__name__)

#: CSS selector of the "download CSV" button of the interest-over-time chart.
EXPORT_BUTTON_SELECTOR = "widget[type='fe_line_chart'] .widget-actions-item.export"
#: Text Google shows when a query has too little search volume.
NO_DATA_PATTERN = re.compile(r"(doesn.t have enough data|not enough data)", re.IGNORECASE)
#: Text Google shows when it throttles requests.
RATE_LIMIT_PATTERN = re.compile(r"(too many requests|error 429|\b429\b)", re.IGNORECASE)
#: Text of the new Explore page, which only works for signed-in users.
SIGN_IN_PATTERN = re.compile(
    r"(sign in to try the new explore|classic explore (is|has) (expired|been))", re.IGNORECASE
)
#: Message for :class:`~gtrends_scraper.exceptions.ExploreUnavailableError`.
EXPLORE_UNAVAILABLE_MESSAGE = (
    "Google did not serve the classic Explore page for {url} (it showed {where}). "
    "Google is replacing classic Explore with a new page that requires signing in, "
    "which this version of gtrends-scraper does not support yet."
)
#: Buttons on Google's cookie consent page (shown in the EU/UK/CH).
CONSENT_BUTTON_PATTERN = re.compile(r"^\s*(Reject all|Accept all)\s*$", re.IGNORECASE)


class CsvFetcher(Protocol):
    """Anything that can turn a Google Trends Explore URL into CSV text."""

    def fetch_csv(self, url: str) -> str:
        """Return the content of the CSV file, or ``""`` if Google has no data."""

    def close(self) -> None:
        """Release all resources."""


class PlaywrightBrowser:
    """Drives a Chromium browser with Playwright and clicks the CSV export button.

    Args:
        headless: Run the browser without a visible window.
        language: Browser locale; English keeps the CSV headers predictable.
        timeout: Seconds to wait for the chart to load before giving up.
        executable_path: Optional path to a Chromium/Chrome binary to use
            instead of the browser installed by ``playwright install``.
        channel: Optional browser channel such as ``"chrome"`` or ``"msedge"``
            to use a locally installed browser.
        launch_options: Extra keyword arguments for ``chromium.launch``.
    """

    def __init__(
        self,
        headless: bool = True,
        language: str = "en-US",
        timeout: float = 30.0,
        executable_path: str | None = None,
        channel: str | None = None,
        launch_options: dict[str, Any] | None = None,
    ) -> None:
        self.headless = headless
        self.language = language
        self.timeout_ms = timeout * 1000
        self.executable_path = executable_path
        self.channel = channel
        self.launch_options = dict(launch_options or {})
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self.warm_up_url: str | None = HOME_URL
        #: HTTP statuses of the Trends API calls made by the current page.
        self.api_responses: list[tuple[int, str]] = []

    @property
    def is_running(self) -> bool:
        return self._page is not None

    def start(self) -> None:
        """Launch the browser. Does nothing if it is already running."""
        if self.is_running:
            return
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:  # pragma: no cover - playwright is a hard dependency
            raise ScrapingError("Playwright is not installed: pip install playwright") from exc

        self._playwright = sync_playwright().start()
        options: dict[str, Any] = {
            "headless": self.headless,
            "args": ["--disable-blink-features=AutomationControlled"],
            **self.launch_options,
        }
        if self.executable_path:
            options["executable_path"] = self.executable_path
        if self.channel:
            options["channel"] = self.channel
        try:
            self._browser = self._playwright.chromium.launch(**options)
        except Exception as exc:
            self.close()
            raise ScrapingError(
                f"Could not launch Chromium ({exc}). Run `playwright install chromium` once, "
                "or pass channel='chrome' to use an installed Google Chrome."
            ) from exc

        # Headless Chromium announces itself as "HeadlessChrome", which Google may block.
        probe = self._browser.new_page()
        user_agent = probe.evaluate("navigator.userAgent")
        probe.close()
        self._context = self._browser.new_context(
            locale=self.language,
            accept_downloads=True,
            viewport={"width": 1920, "height": 1080},
            user_agent=user_agent.replace("HeadlessChrome", "Chrome"),
        )
        self._context.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
        )
        self._context.set_default_timeout(self.timeout_ms)
        self._page = self._context.new_page()
        self._page.on("response", self._record_api_response)
        if self.warm_up_url:
            # Visiting the home page first sets the cookies the Explore page expects.
            try:
                self._page.goto(self.warm_up_url, wait_until="domcontentloaded")
                self._accept_consent()
            except Exception as exc:
                logger.debug("Warm-up request failed: %s", exc)

    def _record_api_response(self, response: Any) -> None:
        if "/trends/api/" in response.url:
            path = response.url.split("?")[0].split("/trends/api/")[-1]
            self.api_responses.append((response.status, path))
            logger.debug("Trends API %s -> %s", path, response.status)

    def _accept_consent(self) -> None:
        page = self._page
        assert page is not None
        if "consent." not in page.url:
            return
        logger.debug("Answering Google's cookie consent page")
        button = page.get_by_role("button", name=CONSENT_BUTTON_PATTERN).first
        button.click()
        page.wait_for_url(lambda url: "consent." not in url)

    def fetch_csv(self, url: str) -> str:
        """Open ``url`` and download the interest-over-time CSV file.

        Returns:
            The CSV text, or ``""`` if Google reports that there is not enough data.

        Raises:
            RateLimitError: Google answered with HTTP 429.
            ExploreUnavailableError: Google showed the new, sign-in-only Explore page.
            ScrapingError: The export button did not appear or the download failed.
        """
        self.start()
        page = self._page
        assert page is not None
        logger.debug("Opening %s", url)
        self.api_responses = []
        response = page.goto(url, wait_until="domcontentloaded")
        if response is not None and response.status == 429:
            raise RateLimitError("Google Trends answered 429 (too many requests).")
        self._accept_consent()
        requested, landed = urlparse(url).path, urlparse(page.url).path
        if landed != requested and requested.endswith("/trends/explore") and landed.endswith("/explore"):
            self._save_debug_snapshot("classic-explore-unavailable")
            raise ExploreUnavailableError(EXPLORE_UNAVAILABLE_MESSAGE.format(url=url, where=page.url))

        button = page.locator(EXPORT_BUTTON_SELECTOR).first
        try:
            button.wait_for(state="visible")
        except Exception as exc:
            text = page.locator("body").inner_text(timeout=5000)
            if NO_DATA_PATTERN.search(text):
                logger.info("Google Trends has not enough data for %s", url)
                return ""
            if SIGN_IN_PATTERN.search(text):
                self._save_debug_snapshot("classic-explore-unavailable")
                raise ExploreUnavailableError(
                    EXPLORE_UNAVAILABLE_MESSAGE.format(url=url, where="a sign-in prompt")
                ) from exc
            self._save_debug_snapshot("no-export-button")
            failed = [f"{path}: {status}" for status, path in self.api_responses if status >= 400]
            if RATE_LIMIT_PATTERN.search(text) or any(s == 429 for s, _ in self.api_responses):
                raise RateLimitError(f"Google Trends is throttling requests ({', '.join(failed)}).") from exc
            detail = f" (failed API calls: {', '.join(failed)})" if failed else ""
            raise ScrapingError(f"The chart's export button did not appear for {url}{detail}") from exc

        try:
            with page.expect_download() as download_info:
                button.click()
            download = download_info.value
            path = download.path()
        except Exception as exc:
            self._save_debug_snapshot("download-failed")
            raise ScrapingError(f"Downloading the CSV file failed for {url}: {exc}") from exc
        return Path(path).read_text(encoding="utf-8-sig")

    def _save_debug_snapshot(self, reason: str) -> None:
        """Save a screenshot and the HTML of the page if ``GTRENDS_DEBUG_DIR`` is set."""
        directory = os.environ.get("GTRENDS_DEBUG_DIR")
        if not directory or self._page is None:
            return
        stem = Path(directory) / f"{time.strftime('%Y%m%d-%H%M%S')}-{reason}"
        try:
            stem.parent.mkdir(parents=True, exist_ok=True)
            self._page.screenshot(path=f"{stem}.png", full_page=True)
            Path(f"{stem}.html").write_text(self._page.content(), encoding="utf-8")
            logger.warning("Saved debug snapshot to %s.png/.html", stem)
        except Exception as exc:
            logger.debug("Could not save debug snapshot: %s", exc)

    def close(self) -> None:
        """Close the browser and stop Playwright."""
        for closer in (self._context, self._browser):
            if closer is not None:
                with contextlib.suppress(Exception):
                    closer.close()
        if self._playwright is not None:
            with contextlib.suppress(Exception):
                self._playwright.stop()
        self._page = self._context = self._browser = self._playwright = None
