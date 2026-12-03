# Changelog

## 1.0.0 (unreleased)

First release as an installable package, `gtrends-scraper`.

### Breaking changes

- Import from `gtrends_scraper` instead of `src.GoogleTrendsScraper`.
- The browser is driven by Playwright instead of Selenium. Run `playwright install chromium` once;
  no chromedriver is needed. The `path_driver` argument is gone; use `channel="chrome"` or
  `executable_path=...` to pick a browser.
- The returned DataFrame's index is named `date`, and columns are always the keywords as given
  (previously they were sometimes Google's labels such as `foo: (United States)`).
- Requires Python 3.10+.
- `del scraper` no longer closes the browser. Use `with GoogleTrendsScraper() as scraper:` or call
  `scraper.close()` (closing Playwright from a destructor could hang the interpreter).

### New

- `pyproject.toml` packaging, `gtrends-scraper` command line tool and `get_trends()` one-liner.
- Context-manager support (`with GoogleTrendsScraper() as s:`) and `close()`; the browser starts lazily.
- `date`/`datetime` objects are accepted as `start`/`end`.
- Retries with exponential back-off, `RateLimitError`/`ScrapingError` exceptions and logging.
- Google's cookie consent page (EU, UK, Switzerland) is answered automatically.
- `ExploreUnavailableError` (not retried) when Google redirects the classic Explore page to the new,
  sign-in-only Explore page or shows its sign-in prompt.
- `user_data_dir` / `--profile` keep a persistent browser profile (and Google sign-in) between runs;
  `login()` / `--login` open a window to sign in once.
- Unit tests, a browser test against a local mock page, and GitHub Actions CI.
- MIT license.

### Fixed

- The old code no longer ran with Selenium 4.10+ and pandas 2+ (it used `executable_path` and
  `resample(loffset=...)`, both removed upstream). Fixed by the rewrite.
- Keyword lists longer than five sent six keywords per query, which Google rejects.
- Weekly rescaling compared Monday–Sunday sums with Google's Sunday–Saturday weeks.
- `"<1"` values were left as text when the whole range came back daily.
- Scraping looped forever when the export button never appeared; temporary-file deletion could busy-loop.
- A one-day last sub-period was silently dropped.
- Division by zero when a series or the shared keyword was all zeros.
- Keywords with special characters (`&`, `#`, non-ASCII) were not URL-encoded.
