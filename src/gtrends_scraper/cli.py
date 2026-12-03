"""Command line interface: ``gtrends-scraper KEYWORD ... --start ... --end ...``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from typing import Any

from . import __version__
from .browser import login
from .exceptions import GoogleTrendsError
from .scraper import GoogleTrendsScraper


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gtrends-scraper",
        description="Download daily Google Trends data and write it as CSV.",
    )
    parser.add_argument("keywords", nargs="*", help="one or more search terms")
    parser.add_argument("-s", "--start", help="first day, YYYY-MM-DD (required)")
    parser.add_argument("-e", "--end", help="last day, YYYY-MM-DD (required)")
    parser.add_argument("-g", "--region", help="geo code such as US or CH-ZH (default: worldwide)")
    parser.add_argument("-c", "--category", type=int, help="numeric category, e.g. 7 for Finance")
    parser.add_argument("-o", "--output", help="output CSV file (default: standard output)")
    parser.add_argument("--sleep", type=float, default=2.0, help="base pause between requests in seconds")
    parser.add_argument("--max-retries", type=int, default=5, help="retries per request")
    parser.add_argument("--show-browser", action="store_true", help="show the browser window")
    parser.add_argument("--channel", help="use an installed browser, e.g. 'chrome' or 'msedge'")
    parser.add_argument(
        "--profile", help="browser profile folder that keeps your Google sign-in between runs"
    )
    parser.add_argument(
        "--login",
        action="store_true",
        help="open a browser window to sign in to Google and save the sign-in in --profile",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="print progress information")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    if args.login:
        if not args.profile:
            parser.error("--login needs --profile FOLDER")
        try:
            login(args.profile, channel=args.channel)
        except GoogleTrendsError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return 0
    if not args.keywords or not args.start or not args.end:
        parser.error("keywords, --start and --end are required")
    options: dict[str, Any] = {}
    if args.channel:
        options["channel"] = args.channel
    if args.profile:
        options["user_data_dir"] = args.profile
    try:
        with GoogleTrendsScraper(
            sleep=args.sleep,
            headless=not args.show_browser,
            max_retries=args.max_retries,
            **options,
        ) as scraper:
            data = scraper.get_trends(
                args.keywords, args.start, args.end, region=args.region, category=args.category
            )
    except (GoogleTrendsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    data.to_csv(args.output if args.output else sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
