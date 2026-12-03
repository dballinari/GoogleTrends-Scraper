"""Download daily Google Trends data for two keywords and save it as CSV.

Run once before: pip install gtrends-scraper && playwright install chromium
"""

import logging

from gtrends_scraper import GoogleTrendsScraper

logging.basicConfig(level=logging.INFO)

with GoogleTrendsScraper(sleep=5) as scraper:
    data = scraper.get_trends(["bitcoin", "ethereum"], "2021-01-01", "2022-06-30", region="US")

print(data.describe())
data.to_csv("bitcoin_ethereum_US.csv")
