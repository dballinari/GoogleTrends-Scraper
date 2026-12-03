import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("GTRENDS_LIVE") == "1":
        return
    skip = pytest.mark.skip(reason="live test: set GTRENDS_LIVE=1 to run against trends.google.com")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
