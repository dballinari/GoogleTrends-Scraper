"""Print a readable summary of the debug snapshots saved by a failed live test."""

import re
import sys
from pathlib import Path

for path in sorted(Path(sys.argv[1]).glob("*.html"))[-1:]:
    html = path.read_text(encoding="utf-8", errors="replace")
    print(f"===== {path.name} ({len(html)} bytes)")
    title = re.search(r"<title[^>]*>(.*?)</title>", html, re.S)
    print("title:", title.group(1).strip() if title else None)
    print("widget tags:", sorted(set(re.findall(r"<widget[^>]*>", html)))[:20])
    hints = re.findall(r"<[^>]*(?:export|download|csv)[^>]*>", html, re.I)
    print("export/download/csv elements:")
    for tag in hints[:40]:
        print("   ", tag[:300])
    links = sorted(set(re.findall(r'href="([^"]*explore[^"]*)"', html)))
    print("explore links:", links[:20])
    text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", html, flags=re.S)
    links = sorted(set(re.findall(r'href="([^"]*explore[^"]*)"', html)))
    print("explore links:", links[:20])
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text))
    print("visible text:", text[:3000])
