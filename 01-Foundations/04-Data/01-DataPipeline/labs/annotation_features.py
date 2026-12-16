"""Build the numeric lab snapshot from public Data Studio HTML pages 1..7.
Run: python annotation_features.py viewer-page-*.html > annotation-features.js
Requires lxml. No source text, URLs or viewer credentials are exported.
"""
import hashlib
import json
import re
import sys
from urllib.parse import urlparse
from lxml import html

PATTERNS = [
    r"\b(?:learn|lesson|student|teach|school)\w*\b",
    r"\b(?:because|therefore|example|defined|means)\b",
    r"\b(?:study|method|research|evidence|data)\b",
    r"\b(?:price|buy|order|shop|product)\b",
    r"\b(?:subscribe|newsletter|click|sign up)\b",
    r"\b(?:game|team|season|league)\b",
    r"\b(?:history|century|science|species|energy)\b",
    r"[?]", r"\b(?:first|second|step)\b",
]


def read_rows(path):
    for node in html.parse(path).xpath('//*[@data-props]'):
        data = json.loads(node.get('data-props'))
        if "datasetViewerData" in data:
            return data["datasetViewerData"]["sampleData"]["sampleData"]["rows"]
    raise ValueError("dataset viewer rows missing")


if __name__ == "__main__":
    observations = {}
    for path in sys.argv[1:]:
        for row in read_rows(path):
            cells = row["cells"]
            text = cells["text"]["value"][:1000].lower()
            host = urlparse(json.loads(cells["metadata"]["value"])["url"]).hostname.lower()
            host = re.sub(r"^www\.", "", host)
            split = int.from_bytes(hashlib.sha256(host.encode()).digest()[:4],"big") % 3
            bits = sum((1 << i) for i,pattern in enumerate(PATTERNS) if re.search(pattern,text))
            observations[row["rowIdx"]] = [split, int(host.endswith(".com")), bits, cells["score"]["value"]]
    assert set(observations) == set(range(100,800))
    print("const teacherRows = " + json.dumps([observations[i] for i in sorted(observations)],separators=(",",":")) + ";")
    print('if (typeof module !== "undefined") module.exports = teacherRows;')
