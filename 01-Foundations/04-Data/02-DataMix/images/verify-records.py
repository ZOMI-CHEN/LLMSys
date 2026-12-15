"""Verify complete upstream rows against public-records.json, without executing any sample.
Usage: python verify-records.py [--dapo-parquet /path/to/dapo-math-17k.parquet]
Requires network access and pyarrow. Downloaded Parquet is held in a temporary directory.
"""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import urlopen, urlretrieve

import pyarrow.parquet as pq


def viewer_row(spec):
    query = urlencode(dict(dataset=spec["dataset"], config=spec["config"], split=spec["split"],
                           revision=spec["revision"], offset=spec["row_index"], length=1))
    with urlopen("https://datasets-server.huggingface.co/rows?" + query, timeout=90) as stream:
        if stream.headers.get("x-revision") != spec["revision"]:
            raise ValueError("Viewer revision differs; use the pinned dataset snapshot.")
        row = json.load(stream)["rows"][0]
    assert row["row_idx"] == spec["row_index"] and not row["truncated_cells"]
    return row["row"]


def verify(key, row, spec):
    data = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert hashlib.sha256(data.encode()).hexdigest() == spec["row_sha256"], key
    if key == "reasoning":
        eligible = [n for n in range(100,1000) if n % 3 == 0]
        def increasing(n):
            a,b,c = str(n)
            return a < b < c
        assert Fraction(sum(not increasing(n) for n in eligible), 900) == Fraction(3, 10)
        assert r"\boxed{\dfrac{3}{10}}" in row["conversations"][1]["value"]
    elif key == "dapo":
        assert row["reward_model"]["ground_truth"] == "34"
    print(key, spec["revision"][:8], spec["row_index"], "OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dapo-parquet", type=Path)
    args = parser.parse_args()
    records = json.loads(Path(__file__).with_name("public-records.json").read_text())
    with TemporaryDirectory() as temp:
        for key, spec in records.items():
            if key == "tokenizer":
                continue
            if key == "dapo":
                parquet = args.dapo_parquet or Path(temp) / "dapo-math-17k.parquet"
                if not args.dapo_parquet:
                    url = f"https://huggingface.co/datasets/{spec['dataset']}/resolve/{spec['revision']}/data/{parquet.name}"
                    urlretrieve(url, parquet)
                row = next(pq.ParquetFile(parquet).iter_batches(batch_size=1)).to_pylist()[0]
            else:
                row = viewer_row(spec)
            verify(key, row, spec)


if __name__ == "__main__":
    main()
