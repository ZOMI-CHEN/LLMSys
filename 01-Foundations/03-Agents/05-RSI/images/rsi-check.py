"""Independent checks with Python's standard library."""
from math import comb
import json
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
report = json.loads(subprocess.check_output(["node", here / "rsi-check.mjs"], text=True))
n, m, p = 50, 100, 0.6
cdf = 0.0
tail_sum = 0.0
for k in range(n):
    cdf += comb(n, k) * p**k * (1 - p)**(n - k)
    tail_sum += 1 - cdf**m
assert abs(tail_sum / n - report["selection"]) < 1e-12
tokens = 20 * 8 * 50 * 4096
for model, active in {"dense": 50_416_609_280, "moe": 39_340_422_144}.items():
    assert abs(report["resources"][model] / (2 * active * tokens) - 1) < 1e-15
print(json.dumps(report, indent=2))
