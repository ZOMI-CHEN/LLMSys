"""Independent checks with Python's standard library."""
from math import comb, exp, sqrt
import json
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
report = json.loads(subprocess.check_output(["node", here / "rsi-check.mjs"], text=True))
def expected_max(n, m, p):
    cdf = 0.0
    tail_sum = 0.0
    for k in range(n):
        cdf += comb(n, k) * p**k * (1 - p)**(n - k)
        tail_sum += 1 - cdf**m
    return tail_sum / n


assert abs(expected_max(50, 100, 0.6) - report["selection"]) < 1e-12
assert abs(expected_max(50, 200, 0.6) - report["fixed"]["best"]) < 1e-12
assert abs(sqrt(0.6 * 0.4 / 50) - report["fixed"]["error"]) < 1e-12
weights = [1 / ((1 + exp(-10 * (score - 0.5))) * (children + 1))
           for score, children in [(0.3, 1), (0.5, 1), (0.7, 2), (0.9, 1)]]
assert len(report["probabilities"]) == len(weights)
for weight, probability in zip(weights, report["probabilities"]):
    assert abs(weight / sum(weights) - probability) < 1e-12
tokens = 20 * 8 * 50 * 4096
for model, active in {"dense": 50_416_609_280, "moe": 39_340_422_144}.items():
    assert abs(report["resources"][model] / (2 * active * tokens) - 1) < 1e-15
print(json.dumps(report, indent=2))
