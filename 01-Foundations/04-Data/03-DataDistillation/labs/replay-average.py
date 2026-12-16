"""Reproduce a fixed teaching trajectory with Python 3; print one JSONL record."""
import json
from statistics import mean


def verify(function):
    cases = [[2, 3, 4], [-1, 1], [3]]
    return [{"input": xs, "expected": mean(xs), "observed": function(xs)}
            for xs in cases]


def average(values):
    return sum(values) / len(values)


def mutant(values):
    return sum(values) * len(values)


baseline = verify(average)
failure = verify(mutant)
assert all(row["observed"] == row["expected"] for row in baseline)
assert failure[0]["observed"] == 27 and failure[0]["expected"] == 3
trajectory = {
    "task": "修复非空整数列表的算术平均值",
    "environment": "average-v1", "policy": "scripted-demonstration",
    "steps": [
        {"action": "read", "observation": "return sum(values) * len(values)"},
        {"action": "test", "observation": failure},
        {"action": "replace_mul_with_div", "observation": "return sum(values) / len(values)"},
        {"action": "test", "observation": baseline},
    ],
    "reward": int(all(row["observed"] == row["expected"] for row in baseline)),
}
print(json.dumps(trajectory, ensure_ascii=False))
