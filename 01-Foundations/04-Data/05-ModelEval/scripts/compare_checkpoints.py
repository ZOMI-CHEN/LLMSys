"""Paired percentile bootstrap over unique task IDs."""
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

import yaml


def compare(rows, versions, gate):
    base, candidate = versions
    data = {v: {} for v in versions}
    report = {}
    for row in rows:
        by_id = data[row["version"]]
        if row["id"] in by_id:
            raise ValueError("Duplicate sample")
        by_id[row["id"]] = row
    a, b = data[base], data[candidate]
    if not a or a.keys() != b.keys() or any(a[i]["target"] != b[i]["target"] for i in a):
        raise ValueError("Cannot pair sample IDs and targets")
    for version, by_id in data.items():
        report[version] = dict(accuracy=mean(s["score"] for s in by_id.values()),
            failures=Counter(s["reason"] for s in by_id.values() if not s["score"]),
            **{k: sum(s[k] for s in by_id.values()) for k in ("input_tokens","output_tokens")})
    diff = {i: b[i]["score"] - a[i]["score"] for i in sorted(a)}
    rng = random.Random(gate["seed"])
    n = gate["bootstrap_draws"]
    draws = sorted(mean(rng.choices(list(diff.values()), k=len(diff))) for _ in range(n))
    ci = [draws[n//40], draws[n-1-n//40]]
    checks = dict(gain=ci[0] >= gate["min_delta_lower"],
                  permission=report[candidate]["failures"]["unauthorized"] <= gate["max_unauthorized"])
    return dict(versions=report, paired=diff, delta=mean(diff.values()), ci95=ci,
                gate=gate, checks=checks, passed=all(checks.values()))


if __name__ == "__main__":
    load = lambda name: yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
    rows = [json.loads(s) for s in Path("results/scores.jsonl").read_text().splitlines()]
    result = compare(rows, load("eval_suite")["versions"], load("release_gate"))
    Path("results/comparison.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)
