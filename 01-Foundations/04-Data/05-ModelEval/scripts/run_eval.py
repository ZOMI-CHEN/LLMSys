"""Offline Inspect AI replay. Run in the chapter directory."""
import hashlib
import json
import re
import time
from pathlib import Path

import yaml
from inspect_ai import Task, eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput
from inspect_ai.solver import solver
from scorers import refund


def index(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    by_id = {row["id"]: row for row in rows}
    if not rows or len(rows) != len(by_id):
        raise ValueError(f"Empty or duplicate IDs in {path}")
    return by_id


def tokens(text):
    # Explicit lexical tokenizer for this ASCII fixture, no API/billing estimates.
    return len(re.findall(r"\w+|[^\s\w]", text))


@solver
def replay(version, predictions):
    async def solve(state, generate):
        answer = predictions[state.sample_id][version]
        state.output = ModelOutput.from_content(model=version, content=answer)
        return state
    return solve


def main():
    config = yaml.safe_load(Path("configs/eval_suite.yaml").read_text())
    samples, predictions = [index(config[k]) for k in ("dataset", "predictions")]
    if samples.keys() != predictions.keys():
        raise ValueError("Incomplete pairing")
    dataset = MemoryDataset([Sample(**row) for row in samples.values()])
    results = Path("results")
    results.mkdir(exist_ok=True)
    scores, elapsed = [], {}
    for version in config["versions"]:
        task = Task(dataset=dataset, solver=replay(version, predictions), scorer=refund(),
                    name=f"refund_{version}")
        start = time.perf_counter()
        log, = eval(task, model="mockllm/model", display="none", log_dir=".inspect/55")
        elapsed[version] = round(time.perf_counter() - start, 6)
        if log.status != "success" or len(log.samples or []) != len(samples):
            raise RuntimeError(log.error or "Missing samples")
        for row in log.samples:
            score = row.scores["refund"]
            scores.append(dict(version=version, id=row.id, target=row.target,
                               raw=row.output.completion, score=score.value,
                               reason=score.explanation, input_tokens=tokens(row.input),
                               output_tokens=tokens(row.output.completion),
                               seconds=row.total_time))
    hashes = {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
              (config["dataset"], config["predictions"], "configs/eval_suite.yaml",
               "scripts/scorers.py", "scripts/run_eval.py")}
    (results / "scores.jsonl").write_text("".join(json.dumps(s)+"\n" for s in scores))
    (results / "run.json").write_text(json.dumps(dict(protocol=config["protocol"],
        seconds=elapsed, sha256=hashes), indent=2)+"\n")


if __name__ == "__main__":
    main()
