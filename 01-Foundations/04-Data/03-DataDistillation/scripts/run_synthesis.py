"""Build the chapter's deterministic GPU-assistant teaching dataset (standard library)."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

SECTION = Path(__file__).resolve().parents[1]
CONFIG = json.loads((SECTION / "configs/synthesis.json").read_text())


def sectors(base, stride, lanes=32, word=4, sector=32):
    """Reference solver, independent of the interval-merging teacher."""
    touched = set()
    for lane in range(lanes):
        start = base + lane * stride * word
        touched.update(range(start // sector, (start + word - 1) // sector + 1))
    return len(touched)


def predict(rule, params):
    base, stride, lanes, word, sector = (params[k] for k in
        ("base", "stride", "lanes", "word", "sector"))
    if rule == "packed":
        return (lanes * word + sector - 1) // sector
    if rule == "aligned-span":
        base = 0
    last_byte = base + (lanes - 1) * stride * word + word - 1
    if rule in ("aligned-span", "span"):
        return last_byte // sector - base // sector + 1
    if rule != "merge":
        raise ValueError(rule)
    # Sorted per-lane sector intervals: add only the previously uncovered suffix.
    count, previous = 0, -1
    for lane in range(lanes):
        start = base + lane * stride * word
        left, right = start // sector, (start + word - 1) // sector
        count += max(0, right - max(previous + 1, left) + 1)
        previous = right
    return count


def tasks(bases, strides, split, generation_round):
    for base, stride in product(bases, strides):
        params = dict(base=base, stride=stride, lanes=CONFIG["lanes"],
                      word=CONFIG["word_bytes"], sector=CONFIG["sectors_bytes"])
        yield dict(task_id=f"gpu-b{base}-s{stride}", parent_task_id=f"layout-s{stride}",
                   domain="gpu_programming", capability="memory_coalescing",
                   difficulty="offset" if base % params["sector"] else "aligned",
                   instruction=(f"单次 warp 读取：{params['lanes']} 个线程，每线程读取 "
                                f"{params['word']} 字节，首地址 {base}，元素步长 {stride}，"
                                f"扇区 {params['sector']} 字节。共访问几个不同扇区？"),
                   parameters=params, dataset_split=split, generation_round=generation_round)


def candidates(task, rules):
    params = task["parameters"]
    expected = sectors(**params)
    for i, rule in enumerate(rules):
        answer = predict(rule, params)
        identity = "merge-teacher" if rule == "merge" else "span-teacher"
        yield dict(**task, teacher=dict(model=identity, checkpoint="rules-v1", candidate_id=i),
                   rule=rule, response=f"用 {rule} 计算得到 {answer} 个扇区。",
                   verification=dict(expected=expected, observed=answer, passed=answer == expected,
                                     verifier_version=CONFIG["version"]))


def generate(items, rules, gate, stop_on_pass=False):
    attempts, kept = [], []
    for task in items:
        batch = []
        for record in candidates(task, rules):
            batch.append(record)
            if stop_on_pass and record["verification"]["passed"]:
                break
        attempts.extend(batch)
        eligible = [r for r in batch if not gate or r["verification"]["passed"]]
        if eligible:
            kept.append(eligible[0])  # One released record per task for every comparison.
    return attempts, kept


RULES = ["packed", "aligned-span", "span", "merge"]


def fit(records):
    # Finite hypothesis class; tie-break on simpler rule. Fit observed teacher labels.
    return min(RULES, key=lambda rule: sum(
        predict(rule, r["parameters"]) != r["verification"]["observed"] for r in records))


def evaluate(model, items):
    return [t for t in items if predict(model, t["parameters"]) != sectors(**t["parameters"])]


class WarpEnvironment:
    """Reset creates one isolated episode; the verifier never enters the observation."""
    def reset(self, episode):
        if episode["environment_id"] != CONFIG["version"]:
            raise ValueError("incompatible environment version")
        self.params = episode["initial_state"].copy()
        self.calls = 0
        self.done = False
        return episode["prompt"]

    def tool(self, name, arguments):
        if self.done or self.calls or name != "count_intervals" or arguments != self.params:
            raise ValueError("invalid tool call for this episode")
        self.calls += 1
        return predict("merge", arguments)

    def submit(self, answer):
        if self.done:
            raise ValueError("episode already finished")
        self.done = True
        return int(answer == sectors(**self.params))


def make_episode(task):
    schema = {"type": "function", "function": {"name": "count_intervals",
              "description": "合并各线程触及的扇区区间并计数",
              "parameters": {"type": "object", "properties": {k: {"type": "integer"} for k in task["parameters"]},
                             "required": list(task["parameters"]), "additionalProperties": False}}}
    return dict(task_id=task["task_id"], prompt=task["instruction"], initial_state=task["parameters"],
                environment_id=CONFIG["version"], verifier="sectors", max_tool_calls=1, tools=[schema])


def rollout(episode):
    env = WarpEnvironment()
    prompt = env.reset(episode)
    arguments = episode["initial_state"].copy()
    messages = [{"role": "user", "content": prompt},
                {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                 "function": {"name": "count_intervals",
                              "arguments": json.dumps(arguments, sort_keys=True)}}]}]
    value = env.tool("count_intervals", arguments)
    messages.extend([{"role": "tool", "tool_call_id": "c1", "content": str(value)},
                     {"role": "assistant", "content": f"共访问 {value} 个扇区。"}])
    return dict(task_id=episode["task_id"], environment_id=episode["environment_id"], tools=episode["tools"],
                messages=messages, reward=env.submit(value))


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    train = list(tasks(CONFIG["train_bases"], CONFIG["strides"], "train", 1))
    diag = list(tasks(CONFIG["diagnostic_bases"], CONFIG["strides"], "diagnostic", 1))
    release = list(tasks(CONFIG["release_bases"], CONFIG["strides"], "release", 1))
    # Compare policies on the same production workload, including offset and sparse tasks.
    work = train + list(tasks(CONFIG["target_bases"], CONFIG["strides"], "train", 2))
    rows = []
    for name, rules, gate, early in [
        ("A", RULES[:1], False, False), ("B", RULES[:3], False, False),
        ("C", RULES[:3], True, False), ("D", RULES, True, True)
    ]:
        attempts, kept = generate(work, rules, gate, early)
        correct = [r for r in kept if r["verification"]["passed"]]
        covered = {r["task_id"] for r in attempts if r["verification"]["passed"]}
        rows.append(dict(policy=name,tasks=len(work),calls=len(attempts),oracle_covered=len(covered),
                         exported=len(kept),exported_correct=len(correct),
                         calls_per_correct=round(len(attempts)/len(correct),3)))
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)

    # Round one uses ordinary strides; expose students to offset/sparse examples via diagnostics.
    _, history = generate([t for t in train if t["parameters"]["stride"] <= 8], RULES, True, True)
    before = fit(history)
    failures = evaluate(before, diag)
    for task in failures:
        params = task["parameters"]
        observed, expected = predict(before, params), sectors(**params)
        task["failure"] = dict(student=before, observed=observed, expected=expected,
                               kind="counted_gaps" if observed > expected else "missed_boundary")
    gaps = sorted({t["parameters"]["stride"] for t in failures})
    next_tasks = list(tasks(CONFIG["target_bases"], gaps, "train", 2))
    attempts, addition = generate(next_tasks, RULES, True, True)
    ids = lambda records: {r["task_id"] for r in records}
    assert not (ids(history + addition) & ids(diag + release) or ids(diag) & ids(release))
    assert len(ids(history + addition)) == len(history + addition)
    after = fit(history + addition)
    old_eval = list(tasks(CONFIG["historical_bases"], [1, 2, 4, 8], "historical", 1))
    assert not ids(old_eval) & ids(history + addition + diag + release)
    regressions = ids(evaluate(after, old_eval)) - ids(evaluate(before, old_eval))
    promote = len(evaluate(after, release)) < len(evaluate(before, release)) and not regressions
    report = dict(model_class="four fixed counting rules", before=before, after=after,
                  diagnostic_errors=len(failures), diagnostic_tasks=len(diag), targeted_strides=gaps,
                  old_train=len(history), new_verified=len(addition), release_tasks=len(release),
                  before_errors=len(evaluate(before,release)), after_errors=len(evaluate(after,release)),
                  historical_tasks=len(old_eval), old_regressions=len(regressions),
                  selected=after if promote else before, rollback=before, dataset_version="warp-r2")
    write_rows(out / "sample_tasks.jsonl", next_tasks)
    write_rows(out / "candidates.jsonl", attempts)
    write_rows(out / "verified.jsonl", history + addition)
    write_rows(out / "diagnostic_failures.jsonl", failures)
    episodes = [make_episode(t) for t in next_tasks]
    traces = [rollout(episode) for episode in episodes]
    write_rows(out / "sample_trajectories.jsonl", traces)
    write_rows(out / "sft.jsonl", ({"tools":r["tools"],"messages":r["messages"]} for r in traces if r["reward"]))
    logs = [dict(workload_id="gpu.tool_choice", client_id="teaching", trace_id=t["task_id"],
                 request=dict(messages=t["messages"][:1], tools=t["tools"]),
                 response=dict(choices=[dict(message=t["messages"][1])]), reward=t["reward"])
            for t in traces]
    write_rows(out / "node_logs.jsonl", logs)
    write_rows(out / "node_sft.jsonl", (dict(tools=r["request"]["tools"],
               messages=r["request"]["messages"] + [r["response"]["choices"][0]["message"]])
               for r in logs if r["reward"]))
    write_rows(out / "rl_tasks.jsonl", episodes)
    (out / "rounds.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=SECTION / "experiments")
    run(parser.parse_args().out)
