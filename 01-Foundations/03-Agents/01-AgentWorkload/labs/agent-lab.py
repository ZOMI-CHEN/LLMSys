"""Offline report-audit trace and paired, seeded Harness simulation (Python 3.10+)."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from math import log
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter_ns
import csv
import json
import re

ROOT = Path(__file__).resolve().parent
SEED = 410
COLORS = ["#255dda", "#0b8f80", "#a75d08", "#8254c8"]
INSTRUCTIONS = "Audit total and active parameters. Accept only matching version and provenance."
READ_SCHEMA = {
    "type": "function", "name": "read_page", "strict": True,
    "description": "Read a page from a versioned report.",
    "parameters": {
        "type": "object", "additionalProperties": False,
        "properties": {"report": {"type": "string"}, "page": {"type": "integer", "minimum": 1}},
        "required": ["report", "page"],
    },
}
SEARCH_SCHEMA = {
    "type": "function", "name": "search_report", "strict": True,
    "description": "Find a versioned supplement to a report.",
    "parameters": {
        "type": "object", "additionalProperties": False,
        "properties": {"report": {"type": "string"}, "version": {"type": "string"}},
        "required": ["report", "version"],
    },
}
SCHEMAS = {item["name"]: item for item in (READ_SCHEMA, SEARCH_SCHEMA)}
TASK = {"role": "user", "content": "Audit Report B v2 active parameters, page 12."}
EVIDENCE = {
    "version": "v2", "field": "active_parameters", "value": 40, "unit": "B",
    "source": "fixture:report-b-v2/supplement#p3",
}

TRAIN = {
    "mirror": ("mirror offline", "mirror copy", "archive identical", "snapshot checksum"),
    "appendix": ("appendix supplement", "annex tables", "appendix revision", "supporting supplement"),
    "errata": ("errata corrected", "correction release", "amendment revision", "patch correction"),
}
OBSERVATIONS = [
    ("mirror", "mirror unavailable"), ("mirror", "archive copy"),
    ("mirror", "snapshot missing"), ("mirror", "supplement scanned copy"),
    ("appendix", "appendix table"), ("appendix", "annex evidence"),
    ("appendix", "supporting dataset"), ("appendix", "archive companion annex"),
    ("errata", "errata notice"), ("errata", "correction memo"),
    ("errata", "patch release"), ("errata", "appendix withdrawn amendment"),
]


def words(text):
    return re.findall(r"[a-z]+|\d+|[^\w\s]", text.lower())


class TextPolicy:
    """Multinomial Naive Bayes over synthetic tool-observation text."""

    def __init__(self, richer):
        self.label = "NB-expanded" if richer else "NB-small"
        examples = {label: phrases if richer else phrases[:2] for label, phrases in TRAIN.items()}
        self.counts = {label: Counter(words(" ".join(data))) for label, data in examples.items()}
        self.vocab = set().union(*(set(count) for count in self.counts.values()))

    def rank(self, observation):
        tokens = [word for word in words(observation) if word in self.vocab]
        def score(label):
            count = self.counts[label]
            denominator = count.total() + len(self.vocab)
            return sum(log((count[word] + 1) / denominator) for word in tokens)
        return sorted(TRAIN, key=score, reverse=True)


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def units(obj):
    """Teaching lexical count, independent of every provider tokenizer."""
    return words(canonical(obj))


def run_trace():
    events, records = [], []
    origin = perf_counter_ns()

    def timed(name, kind, fn):
        start = perf_counter_ns() - origin
        result = fn()
        end = perf_counter_ns() - origin
        events.append({"name": name, "kind": kind, "start_ns": start, "end_ns": end})
        return result

    def dispatch(name, args):
        spec = SCHEMAS[name]["parameters"]
        if args.keys() != set(spec["required"]):
            raise ValueError("arguments do not match the registered schema")
        if args["report"] != "report-b":
            raise PermissionError("report outside the fixture")
        if name == "read_page":
            if type(args["page"]) is not int or args["page"] < 1:
                raise ValueError("invalid page")
            return {"status": "PAGE_MISSING", "page": args["page"]}
        if args["version"] != "v2":
            raise ValueError("version outside the fixture")
        return {"status": "OK", "evidence": EVIDENCE.copy()}

    def fixture_policy(history):
        outputs = [json.loads(item["output"]) for item in history
                   if item["type"] == "function_call_output"]
        if not outputs:
            return {"type": "function_call", "call_id": "call_1", "name": "read_page",
                    "arguments": canonical({"report": "report-b", "page": 12})}
        if outputs[-1]["status"] == "PAGE_MISSING":
            return {"type": "function_call", "call_id": "call_2", "name": "search_report",
                    "arguments": canonical({"report": "report-b", "version": "v2"})}
        return {"type": "answer", "evidence": outputs[-1]["evidence"]}

    previous = []
    history = [dict(TASK, type="message")]
    for i in range(1, 4):
        payload = timed("Assemble context", "harness", lambda: dict(
            instructions=INSTRUCTIONS, tools=list(SCHEMAS.values()), input=history.copy()))
        # Canonical request units count JSON syntax. Prefix is measured over
        # instruction, schema and item units, avoiding JSON closing delimiters.
        current = units(payload["instructions"]) + units(payload["tools"])
        current += [token for item in payload["input"] for token in units(item)]
        lcp = next((j for j, (a, b) in enumerate(zip(previous, current)) if a != b),
                   min(len(previous), len(current)))
        action = timed("Fixture decision", "policy", lambda: fixture_policy(payload["input"]))
        item = {"round": i, "request": payload, "action": action,
                "input_lexical_units": len(current), "output_lexical_units": len(units(action)),
                "reusable_prefix_units": lcp, "provider_cached_tokens": None}
        records.append(item)
        previous = current
        if action["type"] == "answer":
            accepted = timed("Independent check", "verify", lambda: action["evidence"] == EVIDENCE)
            assert accepted
            break
        output = timed(action["name"], "tool", lambda: dispatch(action["name"], json.loads(action["arguments"])))
        receipt = {"type": "function_call_output", "call_id": action["call_id"],
                   "output": canonical(output)}
        item["receipt"] = receipt
        history.extend((action, receipt))
    assert [record["action"]["type"] for record in records] == ["function_call", "function_call", "answer"]
    assert [record["reusable_prefix_units"] for record in records] == [
        0, records[0]["input_lexical_units"], records[1]["input_lexical_units"]]
    assert all(a["end_ns"] <= b["start_ns"] for a, b in zip(events, events[1:]))
    return {"source": "local fixture, measured process clock", "rounds": records, "events": events}


@dataclass(frozen=True)
class Budget:
    axis: str
    value: int
    calls: int
    tokens: int
    tools: int


BUDGETS = (
    [Budget("calls", x, x, 20000, 20) for x in (3, 5, 8, 12, 16)]
    + [Budget("tokens", x, 20, x, 20) for x in (1000, 2500, 5000, 10000)]
    + [Budget("tools", x, 20, 20000, x) for x in (2, 4, 8, 12)]
)
TASK_CLASSES = {"simple": 1, "medium": 2, "long": 4}
PROFILES = {label: TextPolicy(richer) for label, richer in (("NB-small", False), ("NB-expanded", True))}
STANDARD_ROUNDS = 240


def cases(seed, count):
    rng = Random(seed)
    for name, fields in TASK_CLASSES.items():
        for _ in range(count):
            rows = []
            for field in range(fields):
                route, text = rng.choice(OBSERVATIONS)
                if rng.random() < .32:
                    text = "missing evidence"
                rows.append((route, text, rng.random() < {"simple": .08, "medium": .18, "long": .30}[name]))
            yield name, rows


@dataclass(frozen=True)
class Controls:
    compact: bool = False
    remember: bool = False
    plan: bool = False
    verify: bool = False
    recover: bool = False


CONTROLS = {
    "A": Controls(),
    "B": Controls(True, True),
    "C": Controls(True, True, True),
    "D": Controls(True, True, True, True, True),
}


def simulate(policy, group, rows, budget, events=None, controls=None):
    controls = controls or CONTROLS[group]
    calls = tools = tokens = cost = elapsed = history = 0
    verified = 0
    stopped = False

    def spend(stage, input_size=0, output_size=0, tool_ms=0):
        nonlocal calls, tools, tokens, cost, elapsed, stopped
        model = int(input_size > 0)
        tool = int(tool_ms > 0)
        next_tokens = input_size + output_size
        exhausted = next((label for label, used, limit in (
            ("模型调用", calls + model, budget.calls),
            ("工具调用", tools + tool, budget.tools),
            ("词法单位", tokens + next_tokens, budget.tokens),
        ) if used > limit), None)
        if events is not None:
            events.append({"stage": stage, "kind": "blocked" if exhausted else ("model" if model else "tool"),
                           "reason": exhausted})
        if exhausted:
            stopped = True
            return False
        calls += model
        tools += tool
        tokens += next_tokens
        cost += input_size + 3 * output_size + 250 * tool
        elapsed += (30 * model + .07 * input_size + 1.2 * output_size + tool_ms)
        return True

    if controls.plan and not spend("生成计划", 450 + 40 * len(rows), 70):
        return False, calls, tools, tokens, cost, elapsed, stopped
    for field, (correct, observation, stale) in enumerate(rows, 1):
        routes = policy.rank(observation)
        if controls.plan and observation == "missing evidence":
            # Explicit planner registers a deterministic fallback order.
            routes = ["appendix", "mirror", "errata"]
        attempts = routes if controls.remember else routes[:1]
        adopted = False
        for route in attempts:
            source = {"mirror": "镜像", "appendix": "附件", "errata": "勘误"}[route]
            context = 360 + (min(history, 550) if controls.compact else history)
            if not spend(f"字段 {field} · 选择{source}", context, 28) or not spend(f"字段 {field} · 读取{source}", tool_ms={"mirror": 70, "appendix": 110, "errata": 140}[route]):
                break
            history += 165
            if route != correct:
                continue
            if stale:
                if not controls.recover:
                    break
                if not spend(f"字段 {field} · 过期证据恢复", 320 + (min(history, 550) if controls.compact else history), 24) or not spend(f"字段 {field} · 重新取证", tool_ms=150):
                    break
                history += 100
            if controls.verify and not spend(f"字段 {field} · 独立核验", 300 + (min(history, 550) if controls.compact else history), 20):
                break
            adopted = True
            verified += 1
            break
        if not adopted:
            if events is not None and not stopped:
                events.append({"stage": f"字段 {field} · 未取得合格证据", "kind": "blocked", "reason": None})
            break
    if verified == len(rows):
        spend("提交核验结果", 300 + min(history, 550) if controls.compact else 300 + history, 45)
    return verified == len(rows) and not stopped, calls, tools, tokens, cost, elapsed, stopped


def cost_per_success(costs, successes):
    count = sum(successes)
    return sum(costs) / count if count else None


def aggregate():
    datasets = {name: [] for name in TASK_CLASSES}
    for name, rows in cases(SEED, STANDARD_ROUNDS):
        datasets[name].append(rows)
    for name, dataset in datasets.items():
        for label, policy in PROFILES.items():
            for group in "ABCD":
                for budget in BUDGETS:
                    metrics = list(zip(*(simulate(policy, group, rows, budget) for rows in dataset)))
                    values = [fmean(col) for col in metrics]
                    yield dict(zip(
                        ("task", "policy", "harness", "axis", "budget", "success_rate", "model_calls",
                         "tool_calls", "lexical_units", "cost_units", "elapsed_ms", "budget_stop_rate",
                         "cost_per_success"),
                        (name, label, group, budget.axis, budget.value, *values, cost_per_success(metrics[4], metrics[0])),
                    ))


def cache_bytes(length, model):
    if model == "Dense GDN/GQA":
        return 16 * 2 * 4 * 256 * 2 * length + 48 * (64 * 128 * 128 * 4 + 12288 * 4 * 2)
    if model == "MoE DSA":
        return (48 * 576 + 12 * 128) * 2 * length
    if model == "MoE DSA · 48 indexes":
        return (48 * 576 + 48 * 128) * 2 * length
    raise ValueError(model)


def ffn_per_token(model, top_k=16):
    if model == "Dense":
        return 2 * 64 * 3 * 6144 * 30720
    if model == "MoE" and 1 <= top_k <= 256:
        return 2 * 48 * (top_k + 1) * 3 * 6144 * 2176
    raise ValueError((model, top_k))


def verify():
    assert cost_per_success([4, 6], [True, False]) == 10
    assert cost_per_success([4, 6], [False, False]) is None
    assert cache_bytes(32768, "Dense GDN/GQA") / 2**30 == 2.19189453125
    assert cache_bytes(32768, "MoE DSA") / 2**30 == 1.78125
    assert cache_bytes(32768, "MoE DSA · 48 indexes") > cache_bytes(32768, "MoE DSA")
    assert ffn_per_token("MoE") / ffn_per_token("Dense") == .903125
    policy = PROFILES["NB-expanded"]
    assert simulate(policy, "D", [("appendix", "appendix table", True)], Budget("test", 1, 1, 20000, 20))[0] is False
    assert simulate(policy, "D", [("appendix", "appendix table", True)], Budget("test", 12, 12, 20000, 20))[0] is True
    for _, rows in cases(SEED, 12):
        for group in "ABCD":
            for budget in BUDGETS:
                _, calls, tools, tokens, *_ = simulate(policy, group, rows, budget)
                assert calls <= budget.calls and tools <= budget.tools and tokens <= budget.tokens


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    verify()
    trace = run_trace()
    (output / "agent-report-trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n")
    rows = list(aggregate())
    with (output / "agent-budget-sweep.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    examples = {
        "simple": [("appendix", "appendix table", True)],
        "medium": [("appendix", "appendix table", True), ("mirror", "mirror unavailable", False)],
        "long": [("appendix", "appendix table", True), ("mirror", "mirror unavailable", False),
                 ("errata", "errata notice", True), ("appendix", "annex evidence", False)],
    }
    paths = {}
    for task, fields in examples.items():
        for label, policy in PROFILES.items():
            for group in "ABCD":
                for budget in BUDGETS:
                    events = []
                    result = simulate(policy, group, fields, budget, events)
                    key = f"{task}/{label}/{group}/{budget.axis}/{budget.value}"
                    paths[key] = {"accepted": result[0], "events": events}
    # Paired leave-one-out experiment at a fixed operating point.
    medium = [rows for name, rows in cases(SEED, STANDARD_ROUNDS) if name == "medium"]
    budget = next(b for b in BUDGETS if b.axis == "calls" and b.value == 12)
    ablations = []
    for omitted in ("none", *Controls.__dataclass_fields__):
        config = Controls(**{name: name != omitted for name in Controls.__dataclass_fields__})
        metrics = list(zip(*(simulate(PROFILES["NB-expanded"], "D", fields, budget,
                                     controls=config) for fields in medium)))
        ablations.append(dict(omitted=omitted, success=fmean(metrics[0]), cost=fmean(metrics[4]),
                              cost_per_success=cost_per_success(metrics[4], metrics[0])))
    with (output / "agent-ablation.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(ablations[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(ablations)

    data = {
        "rows": rows, "paths": paths, "spans": trace["events"],
        "dense": {"kvBytes": cache_bytes(1, "Dense GDN/GQA") - cache_bytes(0, "Dense GDN/GQA"),
                  "fixedBytes": cache_bytes(0, "Dense GDN/GQA"), "ffn": ffn_per_token("Dense")},
        "moe": {"kvBytes": 48 * 576 * 2, "indexBytes": 128 * 2,
                "expertFfn": ffn_per_token("MoE", 1) // 2},
    }
    (output / "agent-lab-data.js").write_text("window.agentLabData = " + canonical(data) + ";\n")
    print(f"{len(rows)} aggregate rows; {len(trace['events'])} measured spans; {3*STANDARD_ROUNDS} paired tasks.")
    for r in trace["rounds"]:
        print(r["round"], r["input_lexical_units"], r["output_lexical_units"], r["reusable_prefix_units"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    main(parser.parse_args().output)
