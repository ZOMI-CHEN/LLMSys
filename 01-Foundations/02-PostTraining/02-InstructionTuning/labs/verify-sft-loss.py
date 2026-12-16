#!/usr/bin/env python3
"""Check causal label alignment and local SFT/DFT gradients with Python 3."""
from math import exp, isclose, log


def log_softmax(row):
    peak = max(row)
    normalizer = log(sum(exp(z - peak) for z in row))
    return [z - peak - normalizer for z in row]


def check_logit_gradient(row, target):
    log_p = log_softmax(row)
    p = exp(log_p[target])
    step = 1e-5
    for weight in (1.0, 0.5, p):
        for j, z in enumerate(row):
            lower = row.copy()
            upper = row.copy()
            lower[j] = z - step
            upper[j] = z + step
            # Keep the DFT probability fixed across the finite difference.
            difference = -weight * (log_softmax(upper)[target] - log_softmax(lower)[target])
            numeric = difference / (2 * step)
            expected = weight * (exp(log_p[j]) - (j == target))
            assert isclose(numeric, expected, rel_tol=1e-7, abs_tol=1e-9)


roles = ("BOS", "System", "User", "Call", "Tool", "Answer", "EOT", "PAD")
ids = list(range(len(roles)))
mask = [role in ("Call", "Answer", "EOT") for role in roles]
targets = [(t - 1, ids[t]) for t in range(1, len(ids)) if mask[t]]
assert [(roles[prev], roles[token]) for prev, token in targets] == [
    ("User", "Call"), ("Tool", "Answer"), ("Answer", "EOT")
]

# One row per input position, each predicting the following target.
logits = [[(j - prev) / 8 for j in ids] for prev in ids]
log_probs = [log_softmax(logits[prev])[token] for prev, token in targets]
nll = -sum(log_probs) / len(targets)
dft = -sum(exp(log_p) * log_p for log_p in log_probs) / len(targets)
assert 0 < dft < nll
for prev, token in targets:
    check_logit_gradient(logits[prev], token)
print(f"targets={len(targets)}, SFT={nll:.6f}, DFT={dft:.6f}, finite differences passed")

# Toy attention: the observation has no direct loss, but affects the answer.
def observation_gradient(attention):
    h = 1e-5
    def answer_loss(value):
        return -log_softmax([attention * value, 0.0])[0]
    return (answer_loss(h) - answer_loss(-h)) / (2*h)


assert isclose(observation_gradient(.5), -.25, abs_tol=1e-9)
assert observation_gradient(0) == 0
assert (200 * 2 + 800 * 1) / 1000 == 1.2
assert 20 * 2.5 == 80 * .625 == 50
assert 20 * 4 + 80 == 160

policies = {
    "final": {"answer"},
    "assistant": {"call", "error", "repair", "answer"},
    "select": {"call", "repair", "answer"},
}

def check_labels(ids, spans, prefixes, policy):
    assert len(spans) == len(prefixes)
    keep = policies[policy]
    labels = [-100] * len(ids)
    previous_end = 0
    for (kind, start, end), prefix in zip(spans, prefixes):
        assert kind in policies["assistant"]
        assert previous_end < start < end <= len(ids)
        assert ids[:start] == prefix
        if kind in keep:
            labels[start:end] = ids[start:end]
        previous_end = end
    rows = [t - 1 for t in range(1, len(ids)) if labels[t] != -100]
    return labels, len(rows), rows

first = [1, 2, 3]
success = (
    [1, 2, 3, 41, 9, 52, 3, 63, 9],
    [("call", 3, 5), ("answer", 7, 9)],
    [first, first + [41, 9, 52, 3]],
)
labels, count, rows = check_labels(*success, "select")
assert labels == [-100, -100, -100, 41, 9, -100, -100, 63, 9]
assert (count, rows) == (4, [2, 3, 6, 7])

repair = first + [40, 9, 51, 3]
recovery = (
    [1, 2, 3, 40, 9, 51, 3, 41, 9, 52, 3, 63, 9],
    [("error", 3, 5), ("repair", 7, 9), ("answer", 11, 13)],
    [first, repair, repair + [41, 9, 52, 3]],
)
for policy in policies:
    for name, record in [("首次成功", success), ("报错恢复", recovery)]:
        labels, count, rows = check_labels(*record, policy)
        print(policy, name, count, rows)

labels, _, _ = check_labels(*recovery, "select")
assert labels == [-100, -100, -100, -100, -100, -100, -100,
                  41, 9, -100, -100, 63, 9]
assert recovery[0][:7] == repair
assert not any(y != -100 for y in labels[1:7])

try:
    check_labels(success[0], success[1], [first, success[0][:6]], "final")
except AssertionError:
    pass
else:
    raise AssertionError("Missing assistant header accepted")

# A gathered LM Head must use predecessor rows, even with masked headers.
ids = success[0]
labels = check_labels(*success, "assistant")[0]
vocab = 64
def score(row):
    return [((row + 1) * (j + 2) % 17) / 8 for j in range(vocab)]


full = [log_softmax(score(r)) for r in range(len(ids))]
for name, positions in {
    "full": range(1, 9), "completion": range(3, 9),
    "assistant": [3, 4, 7, 8], "answer": [7, 8]
}.items():
    rows = [t - 1 for t in positions]
    if name == "assistant":
        assert rows == [t - 1 for t in range(1, 9) if labels[t] != -100]
    gathered = [log_softmax(score(r)) for r in rows]
    expected = sum(-full[t-1][ids[t]] for t in positions)
    actual = sum(-row[ids[t]] for row, t in zip(gathered, positions))
    assert isclose(actual, expected)
    print(name, rows, "mean NLL", round(actual / len(rows), 6))
print("observation gradient, weighting, prefixes and selected rows passed")

# Full and gathered projections must agree on exactly the selected targets.
batch = (success, recovery)
assert sum(len(record[0]) for record in batch) == 22
expected_rows = {
    "final": ([6, 7], [10, 11]),
    "assistant": ([2, 3, 6, 7], [2, 3, 6, 7, 10, 11]),
    "select": ([2, 3, 6, 7], [6, 7, 10, 11]),
}
for policy, expected in expected_rows.items():
    for record, wanted in zip(batch, expected):
        labels, n, rows = check_labels(*record, policy)
        assert rows == wanted and n == len(wanted)
        full = [log_softmax(score(r)) for r in range(len(labels))]
        masked = sum(-full[t-1][y] for t, y in enumerate(labels) if y != -100)
        gathered = sum(-log_softmax(score(r))[labels[r+1]] for r in rows)
        assert isclose(masked, gathered)

# Synthetic token NLLs test aggregation only, not checkpoint performance.
def fixed_eval(records, losses):
    assert len(records) == len(losses)
    segments = {kind: [] for kind in ("call", "repair", "answer")}
    for (ids, spans, _), nll in zip(records, losses):
        assert len(ids) == len(nll)
        for kind, start, end in spans:
            if kind in segments:
                segments[kind].extend(nll[start:end])
    segments["all"] = sum(segments.values(), [])
    return {k: (len(v), sum(v) / len(v) if v else None)
            for k, v in segments.items()}


fixture = [[0, 0, 0, 1, 1, 0, 0, 3, 3],
           [0, 0, 0, 99, 99, 0, 0, 2, 2, 0, 0, 3, 3]]
assert fixed_eval(batch, fixture) == {
    "call": (2, 1), "repair": (2, 2), "answer": (4, 3), "all": (8, 2.25)
}
assert fixed_eval(batch[:1], fixture[:1])["repair"] == (0, None)
print("paired masks, projection equivalence and fixed evaluation denominators passed")
