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

# Use a small ID sequence with two assistant headers and two EOTs.
def check_labels(ids, spans, online_prefixes):
    assert len(spans) == len(online_prefixes) == 2
    (a, b), (c, d) = spans
    assert 0 < a < b < c < d <= len(ids)
    labels = [-100] * len(ids)
    for (start, end), prefix in zip(spans, online_prefixes):
        assert ids[:start] == prefix
        labels[start:end] = ids[start:end]
    assert all(x == -100 for x in labels[b:c])
    return labels


ids = [1, 2, 3, 41, 9, 52, 3, 63, 9]
spans = [(3, 5), (7, 9)]
labels = check_labels(ids, spans, [ids[:3], ids[:7]])
assert labels == [-100, -100, -100, 41, 9, -100, -100, 63, 9]
try:
    check_labels(ids, spans, [ids[:3], ids[:6]])
except AssertionError:
    pass
else:
    raise AssertionError("Missing assistant header accepted")

# A gathered LM Head must use predecessor rows, even with masked headers.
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

# Preserve failed calls in history, including when a window ends at the repair header.
ids = [1, 2, 3, 40, 9, 51, 3, 41, 9, 52, 3, 63, 9]
repair = [1, 2, 3, 40, 9, 51, 3]
answer = repair + [41, 9, 52, 3]
labels = check_labels(ids, [(7, 9), (11, 13)], [repair, answer])
assert labels == [-100, -100, -100, -100, -100, -100, -100,
                  41, 9, -100, -100, 63, 9]

def prediction_rows(labels):
    return [t - 1 for t in range(1, len(labels)) if labels[t] != -100]

assert prediction_rows(labels) == [6, 7, 10, 11]
short_ids, short_labels = ids[:7], labels[:7]
assert short_ids == repair and not prediction_rows(short_labels)
print("recovery and empty target truncation passed")
