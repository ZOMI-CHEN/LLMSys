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
