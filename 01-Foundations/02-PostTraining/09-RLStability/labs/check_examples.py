"""Execute the chapter's NumPy snippets and verify log-ratio and mask conventions."""
from pathlib import Path
import re
import numpy as np

text = (Path(__file__).resolve().parents[1] / 'main.md').read_text()
for snippet in re.findall(r'```python\n(.*?)\n```', text, re.S):
    exec(snippet)
mask = np.ones((3, 16, 2))
mask[..., 1] = 0
scores = np.zeros_like(mask)
scores[1, :, 0] = 1
scores[2, :8, 0] = 1
a = group_advantage(scores, mask)
assert not a[:2].any() and not a[..., 1].any()
np.testing.assert_allclose(a[2, :, 0].std(ddof=1), 1, atol=2e-6)
for k, expected in [(1, 1.108), (4, 1.506), (16, 5.147), (32, 26.491)]:
    n = 1024*k
    old = np.full((16, n+1), -1.)
    new = old.copy()
    new[0, :n] += .0001
    new[:, -1] = -np.inf
    mask = np.ones_like(new, dtype=bool)
    mask[:, -1] = False
    logs, ess = path_ess(new, old, mask)
    ratio = np.exp(logs[0])
    assert round(ratio, 3) == expected
    np.testing.assert_allclose(ess, (ratio+15)**2/(ratio**2+15))
    print(k, ratio, ess)
    new[0, 1:n:2] -= .0002
    np.testing.assert_allclose(path_ess(new, old, mask)[1], 16)

# Regrouping and shape checks for the worked examples.
outcome = np.array([[[1.], [0.], [0.], [0.]]])
np.testing.assert_allclose(group_advantage(outcome, np.ones_like(outcome)).ravel(),
                           [1.5, -.5, -.5, -.5], atol=4e-6)
for bad in [mask[:, :-1], np.zeros_like(mask)]:
    with np.testing.assert_raises(ValueError):
        path_ess(new, old, bad)
p = np.array([.01, .5])
q = 1 - p**16 - (1-p)**16
assert round(100*q[0]/q.sum(), 1) == 12.9
assert round(1/q[0], 2) == 6.73
