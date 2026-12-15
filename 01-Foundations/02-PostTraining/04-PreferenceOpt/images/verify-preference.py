"""Run python3 verify-preference.py and node reward.js. No packages required.
If torch is available, also exercise the article's PyTorch implementation.
"""
from math import exp, log, log1p, isclose
from pathlib import Path
import re

root = Path(__file__).resolve().parent
article = (root.parent/'main.md').read_text()
verifier, torch_code = re.findall(r'```python\n(.*?)```', article, re.S)
exec(verifier)
assert verify(lambda rows: len(set().union(*rows))) == 1
assert verify(lambda rows: sum(map(len, rows))) == 0
assert verify(lambda rows: len(rows[0])) == 0
ids = [0, 1, 0, 1, 1, 0]
mask = [0, 0, 1, 1, 1, 0]
rows = [[0., float(i)] for i in range(6)]
score = sum(row[t] - log(sum(map(exp, row))) for row, t, m
            in zip(rows, ids[1:], mask[1:]) if m)
expected = -log1p(exp(1))-log1p(exp(-2))-log1p(exp(-3))
assert isclose(score, expected)
def loss(h):
    return log1p(exp(-0.2*h))
assert isclose(loss(5), 0.31326168751822286)
eps = 1e-5
assert isclose((loss(5+eps)-loss(5-eps))/(2*eps), -0.2/(1+exp(1)))
q = [.1+.9*.97**n-.8*.67**n for n in range(1,65)]
assert q.index(max(q))+1 == 7
assert isclose(.95*.1*.8*.95, .0722)
print('Verifier, alignment, DPO gradient, selection and PRM passed')
try:
    import torch
except ImportError:
    print('Optional PyTorch check skipped')
else:
    exec(torch_code)
    lp = sequence_logp(torch.tensor([rows]), torch.tensor([ids]), torch.tensor([mask]))
    assert isclose(lp.item(), expected, abs_tol=1e-6)
    x = torch.tensor([-12., -16.], requires_grad=True)
    result = pair_loss(x, torch.tensor([-15., -14.]))
    result.backward()
    assert isclose(result.item(), loss(5), abs_tol=1e-6)
    assert isclose(x.grad[0].item(), -0.2/(1+exp(1)), abs_tol=1e-6)
    print('PyTorch passed')
