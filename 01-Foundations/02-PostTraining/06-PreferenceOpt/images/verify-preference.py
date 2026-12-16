"""Run python3 verify-preference.py and node reward.js. No packages required.
If torch is available, also exercise the article's PyTorch implementation.
"""
from math import exp, log, log1p, isclose
from pathlib import Path
import re

root = Path(__file__).resolve().parent
article = (root.parent/'main.md').read_text()
scalar_code, verifier, torch_code = re.findall(r'```python\n(.*?)```', article, re.S)
exec(verifier)
assert verify(lambda rows: len(set().union(*rows))) == 1
assert verify(lambda rows: sum(map(len, rows))) == 0
assert verify(lambda rows: len(rows[0])) == 0
def bitmap(rows):
    bits = 0
    for row in rows:
        for expert in row:
            bits |= 1 << expert
    return bin(bits).count("1")

candidates = [lambda rows: len(set().union(*rows)), bitmap,
              lambda rows: len(rows[0]), lambda rows: sum(map(len, rows))]
assert [verify(fn) for fn in candidates] == [1, 1, 0, 0]
overlap = [list(range(16)), list(range(8, 24))]
shortcut = lambda rows: 16 if rows[0] == rows[1] else 32
assert verify(shortcut) == 1 and shortcut(overlap) == 32
assert candidates[0](overlap) == bitmap(overlap) == 24
assert 64 * 8 // 2 == 256 and 64 * 28 == 1792
assert (2048 + 512) / 512 == 5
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
h = (-12 - (-16)) - (-15 - (-14))
assert h == 5
def vote_loss(h):
    return .8 * loss(h) + .2 * loss(-h)
grad = (vote_loss(h+eps)-vote_loss(h-eps))/(2*eps)
assert isclose(grad, .2*(1/(1+exp(-1))-.8))
print(f"Hard and vote gradients: {-0.2/(1+exp(1)):.4f}, {grad:.4f}")
q = [.1+.9*.97**n-.8*.67**n for n in range(1,65)]
assert q.index(max(q))+1 == 7
assert isclose(.95*.1*.8*.95, .0722)
print('Verifier, alignment, DPO gradient, selection and PRM passed')
try:
    import torch
except ImportError:
    print('Optional PyTorch check skipped')
else:
    exec(scalar_code)
    hidden = torch.tensor([[[0.], [1.4], [9.]], [[9.], [0.], [.4]]], requires_grad=True)
    attn = torch.tensor([[1, 1, 0], [0, 1, 1]])
    head = torch.nn.Linear(1, 1)
    with torch.no_grad():
        head.weight.fill_(1)
        head.bias.zero_()
    scores, objective = scalar_pair_loss(hidden, attn, head)
    torch.testing.assert_close(scores, torch.tensor([1.4, .4]))
    objective.backward()
    assert head.bias.grad.item() == 0 and hidden.grad[0, 2].item() == 0
    assert isclose(objective.item(), loss(5), abs_tol=1e-6)
    exec(torch_code)
    lp = sequence_logp(torch.tensor([rows]), torch.tensor([ids]), torch.tensor([mask]))
    assert isclose(lp.item(), expected, abs_tol=1e-6)
    x = torch.tensor([-12., -16.], requires_grad=True)
    result = pair_loss(x, torch.tensor([-15., -14.]))
    result.backward()
    assert isclose(result.item(), loss(5), abs_tol=1e-6)
    assert isclose(x.grad[0].item(), -0.2/(1+exp(1)), abs_tol=1e-6)
    import io
    ref = torch.tensor([-15., -14.]).repeat_interleave(256)
    cache = io.BytesIO(ref.numpy().tobytes())
    assert len(cache.getvalue()) == 2048
    cached = torch.frombuffer(cache.getbuffer(), dtype=torch.float32)
    torch.testing.assert_close(cached, ref)
    torch.testing.assert_close(pair_loss(x.detach().repeat_interleave(256), cached), result)
    print('PyTorch scalar readout, mask, DPO gradient and cache passed')
