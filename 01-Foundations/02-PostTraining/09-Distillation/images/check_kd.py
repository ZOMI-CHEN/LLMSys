"""Run with Python 3 and torch 2.8: python3 images/check_kd.py"""
from pathlib import Path
from types import SimpleNamespace
import math
import torch

# Execute the exact teaching function printed in the book.
source = (Path(__file__).parents[1] / "main.md").read_text()
code = source.split(chr(96)*3+"python\n", 1)[1].split(chr(96)*3, 1)[0]
exec(compile(code, "main.md", "exec"))


class Tiny(torch.nn.Module):
    def __init__(self, scores):
        super().__init__()
        self.scores = torch.nn.Parameter(scores)

    def forward(self, input_ids, attention_mask, use_cache):
        return SimpleNamespace(logits=self.scores)


torch.manual_seed(39)
teacher = Tiny(torch.randn(2, 5, 3)).eval()
student = Tiny(torch.randn(2, 5, 3))
ids = torch.tensor([[0, 1, 2, 1, 0], [1, 2, 2, 0, 0]])
mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
target = torch.tensor([[0, 0, 1, 0, 1], [0, 0, 1, 1, 0]])
assert abs(token_kd(teacher, teacher, ids, mask, target).item()) < 1e-7
for tau in (1., 2., 4.):
    student.zero_grad()
    loss = token_kd(student, teacher, ids, mask, target, tau)
    loss.backward()
    p = (teacher.scores.detach()/tau).softmax(-1)
    q = (student.scores.detach()/tau).softmax(-1)
    valid = torch.tensor([[0, 1, 0, 1, 0], [0, 1, 0, 0, 0]], dtype=torch.bool)
    expected = tau**2 * (p[valid] * (p[valid]/q[valid]).log()).sum()/3
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(student.scores.grad, tau*(q-p)*valid[..., None]/3)
    assert teacher.scores.grad is None
try:
    token_kd(student, teacher, ids, mask, target*0)
except ValueError:
    pass
else:
    raise AssertionError("empty supervision")
assert 10**9*128000*2 == 256*10**12
assert 10**9*64*6 == 384*10**9
assert math.isclose((1-1/32)**32, .3620552892563166)
assert math.isclose(.2*(1-.75**32), .2, abs_tol=.00003)
print("KD: loss, gradients, masks, storage and trajectory checks passed")
