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

# Compare the same two students in both KL directions (natural logarithms).
def kl(left, right):
    return sum(a * math.log(a / b) for a, b in zip(left, right))


teacher_probs = (.49, .02, .49)
for student_probs, forward, reverse in [
    ((.33, .34, .33), .331, .702),
    ((.97, .02, .01), 1.572, .623),
]:
    assert round(kl(teacher_probs, student_probs), 3) == forward
    assert round(kl(student_probs, teacher_probs), 3) == reverse

assert math.isclose(1 - (1 - .2)**4, .5904)
generated = 100_000 * 4
kept = generated // 2
assert generated * 2500 == 1_000_000_000
assert kept * 2500 == 500_000_000
scored = kept * (500 + 2500)
assert scored == 600_000_000 and 2 * scored == 1_200_000_000

# Full-position projection, excluding input embedding lookups.
for active, vocab, gflops, eflops, saved in [
    (50_416_609_280, 248_320, 97.78, 58.7, .305),
    (39_340_422_144, 131_072, 77.07, 46.2, .161),
]:
    per_position = 2 * (active - 6144 * vocab)
    assert round(per_position / 1e9, 2) == gflops
    assert round(per_position * scored / 1e18, 1) == eflops
    assert round(2 * 6144 * vocab * kept * 500 / 1e18, 3) == saved

# Independent 128,000-token vocabulary example.
assert 2 * 128_000 * 100_000 / 1e9 == 25.6
assert 256e12 / 25e9 == 10_240
assert 384e9 / 25e9 == 15.36
assert 10**9*128000*2 == 256*10**12
assert 10**9*64*6 == 384*10**9
assert math.isclose((1-1/32)**32, .3620552892563166)
assert math.isclose(.2*(1-.75**32), .2, abs_tol=.00003)
print("KD: loss, gradients, masks, storage and trajectory checks passed")
