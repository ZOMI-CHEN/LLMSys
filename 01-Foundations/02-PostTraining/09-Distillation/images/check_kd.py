"""Run python3 images/check_kd.py with PyTorch 2.6 or later."""
from pathlib import Path
import re
import torch
import torch.nn.functional as F

source = Path(__file__).resolve().parents[1].joinpath("main.md").read_text()
# Load only the teaching function, after checking its syntax tree.
import ast
tree = ast.parse(re.search(r"~~~python\n(.*?)~~~", source, re.S).group(1))
fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
assert fn.name == "forward_kd"
exec(compile(ast.Module(body=[fn], type_ignores=[]), "main.md", "exec"))

torch.manual_seed(29)
student, teacher = [torch.randn(2, 5, 7, requires_grad=True) for _ in range(2)]
ids = torch.randint(7, (2, 5))
mask = torch.tensor([[0, 1, 0, 1, 0], [0, 0, 1, 0, 1]])
for tau, alpha in [(0.5, 0), (2, .2), (4, 1)]:
    student.grad = None
    loss = forward_kd(student, teacher, ids, mask, tau, alpha)
    loss.backward()
    assert teacher.grad is None
    with torch.no_grad():
        p, q = [(t / tau).softmax(-1) for t in (teacher, student)]
        expected = torch.zeros_like(student)
        for i, j in mask.nonzero():
            grad = tau * (q[i, j-1] - p[i, j-1])
            ce = student[i, j-1].softmax(-1) - F.one_hot(ids[i, j], 7)
            expected[i, j-1] = ((1-alpha)*grad + alpha*ce) / mask.sum()
        torch.testing.assert_close(student.grad, expected)
        print(tau, alpha, loss.item())
try:
    forward_kd(student, teacher, ids, mask*0)
except ValueError:
    print("empty mask rejected")
else:
    raise AssertionError("empty batch")
