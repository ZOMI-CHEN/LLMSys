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
meta = dict(rollout_policy_version="s9", teacher_version="t4",
            sampling=dict(temperature=1., top_p=1., top_k=0))
student, teacher = [torch.randn(2, 5, 7, requires_grad=True) for _ in range(2)]
verified = torch.randn(1, 6, 7, requires_grad=True)
roll = dict(**meta, student=student, teacher=teacher,
            ids=torch.randint(7, (2, 5)),
            action_mask=torch.tensor([[0,1,0,1,0],[0,0,1,0,1]]))
demo = dict(student=verified, ids=torch.randint(7, (1, 6)),
            ce_mask=torch.tensor([[0,0,0,1,0,1]]))
for tau, alpha in [(0.5, 0.), (2., .2), (4., 1.)]:
    student.grad = verified.grad = None
    loss = forward_kd(roll, demo, meta, tau, alpha)
    loss.backward()
    assert teacher.grad is None
    with torch.no_grad():
        expected = torch.zeros_like(student)
        for i, j in roll['action_mask'].nonzero():
            p,q = [(x[i,j-1]/tau).softmax(-1) for x in (teacher, student)]
            expected[i,j-1] = (1-alpha)*tau*(q-p)/4
        torch.testing.assert_close(student.grad, expected)
        if alpha:
            target = torch.zeros_like(verified)
            for i,j in demo['ce_mask'].nonzero():
                grad = verified[i,j-1].softmax(-1) - F.one_hot(demo['ids'][i,j],7)
                target[i,j-1] = alpha*grad/2
            torch.testing.assert_close(verified.grad, target)
        else:
            assert verified.grad is None
        changed = demo['ids'].clone()
        changed[0,1] = (changed[0,1]+1)%7
        torch.testing.assert_close(loss, forward_kd(
            dict(roll, ids=roll['ids']*0), dict(demo, ids=changed), meta, tau, alpha))
    print(tau, alpha, loss.item())
for a,b in [(dict(roll, **{k:None}),demo) for k in meta]+[
        (dict(roll, action_mask=roll['action_mask']*0), demo),
        (roll, dict(demo, ce_mask=demo['ce_mask']*0))]:
    try:
        forward_kd(a,b,meta)
    except ValueError as exc:
        print(exc)
    else:
        raise AssertionError('expected rejected batch')
