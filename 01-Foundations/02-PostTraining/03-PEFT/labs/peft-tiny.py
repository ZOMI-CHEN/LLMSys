"""Run with Python 3.9 + torch 2.6.0. Pass --verify for Q/V reload, merge and INT8 metrics without redrawing. Pass --cuda for GPU peak allocation."""
import copy
import sys
import time
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.manual_seed(23)
gpu = '--cuda' in sys.argv
device = 'cuda' if gpu else 'cpu'
d = 48


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(20, d)
        self.norm = nn.LayerNorm(d)
        for name in 'qkvo':
            setattr(self, name, nn.Linear(d, d))
        self.up = nn.Linear(d, 3*d)
        self.down = nn.Linear(3*d, d)
        self.head = nn.Linear(d, 10)

    def forward(self, ids):
        h = self.embed(ids)
        a = F.scaled_dot_product_attention(self.q(h), self.k(h), self.v(h), is_causal=True)
        x = h[:, -1] + self.o(a[:, -1])
        return self.head(x + self.down(F.gelu(self.up(self.norm(x)))))


class Adapter(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.base = layer
        self.a = nn.Linear(layer.in_features, rank, bias=False)
        self.b = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))


# Six distractors use a disjoint vocabulary. Read the only digit before the query.
def data(n, shift):
    x = torch.randint(10, 19, (n, 8))
    x[:, -1] = 19
    digit = torch.randint(10, (n,))
    x[torch.arange(n), torch.randint(7, (n,))] = digit
    return x.to(device), ((digit + shift) % 10).to(device)


if '--paired' in sys.argv:
    from paired import train_paired
    if gpu:
        raise ValueError("The paired protocol uses single-threaded CPU execution")
    train_paired(Block, Adapter, data)
    sys.exit(0)

base = Block().to(device)
opt = torch.optim.AdamW(base.parameters(), lr=.003)
for _ in range(200):
    x, y = data(64, 0)
    opt.zero_grad()
    F.cross_entropy(base(x), y).backward()
    opt.step()
del opt, x, y
base.requires_grad_(False).zero_grad(set_to_none=True)
batches = [data(64, 1) for _ in range(100)]
valid, test = data(1024, 1), data(1024, 1)


@torch.no_grad()
def nll(model, pair):
    return F.cross_entropy(model(pair[0]), pair[1]).item()


@torch.no_grad()
def verify_release(trained):
    """Reload the selected Q/V factors, merge, then simulate INT8 round-trip."""
    import hashlib
    import io
    import json

    def fingerprint(tensors):
        digest = hashlib.sha256()
        for tensor in tensors:
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    factors = {key: value for key, value in trained.state_dict().items()
               if key in ('q.a.weight', 'q.b.weight', 'v.a.weight', 'v.b.weight')}
    buf = io.BytesIO()
    torch.save(factors, buf)
    buf.seek(0)
    weights = torch.load(buf, weights_only=True)
    dynamic = copy.deepcopy(base).eval()
    for name in 'qv':
        branch = Adapter(getattr(dynamic, name), 8).to(device)
        branch.a.weight.copy_(weights[name+'.a.weight'])
        branch.b.weight.copy_(weights[name+'.b.weight'])
        setattr(dynamic, name, branch)
    x, y = test
    reference = dynamic(x)
    torch.testing.assert_close(reference, trained.eval()(x), rtol=0, atol=0)
    merged = copy.deepcopy(base).eval()
    for name in 'qv':
        branch = getattr(dynamic, name)
        getattr(merged, name).weight.add_(branch.b.weight @ branch.a.weight)
    logits = merged(x)
    torch.testing.assert_close(logits, reference, atol=1e-4, rtol=0)
    for name in 'qv':
        w = getattr(merged, name).weight
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
        codes = (w / scale).round().clamp(-127, 127).to(torch.int8)
        w.copy_(codes.float() * scale)

    record = dict(base_sha256=fingerprint(base.state_dict().values()),
                  factors_sha256=fingerprint(weights.values()), test_sha256=fingerprint(test),
                  torch=torch.__version__, device=device, dtype="FP32", rank=8, scale=1,
                  targets=list(weights), quantization="symmetric per output row INT8 Q/V")
    for label, z in [('dynamic', reference), ('merged', logits), ('int8_roundtrip', merged(x))]:
        record[label] = dict(max_abs=(z-reference).abs().max().item(),
                             nll=F.cross_entropy(z, y).item(),
                             correct=(z.argmax(-1)==y).sum().item(), total=len(y))
    print(json.dumps(record, indent=2))


def run(names, rank, lr, verify=False):
    torch.manual_seed(42)
    model = copy.deepcopy(base)
    for name in names:
        setattr(model, name, Adapter(getattr(model, name), rank).to(device))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    curve = [nll(model, test)]
    elapsed = 0
    for i, (x, y) in enumerate(batches):
        if i == 10 and gpu:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        optimizer.zero_grad()
        F.cross_entropy(model(x), y).backward()
        optimizer.step()
        if gpu:
            torch.cuda.synchronize()
        if i >= 10:
            elapsed += time.perf_counter() - start
        if (i+1) % 25 == 0:
            curve.append(nll(model, test))
    peak = torch.cuda.max_memory_allocated() if gpu else None
    if verify:
        verify_release(model)
    return nll(model, valid), lr, sum(p.numel() for p in params), round(90*64/elapsed), peak, curve


print(device, 'validation NLL, lr, parameters, labels/s, peak CUDA bytes, test NLL')
curves = []
for names, rank in [('qv', 8), ('qkvo up down', 8), ('up down', 4)]:
    modules = list(names.split()[0]) + names.split()[1:] if names.startswith('q') else names.split()
    result = min(run(modules, rank, lr) for lr in (.003, .01, .03))
    print(names, result)
    curves.append(result[-1])
    if names == 'qv' and '--verify' in sys.argv:
        run(modules, rank, result[1], verify=True)

if '--verify' in sys.argv:
    sys.exit(0)

# Draw only measured points. Equal spacing on the y axis denotes a factor of ten.
import math
from pathlib import Path

svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 420">',
       '<rect width="900" height="420" fill="white"/>',
       '<g font-family="sans-serif" font-size="18" fill="#193d69">']
for i in range(7):
    y = 60 + i*48
    svg.append(f'<path d="M90 {y}h770" stroke="#dbe3ee"/><text x="26" y="{y+6}">1e{2-i}</text>')
for i in range(5):
    svg.append(f'<text x="{90+i*192}" y="379" text-anchor="middle">{1600*i}</text>')
svg.append('<text x="390" y="410">Supervised tokens</text><text x="24" y="30">Test NLL</text>')
for j, (curve, color, label) in enumerate(zip(curves, ['#215bb5', '#bc5514', '#00836a'],
                                               ['Q/V r=8', 'QKVO + MLP r=8', 'MLP r=4'])):
    points = [(90+i*192, 156-48*math.log10(v)) for i, v in enumerate(curve)]
    coords = ' '.join(f'{x},{y:.2f}' for x, y in points)
    svg.append(f'<text x="{215+j*235}" y="30" fill="{color}">{label}</text>')
    svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3"/>')
    for x, y in points:
        svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="5" fill="{color}"/>')
(Path(__file__).resolve().parents[1] / 'images' / 'peft-tiny.svg').write_text('\n'.join(svg + ['</g></svg>']))
