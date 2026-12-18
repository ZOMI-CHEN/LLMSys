"""Run via python3 peft-tiny.py --paired. Only torch and the original model required."""
import copy
import json
import platform
from pathlib import Path

import torch
from torch.nn import functional as F


def train_paired(Block, Adapter, data):
    seeds = [23, 37, 51, 65, 79]
    rates = [.003, .01, .03]
    log = dict(torch=torch.__version__, python=platform.python_version(), device='CPU',
               system=platform.platform(), threads=torch.get_num_threads(), dtype='FP32',
               batch=64, base_steps=200, steps=100, validation=1024, test=1024, runs=[])
    for seed in seeds:
        torch.manual_seed(seed)
        base = Block()
        opt = torch.optim.AdamW(base.parameters(), lr=.003)
        for _ in range(200):
            x, y = data(64, 0)
            opt.zero_grad()
            F.cross_entropy(base(x), y).backward()
            opt.step()
        base.requires_grad_(False).zero_grad(set_to_none=True)
        batches = [data(64, 1) for _ in range(100)]
        vx, vy = data(1024, 1)
        tx, ty = data(1024, 1)
        old = (ty-1) % 10
        was_correct = base(tx).argmax(-1) == old
        for where, rank in [('QV', 2), ('QV', 4), ('QV', 8), ('QV', 16), ('MLP', 4)]:
            trials = []
            for lr in rates:
                torch.manual_seed(seed+19)
                model = copy.deepcopy(base)
                for name in (['q','v'] if where=='QV' else ['up','down']):
                    setattr(model, name, Adapter(getattr(model, name), rank))
                params = [p for p in model.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(params, lr=lr)
                def validation():
                    with torch.no_grad():
                        return F.cross_entropy(model(vx), vy).item()
                curve = [validation()]
                losses = []
                for step, (x, y) in enumerate(batches, 1):
                    opt.zero_grad()
                    loss = F.cross_entropy(model(x), y)
                    losses.append(loss.item())
                    loss.backward()
                    opt.step()
                    if step % 10 == 0:
                        curve.append(validation())
                trials.append((curve[-1], model, dict(lr=lr, validation=curve, train=losses)))
            _, winner, trial = min(trials, key=lambda t:t[0])
            with torch.no_grad():
                logits = winner(tx)
                pred = logits.argmax(-1)
                entry = dict(seed=seed, target=where, rank=rank, params=sum(p.numel() for p in params),
                             trials=[v[2] for v in trials], selected_lr=trial['lr'],
                             test_nll=F.cross_entropy(logits, ty).item(),
                             correct=(pred==ty).sum().item(), old_base=was_correct.sum().item(),
                             retained=((pred==old)&was_correct).sum().item())
            assert entry['params']==rank*(192 if where=='QV' else 384)
            log['runs'].append(entry)
            print(seed, where, rank, entry['test_nll'], entry['correct'], entry['retained'],flush=True)
    Path(__file__).with_name('paired.json').write_text(json.dumps(log, allow_nan=False,indent=1)+'\n')
