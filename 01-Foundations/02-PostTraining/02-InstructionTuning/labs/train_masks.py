"""python3 train_masks.py (CPU torch). Record every held-out action, including failures."""
import contextlib
import copy
import io
import json
import platform
import random
import runpy
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

root = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    reference = runpy.run_path(str(root/'verify-sft-loss.py'))
torch.set_num_threads(1)
torch.manual_seed(23)
rng = random.Random(23)
tasks = [(n,b) for n in range(1,17) for b in range(1,5)]
rng.shuffle(tasks)
# Retain at least one training example for every numeric output in this vocabulary.
valid, train, seen = [], [], set()
for n,b in tasks:
    (valid if n*b in seen and len(valid)<16 else train).append((n,b))
    seen.add(n*b)
assert len(valid)==16 and not set(valid).intersection(train)
batches = [rng.sample(train, 12) for _ in range(200)]


def tool(task, action):
    n,b = task
    if action == [40,9]:  # calculate("50B",2), invalid argument type
        return 51
    if action == [41,9]:  # calculate($count_in_units,$bytes)
        return 60 + (n*10**9*b)//10**9
    return None


def sample(task, repair, policy):
    n,b = task
    first = [9+n, 26+b, 3]
    result = tool(task, [41,9])
    history = first + ([40,9,51,3] if repair else [])
    ids = history + [41,9,result,3,result+70,9]
    spans = reference['recovery' if repair else 'success'][1]
    labels, _, _ = reference['check_labels'](ids, spans, [ids[:s] for _,s,_ in spans], policy)
    return ids, labels


def batch(tasks, policy):
    pairs = [sample(task, repair, policy) for task in tasks for repair in [False,True]]
    return tuple(nn.utils.rnn.pad_sequence([torch.tensor(row) for row in column],
                 batch_first=True, padding_value=padding) for column,padding in zip(zip(*pairs),[0,-100]))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(200,48)
        self.rnn = nn.GRU(48,64,batch_first=True)
        self.out = nn.Linear(64,200)

    def forward(self, x):
        return self.out(self.rnn(self.embed(x))[0])


@torch.no_grad()
def evaluate(model):
    traces = []
    for task in valid:
        direct = sample(task, False, 'select')[0]
        prompt = direct[:3]
        def generate(prefix):
            row = list(prefix)
            for _ in range(2):
                row.append(model(torch.tensor([row]))[0,-1].argmax().item())
            return row[-2:]

        def execute(prefix, action):
            result = tool(task, action)
            return generate(prefix+action+[result,3]) if result and result!=51 else []

        first = generate(prompt)
        failed = prompt+[40,9,51,3]
        retry = generate(failed)
        fixed = execute(failed,retry)
        natural = tool(task,first)==51
        answer = fixed if natural else execute(prompt,first)
        given = generate(direct[:7])
        traces.append(dict(task=task, expected=direct[7:], first=first, retry=retry,
                           after_error=fixed, given=given, free=answer, natural=natural))
    counts = dict(first=sum(t['first']==[41,9] for t in traces),
                  type_error=sum(t['natural'] for t in traces),
                  natural_success=sum(t['natural'] and t['free']==t['expected'] for t in traces))
    for key in ['after_error','given','free']:
        counts[key] = sum(t[key]==t['expected'] for t in traces)
    x,y = batch(valid,'select')
    nll = F.cross_entropy(model(x)[:,:-1].flatten(0,1),y[:,1:].flatten(),reduction='none').view(len(x),-1)
    counts['nll'] = dict(call=nll[::2,2:4].mean().item(), repair=nll[1::2,6:8].mean().item(),
                         answer=torch.cat([nll[::2,6:8],nll[1::2,10:12]]).mean().item(),
                         all=(nll.sum()/(y!=-100).sum()).item())
    return counts,traces


base = Policy()
log = dict(seed=23, train=train, validation=valid, python=platform.python_version(),
           platform=platform.platform(), torch=torch.__version__, device='CPU FP32', threads=1,
           steps=len(batches), lr=.006, batch_pairs=12, runs={})
for policy, expected in zip(['final','assistant','select'],[4,10,8]):
    model = copy.deepcopy(base)
    optimizer = torch.optim.AdamW(model.parameters(),lr=log['lr'])
    record = dict(train_loss=[], evaluation=[], targets=0, positions=0, projection_rows=0)
    elapsed = 0
    for i,tasks in enumerate(batches,1):
        x,y = batch(tasks,policy)
        m = int((y[:,1:]!=-100).sum())
        assert m==expected*len(tasks)
        record['targets']+=m
        record['positions']+=int((x!=0).sum())
        record['projection_rows']+=x.numel()
        start=time.perf_counter()
        optimizer.zero_grad()
        loss=F.cross_entropy(model(x)[:,:-1].flatten(0,1),y[:,1:].flatten())
        loss.backward()
        optimizer.step()
        elapsed+=time.perf_counter()-start
        record['train_loss'].append(loss.item())
        if i%20==0:
            counts,traces=evaluate(model)
            record['evaluation'].append(dict(step=i,**counts))
    record.update(seconds=elapsed,traces=traces)
    log['runs'][policy]=record
    print(policy,elapsed,counts)
(root/'masks.json').write_text(json.dumps(log,allow_nan=False,indent=1)+'\n')
