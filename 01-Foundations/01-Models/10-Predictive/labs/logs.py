"""Deterministic paired log benchmark, Apple Silicon, Python 3.13.
pip install mlx-lm==0.32.2 mlx==0.32.5 transformers==5.27.1
python logs.py /path/to/checkpoint-parent
python logs.py --check   # standard library only, re-score the saved JSON
Download the two mlx-community snapshots at REVS below, keeping the model
names as directory names. Only local safetensors and tokenizer files are used.
"""
from pathlib import Path
from time import perf_counter
import hashlib, json, platform, re, sys

ROOT = Path(__file__).resolve().parent
REVS = {
    'Qwen2.5-0.5B-Instruct-4bit': ('a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3',
        'ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153'),
    'Qwen3.5-0.8B-4bit': ('da28692b5f139cb0ec58a356b437486b7dac7462',
        'f5a0d9dd3efa73510542a8023d610ff26be2b4b020d181cfc4bedaa1fcc5dd9e')
}


def task(rows, updates, case, filtered=False):
    first = [17, 4, 11, 7, 13, 2][case]
    old = [30, 12, 24, 10, 18, 11][case]
    new = [12, 30, 10, 24, 11, 18][case]
    events = {first: old}
    for i in range(1, updates+1):
        pos = first + (3*rows//4-first)*i//updates
        events[pos] = new if i == updates else [21, 14, 22][i-1]
    lines = []
    for i in range(1, rows+1):
        entry = 'heartbeat OK'
        if i % 7 == 0:
            entry = 'A1 timeout=19'
        if i % 11 == 0:
            entry = 'AA timeout=13'
        if i in events:
            entry = f'A timeout={events[i]}'
        lines.append(f'{i} {entry}')
    text = '\n'.join(lines)
    gold = [new, old, first, int(15 > new)]
    prompt = ('Read only service A, ignore A1 and AA. Each line starts with its line number.\n'
              + text + '\nService A request duration: 15 seconds. Return four integers separated by commas: '
              'latest timeout, first timeout, line number of first A timeout, '
              'whether 15 exceeds latest timeout (1=yes, 0=no).\nAnswer: ')
    if filtered:
        # Use a streaming exact-name filter. Keep first and latest original rows.
        keep = []
        for line in lines:
            if line.split()[1]=='A':
                keep = keep[:1] + [line]
        prompt = prompt.replace(text, '\n'.join(keep))
    if filtered==2:
        # Format control, few-shot examples are disjoint from test cases.
        prompt = ('Request=15. Return latest,first,first_line,over_limit.\n'
                  'first_line=9 first=28 latest=14\nAnswer: 14,28,9,1\n'
                  'first_line=3 first=8 latest=25\nAnswer: 25,8,3,0\n'
                  'first_line=6 first=26 latest=9\nAnswer: 9,26,6,1\n'
                  'first_line=5 first=13 latest=27\nAnswer: 27,13,5,0\n'
                  f'first_line={keep[0].split()[0]} first={keep[0].split("=")[1]} '
                  f'latest={keep[-1].split("=")[1]}\nAnswer: ')
    return prompt, gold


def score(answer, gold):
    fields = answer.strip().split(',')
    nums = [int(x) if re.fullmatch(r'[0-9]+', x.strip()) else None for x in fields]
    if len(nums) != 4:
        return [False]*4
    return [nums[0]==gold[0], nums[1:3]==gold[1:3], nums[3]==gold[3], nums==gold]


def benchmark(base, name, filtered=False):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    from importlib.metadata import version
    path = base/name
    with (path/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == REVS[name][1]
    model, tok = load(str(path))
    def run(rows, updates, case):
        start = perf_counter()
        prompt, gold = task(rows, updates, case, filtered)
        ids = tok.encode(prompt, add_special_tokens=False)
        cache = make_prompt_cache(model)
        x = mx.array(ids)[None,:]
        mx.eval(x)
        begin = perf_counter()
        def step(x):
            logits = model(x, cache=cache)
            return int(mx.argmax(logits[0,-1,:]).item())
        for j in range(0,len(ids),512):
            token = step(x[:,j:j+512])
        pre = perf_counter()-begin
        out = [token]
        peak = sum(c.nbytes for c in cache)
        times = []
        for _ in range(19):
            if token in tok.eos_token_ids or '\n' in tok.decode([token]):
                break
            stamp = perf_counter()
            token = step(mx.array([[token]]))
            times.append(perf_counter()-stamp)
            peak = max(peak,sum(c.nbytes for c in cache))
            out.append(token)
        answer = tok.decode(out).split('\n')[0].split('<|')[0]
        scores = score(answer, gold)
        return dict(rows=rows, updates=updates, case=case, tokens=len(ids),
                    sha=hashlib.sha256(prompt.encode()).hexdigest(),gold=gold,
                    answer=answer,scores=scores,cache=peak,prefill=pre,
                    decode=times,seconds=perf_counter()-start)
    run(48,1,0)
    data = dict(name=name, revision=REVS[name][0], chip=mx.device_info()['device_name'],
                os=platform.mac_ver()[0], python=platform.python_version(),
                versions={p:version(p) for p in ['mlx','mlx-lm','transformers']},records=[])
    for n in (48,192,768):
        for k in (1,4):
            for i in range(6):
                r = run(n,k,i)
                data['records'].append(r)
                print(name,n,k,i,r['answer'],r['scores'],flush=True)
    (ROOT/(['logs-','evidence-','format-'][filtered]+name+'.json')).write_text(json.dumps(data,indent=1)+'\n')


def check(filtered=False):
    paired = {}
    for name in REVS:
        data = json.loads((ROOT/(['logs-','evidence-','format-'][filtered]+name+'.json')).read_text())
        assert data['revision']==REVS[name][0]
        assert len(data['records'])==36
        keys = set()
        for r in data['records']:
            key = r['rows'],r['updates'],r['case']
            prompt,gold = task(*key,filtered=filtered)
            assert paired.setdefault(key,r['sha'])==r['sha']
            assert r['sha']==hashlib.sha256(prompt.encode()).hexdigest()
            assert r['gold']==gold and score(r['answer'],gold)==r['scores']
            assert r['cache']>0 and r['seconds']>=r['prefill']+sum(r['decode'])
            if r['scores'][0]:
                assert int(15 > int(r['answer'].split(',')[0]))==gold[3]
            keys.add(key)
        assert keys=={(n,k,i) for n in (48,192,768) for k in (1,4) for i in range(6)}
        print(name,len(keys),[sum(x) for x in zip(*(r['scores'] for r in data['records']))])


if __name__=='__main__':
    if sys.argv[1]=='--check':
        check()
        check(True)
        check(2)
    else:
        for name in sys.argv[2:] or REVS:
            for filtered in (0,1,2):
                benchmark(Path(sys.argv[1]), name, filtered)
