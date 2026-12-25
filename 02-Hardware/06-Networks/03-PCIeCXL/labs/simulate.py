"""Deterministic teaching models. Run in a checkout with Python 3.9+."""
from collections import Counter
from pathlib import Path
import json
import math
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "scripts"))
from llmsys_common import backbone, cache_components

PARAM = dict(rates=[28, 55, 112], raw=[32, 64, 128], tensor=64*2**20, hbm=32*2**30, remote=[0, 128, 512, 512, 512, 512],
             h2d=55, local=3000, startup=0.002, compute=8, slo=20, tokens=128)
CARDS = [2, 4, 8, 16]


def transfer(size, peak, alpha, depth, request, rtt, read=True):
    rate = min(peak, depth*request/(1000*rtt)) if read else peak
    us = alpha + size/(1000*rate)
    return [rate, us, size/(1000*us)]


def network(n, kind, workload):
    """Numbered GPUs, host H/J, switches A/B and spine S, NIC N and storage array D."""
    edges = {}
    pos = {}
    def node(name, x, y, parent=None, capacity=55):
        pos[name] = [x, y]
        if parent:
            edges[parent, name] = edges[name, parent] = capacity
        return name

    node('H', 50 if kind != 2 else 25, 0)
    parent = ['H', 'H']
    if kind == 1:
        parent = [node('A', 50, 2, 'H')]*2
    if kind == 2:
        node('J', 75, 0, 'H', 32)
        parent = [node('A', 25, 2, 'H'), node('B', 75, 2, 'J')]
    if kind == 3:
        node('S', 50, 1, 'H')
        parent = [node('A', 25, 2, 'S'), node('B', 75, 2, 'S')]
    # Reduced Scorpio configurations. Keep only one NIC and two host ports.
    if kind in (4,5):
        pos['H'] = [25, 0]
        node('J', 75, 0)
        left = node('A', 50 if kind == 4 else 25, 2, 'H')
        right = left if kind == 4 else node('B', 75, 2, left)
        edges[right, 'J'] = edges['J', right] = 55
        parent = [left, right]
    node('N', 0, 2 if kind else 0, parent[0])
    # One storage uplink, not one x16 SSD. Attach it near the last GPU.
    node('D', 100, 2 if kind else 0, parent[1])
    for i in range(n):
        node(str(i), (i+0.5)*100/n, 4, parent[2*i//n])

    def route(a, b, prev=None):
        if a == b:
            return []
        for u, v in edges:
            if u == a and v != prev:
                tail = route(v, b, a)
                if tail is not None:
                    return [(u, v)] + tail
        return None

    gpu = [str(i) for i in range(n)]
    if workload == 0:  # local memory
        pairs = [('J' if kind in (2,4,5) and i >= n//2 else 'H', str(i)) for i in range(n)]
    elif workload == 1:
        pairs = [('H', i) for i in gpu]
    elif workload == 2:
        pairs = [('0', str(n-1))]
    elif workload == 3:
        pairs = [(i, j) for i in gpu for j in gpu if i != j]
    elif workload == 4:
        pairs = [(i, 'N') for i in gpu]
    elif workload == 5:
        pairs = [(i, 'H') for i in gpu]
    elif workload == 6:
        pairs = [('0', gpu[-1]), ('0', 'N'), ('0', 'H')]
    elif workload == 7:
        pairs = [('D', '0')]
    elif workload in (8, 9):
        # Only the gradient changes direction between these two experiments.
        pairs = [('D', '0'), (gpu[-1], '0'), ('N', '0') if workload == 8 else ('0', 'N')]
    elif workload == 10:
        pairs = [('H', '0'), ('D', '0')]
    elif workload == 11:
        pairs = [('0', 'D'), ('0', 'N')]
    else:
        raise ValueError(workload)
    paths = [route(*pair) for pair in pairs]
    load = Counter()
    rate = [0.0]*len(paths)
    active = set(range(len(paths)))
    # Max-min fairness. Freeze all flows touching the next full directed edge.
    while active:
        count = Counter(e for i in active for e in paths[i])
        delta = min((edges[e]-load[e])/k for e, k in count.items())
        for i in active:
            rate[i] += delta
            for e in paths[i]:
                load[e] += delta
        full = {e for e in count if math.isclose(load[e], edges[e])}
        assert full
        active = {i for i in active if not full.intersection(paths[i])}
    assert all(load[e] <= cap+1e-8 for e, cap in edges.items())
    assert all(any(math.isclose(load[e], edges[e]) for e in p) for p in paths)
    links = [[u, v, c, round(load[u,v], 6), round(load[v,u], 6)]
             for (u,v), c in edges.items() if u < v]
    routes = [[u]+[b for _,b in path] for (u,_),path in zip(pairs,paths)]
    return dict(pos=pos, links=links, total=sum(rate), routes=routes, flows=[
        [u, v, round(r, 6)] for (u,v), r in zip(pairs, rate)])


def config(key):
    c = backbone(key)
    unit = cache_components(c, 1, 1, 'bf16')
    return dict(name=c['name'], limit=c['context_length'], groups=c['layers']//4,
                k=c['attention'].get('indexer', {}).get('top_k', 0),
                main=unit['main_kv_bytes'], index=unit['index_key_bytes'],
                fixed=unit['recurrent_state_bytes']+unit['convolution_state_bytes'])


def decode(m, s, batch, mode, bw, hot=0):
    """One step in ms. Local state/index pinned. Prefetch has a one-group lead."""
    p = PARAM
    g = m['groups']
    pin = batch*(m['fixed']+m['index']*s)
    main = batch*m['main']*s
    spill = max(0, pin+main-p['hbm'])
    if pin > p['hbm'] or spill > p['remote'][mode]*2**30:
        return None
    selected = batch*m['main']*(min(s, m['k']) if m['k'] else s)
    cold = max(selected*spill/main*(1-hot/100), selected-(main-spill))
    # A staged read is copied into HBM and consumed once. Direct reads bypass it.
    local = pin+selected+batch*m['fixed']+batch*(m['main']+m['index'])
    if mode == 3:
        local -= cold
    else:
        local += cold
    work = (p['compute']+local/(p['local']*1e6))/g
    dma = 0
    if cold:
        legs = [[ ],[p['h2d']],[bw,p['h2d']],[bw],[bw,p['h2d']],
                [min(bw,p['h2d'])]][mode]
        dma = sum(p['startup']+cold/(g*r*1e6) for r in legs)
    t = 0
    for i in range(g):
        start = t-work if i and mode == 4 else t
        t = max(t, start+dma)+work
    return [pin+main, spill, pin+selected, cold, work, dma, t]


def service(m, s, mode, bw, hot=0, arrival=math.inf):
    """Return the feasible batch limit, throughput optimum and admitted requests/s."""
    rates = {0: 0}
    for b in range(1, 33):
        step = decode(m, s, b, mode, bw, hot)
        if step and step[-1] <= PARAM["slo"]:
            rates[b] = 1000*b/(PARAM["tokens"]*step[-1])
    best = max(rates, key=rates.get)
    return max(rates), best, min(arrival, rates[best])


def build():
    models = [config(k) for k in ('dense','moe')]
    assert [m['main'] for m in models] == [65536,55296]
    assert models[0]['fixed'] == 206045184 and models[1]['index'] == 3072
    net = {f'{n}/{k}/{w}': network(n,k,w) for n in CARDS for k in range(6) for w in range(12)}
    assert net['4/1/0']['total'] == 55 and net['8/2/0']['total'] == 110
    assert math.isclose(net['8/3/3']['total'], 440)
    assert transfer(4096,55,1,32,512,0.5)[0] == 32.768
    assert net['8/4/2']['routes'] == [['0','A','7']]
    assert net['8/5/2']['routes'] == [['0','A','B','7']]
    assert net['8/5/3']['flows'][3][-1] == 3.4375
    assert math.isclose(net['8/4/6']['total'],55)
    cases = []
    for j,m in enumerate(models):
        for s in [1024, 32768, 131072, m['limit']]:
            for b in [1, 4, 8, 32]:
                c = backbone(('dense','moe')[j])
                for mode in range(6):
                    args = [j,s,b,mode,32,50]
                    v = decode(m,*args[1:])
                    if v:
                        for selected,i in [(False,0),(True,2)]:
                            assert v[i] == sum(cache_components(c,s,b,'bf16',selected_history=selected).values())
                        assert 0 <= v[3] <= min(v[1],v[2])
                        expected = v[4]+v[5]+(m['groups']-1)*(max(v[4:6]) if mode==4 else sum(v[4:6]))
                        assert math.isclose(v[-1],expected)
                    cases.append([args,v])
    assert service(models[1], 131072, 4, 32)[:2] == (7, 6)
    assert service(models[1], 131072, 0, 32)[:2] == (4, 4)
    assert math.isclose(decode(models[1], 131072, 8, 4, 32, 50)[-1], 11.20175300525)
    # Compare independent JS implementations across the controls.
    match = [([w,f,k,d,x,io], min(w*f*k/8,d,x,io))
             for w in (128,256,512,1024) for f in (0.5,1,1.5,2)
             for k in (1,2,4) for d in (32,96,128) for x in (55,112) for io in (48,160)]
    delay = [([s,n,t,q], 0.5+n*(t+q)+s/55000)
             for s in (64,4096,262144) for n in (1,2,3)
             for t in (0.05,0.1,0.2) for q in (0,0.5)]
    # Same byte counts as the examples. Durations exclude setup and queueing.
    cfg = HERE.parents[3]/'configs'
    w = json.loads((cfg/'reference-workloads.yaml').read_text())['workloads']
    model = backbone('moe')
    video = w['W11']
    latent = 16*(video['fps']*video['duration_seconds']//4)*(video['height']//8)*(video['width']//8)*2
    sizes = [4096,32*16*model['hidden_size']*2,latent,PARAM['tensor'],2**30]
    assert sizes == [4096,6291456,13824000,67108864,1073741824]
    return dict(sizes=sizes,match=match,delay=delay,param=PARAM,models=models,net=net,cases=cases)


if __name__ == '__main__':
    data = build()
    code = 'const DATA = '+json.dumps(data,separators=(',',':'))+';\n'
    file = HERE/'inputs.js'
    if '--check' in sys.argv:
        assert file.read_text() == code, 'Regenerate inputs.js'
    else:
        file.write_text(code)
    for m in data['models']:
        for mode in range(6):
            print(m['name'],mode,decode(m,131072,8,mode,32))
    print('OK',len(data['net']),'networks,',len(data['cases']),'decode cases')
