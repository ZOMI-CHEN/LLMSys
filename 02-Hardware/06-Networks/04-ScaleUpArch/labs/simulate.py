"""Deterministic, dependency-free experiments. See README.md for the model boundary."""
from collections import Counter, deque
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent.parent
SEED = 6400
P_LIST = [4, 8, 16, 32, 64, 128]
TOPO = ['Ring', 'Mesh', 'Torus', 'Switch', 'Full Mesh', 'Leaf-Spine']
MODES = ['prefill', 'decode', 'uniform', 'hot', 'video', 'image']
EP = ('uniform', 'hot')
DIT = ('video', 'image')


def configuration():
    """Use book inputs when available. Support standalone replication with the snapshot."""
    if not (ROOT / 'scripts/llmsys_common.py').is_file():
        return json.loads((HERE / 'parameters.json').read_text())
    sys.path.insert(0, str(ROOT / 'scripts'))
    from llmsys_common import backbone, get_ngram, language_params, load_config
    from estimate_video_workload import estimate
    dense, moe = backbone('dense'), backbone('moe')
    v = load_config('llmsys-video')
    d = v['default']
    cfg = dict(seed=SEED, trials=100, h=dense['hidden_size'], q=2, denseLayers=dense['layers'],
               width=dense['ffn']['intermediate_size'], moeLayers=moe['layers'],
               experts=moe['ffn']['routed_experts'], k=moe['ffn']['top_k'],
               ewidth=moe['ffn']['expert_intermediate_size'], dit=v['dit'], video=d,
               tokens=dict(prefill=4096, decode=8, uniform=1024, hot=1024),
               hw=dict(inject=256, link=64, start=0.4, hop=0.08, sync=0.5,
                       tflops=300, hbm=3000, capacity=160, reserve=16),
               linkDefault=dict(raw=256, latency=1, rtt=1, window=64, header=16,
                                size=1048576, count=256, slots=1024, service=512, payload=256))
    assert cfg['h'] == moe['hidden_size'] == v['dit']['hidden_size']
    # Global MHA in the reference DiT. K and V each have all query heads.
    assert v['dit']['attention'] == 'global_full' and cfg['h'] % cfg['dit']['heads'] == 0
    cfg['hkv'] = cfg['dit']['heads']*(cfg['h']//cfg['dit']['heads'])
    assert moe['ffn']['shared_experts'] == 1
    for name, model in [('dense', dense), ('moe', moe)]:
        p = language_params(model)
        cfg[name+'Params'] = p['total_params'] + get_ngram(model)['projection_params']
        if name == 'dense':
            cfg['denseMatrix'] = p['ffn_params'] + p['attention_projection_params']
        else:
            cfg['expertParams'] = p['expert_params']
    for name, f in [('image', 1), ('video', d['fps']*d['duration_seconds'])]:
        est = estimate(v, dense, d['width'], d['height'], f, d['steps'])
        cfg['tokens'][name] = est['joint_tokens']
        cfg['ditParams'] = est['dit_known_params']
    return cfg


C = configuration()
H, Q, K, E = (C[k] for k in ['h', 'q', 'k', 'experts'])
HW = C['hw']


def link(a):
    # GB/s * 1000 = B/us. A credit accounts for payload, not header bytes.
    m, w, r, t, s, h = (a[k] for k in ('size','window','rtt','latency','payload','header'))
    wire = 0.97 * a['raw']
    service = a['service']
    win = w*1024
    packet = min(m, 256)
    base = min(service, wire*packet/(packet+h))
    stalls = ((m-1)//win)*max(0, r-win/(1000*base))
    write = m/(1000*(t + m/(1000*base) + stalls))
    read_time = t+(s+2*h)/(1000*wire)
    ceilings = [wire*s/h, wire*s/(s+h), service, win/(1000*r),
                a['count']*s/(1000*read_time), a['slots']*s/(1000*read_time)]
    return dict(write=write, stalls=stalls, base=base, read=min(ceilings), limits=ceilings,
                need=math.ceil(min(ceilings[:4])*1000*read_time/s),
                knee=base*1000*r/1024, util=min(1,win/(1000*r*base)))


@lru_cache(None)
def graph(p, name):
    """Return directed edges, a balanced endpoint set, and deterministic shortest paths."""
    rows = 2**(int(math.log2(p))//2)
    cols = p//rows
    assert name in TOPO + ['Dual-plane'] and p in P_LIST
    extra = p//2+2 if name == 'Leaf-Spine' else (2 if name == 'Dual-plane' else int(name == 'Switch'))
    adj = [set() for _ in range(p + extra)]
    left = set(range(p//2))

    def connect(i, j):
        adj[i].add(j)
        adj[j].add(i)

    for i in range(p):
        if name == 'Ring':
            connect(i, (i+1) % p)
        elif name in ('Switch', 'Dual-plane'):
            for port in range(extra):
                connect(i, p+port)
        elif name == 'Leaf-Spine':
            leaf = p+i//2
            connect(i, leaf)
            connect(leaf, p+p//2+i%2)
            if i < p//2:
                left.add(leaf)
        elif name == 'Full Mesh':
            for j in range(i):
                connect(i, j)
        else:
            y, x = divmod(i, cols)
            if name == 'Torus' or x+1 < cols:
                connect(i, y*cols+(x+1)%cols)
            if name == 'Torus' or y+1 < rows:
                connect(i, ((y+1)%rows)*cols+x)
    if name in ('Mesh','Torus'):
        left = {i for i in range(p) if i%cols < cols//2}
    edges = [(i,j) for i,row in enumerate(adj) for j in sorted(row)]
    idx = {e:k for k,e in enumerate(edges)}
    routes = {}
    for i in range(p):
        seen = {i: ()}
        todo = deque([i])
        while todo:
            u = todo.popleft()
            for v in sorted(adj[u]):
                if v not in seen:
                    seen[v] = seen[u]+(idx[u,v],)
                    todo.append(v)
        for j in range(p):
            if i != j:
                if name == 'Leaf-Spine' and i//2 != j//2:
                    # Break equal-cost ties by the source's local port.
                    u, v, spine = p+i//2, p+j//2, p+p//2+i%2
                    routes[i,j] = (idx[i,u],idx[u,spine],idx[spine,v],idx[v,j])
                else:
                    routes[i,j] = seen[j]
    cut = sum(i in left and j not in left for i,j in edges)
    return dict(edges=edges, cut=cut, cols=cols, degree=[len(r) for r in adj[:p]],
                routes=routes, left=left)


def placement(p, mode):
    # Reserve capacity for runtime state. Non-routed weights are replicated in EP.
    if mode in EP:
        routed = E*C['expertParams']*C['moeLayers']
        params = C['moeParams']-routed+routed//p
    elif mode in DIT:
        params = C['ditParams']
    else:
        params = C['denseParams']/p
    return Q*params/2**30


def expert_draw(mode, trial):
    rng = random.Random(C['seed'] + trial)
    for _ in range(C['tokens'][mode]):
        pinned = 8 if mode == 'hot' and rng.random() < 0.5 else 0
        yield list(range(pinned))+rng.sample(range(pinned,E), K-pinned)


def traffic(p, mode, draws=None):
    """One phase. The logical cycle follows increasing rank IDs, including wrap-around."""
    m = C['tokens'][mode]
    counts = [0]*p
    if mode in EP:
        a = Counter()
        assert m % p == E % p == 0
        for token, experts in enumerate(draws):
            i = token % p
            for e in experts:
                j = e*p//E
                counts[j] += 1
                if i != j:
                    a[i,j] += H*Q
        assert sum(counts) == m*K
        return a, counts, 1
    if mode in DIT:
        chunk = math.ceil(m/p)
        amount, rounds = 2*chunk*C['hkv']*Q, p-1
    else:
        chunk = m
        amount, rounds = m*H*Q//p, 4*(p-1)
    return {(i,(i+1)%p):amount*rounds for i in range(p)}, [chunk]*p, rounds


def compute(p, mode, counts):
    # FLOP and compulsory weight reads. Time in microseconds.
    m = C['tokens'][mode]
    if mode in EP:
        params = (E//p+1)*C['expertParams']
        ops = 2*C['expertParams']*(max(counts)+m//p)
    elif mode in DIT:
        n = math.ceil(m/p)
        params = 2*H*(H+C['hkv'])+3*H*C['dit']['intermediate_size']
        ops = 2*n*params+4*H*n*n*p
    else:
        params = C['denseMatrix']/C['denseLayers']/p
        ops = 2*m*params
    return max(ops/(HW['tflops']*1e6), params*Q/(HW['hbm']*1000))


def route(g, a):
    loads = [0]*len(g['edges'])
    hops = 0
    for pair, amount in a.items():
        path = g['routes'][pair]
        hops = max(hops, len(path))
        for edge in path:
            loads[edge] += amount
    return loads, hops


def capacity(g, budget):
    if budget == 'edge':
        return HW['link'], [HW['link']*d for d in g['degree']]
    return HW['inject']/min(g['degree']), [HW['inject']]*len(g['degree'])


def endpoint(a, limits):
    send, recv = [0]*len(limits), [0]*len(limits)
    for (i,j),v in a.items():
        send[i] += v
        recv[j] += v
    return max(max(x,y)/b for x,y,b in zip(send,recv,limits))/1000


def evaluate(p, mode, name, a, counts, rounds, detail):
    g = graph(p,name)
    loads, hops = route(g,a)
    if mode in EP:
        back, reverse_hops = route(g,{(j,i):v for (i,j),v in a.items()})
    comp = compute(p,mode,counts)
    out = {}
    for budget in ['inj','edge']:
        b, caps = capacity(g,budget)
        port = endpoint(a,caps)
        net = max(loads)/(1000*b)
        serial = max(port,net)
        first = rounds*(HW['start']+hops*HW['hop'])+serial
        last = 0
        excess = serial-port
        if mode in EP:
            rev = max(port,max(back)/(1000*b))
            last = HW['start']+reverse_hops*HW['hop']+rev
            excess += rev-port
        hidden = min(first, 4*H*counts[0]**2*rounds/(HW['tflops']*1e6)) if mode in DIT else 0
        sync = HW['sync']
        total = comp+first+last-hidden+sync
        if detail:
            out[budget] = dict(t=total,comp=comp,first=first,last=last,hidden=hidden,sync=sync,
                               excess=excess,b=b,cut=b*g['cut'],port=port,serial=serial,
                               cross=sum(v for (i,j),v in a.items() if i in g['left'] and j not in g['left'])/(1000*first))
        else:
            out[budget] = total
    return out, loads


def architecture():
    """Scan physical resources independently of model fit or traffic.

    All dimensions are even. A 2-wide torus dimension uses one undirected
    edge per pair. Each balanced cut below is minimum for its graph family.
    Switches belong to the right half, except the left leaves of a two-tier fabric.
    """
    result = {}
    for name in TOPO + ['Dual-plane']:
        result[name] = []
        for p in P_LIST:
            g = graph(p, name)
            pairs = [(i,j) for i,j in g['edges'] if i < j]
            lengths = list(map(len, g['routes'].values()))
            ports = Counter(k for edge in pairs for k in edge if k >= p)
            r = dict(p=p, cols=g['cols'], left=sorted(g['left']), links=len(pairs),
                     low=min(g['degree']), high=max(g['degree']), switches=len(ports),
                     radix=max(ports.values(),default=0), mean=sum(lengths)/len(lengths),
                     diameter=max(lengths), cut=g['cut'])
            # Reuse the routing graph in the viewer. Only the new cases need edges.
            if name == 'Dual-plane' or (name == 'Full Mesh' and p > 16):
                r['pairs'] = pairs
            for budget in ('inj','edge'):
                rate, limits = capacity(g,budget)
                r[budget] = dict(rate=rate, bisect=rate*r['cut'], injection=sum(limits))
            result[name].append(r)
    return result


def eight_way():
    """One unit is a quarter of one sender's payload. Route only left to right."""
    result = {}
    for pattern in ('uniform', 'pair', 'hot'):
        matrix = [[1 if pattern == 'uniform' else 4 * (j == (7-i if pattern == 'pair' else 4))
                   for j in range(4,8)] for i in range(4)]
        traffic = {(i,j+4):n for i,row in enumerate(matrix) for j,n in enumerate(row) if n}
        networks = {}
        for name in ('Ring', 'Full Mesh', 'Switch'):
            g = graph(8,name)
            loads,_ = route(g,traffic)
            cross = [n for (i,j),n in zip(g['edges'],loads)
                     if i in g['left'] and j not in g['left']]
            networks[name] = dict(peak=max(loads), cross=cross)
        result[pattern] = dict(matrix=matrix, networks=networks)
    return result


def sweep():
    data = dict(config=C, topology={}, cases={}, architecture=architecture(), eight=eight_way())
    for mode in MODES:
        for trial in range(C['trials'] if mode in EP else 1):
            draws = list(expert_draw(mode,trial)) if mode in EP else None
            for p in P_LIST:
                weight = placement(p,mode)
                if weight+HW['reserve'] > HW['capacity']:
                    continue
                key = mode+str(p)
                a, counts, rounds = traffic(p,mode,draws)
                if not trial:
                    data['cases'][key] = dict(weight=weight, counts=counts, rounds=rounds,
                                              flows=[[i,j,v] for (i,j),v in sorted(a.items())], nets={})
                nets = data['cases'][key]['nets']
                for name in TOPO:
                    if name == 'Full Mesh' and p > 16:
                        continue
                    result, loads = evaluate(p,mode,name,a,counts,rounds,trial==0)
                    if not trial:
                        g = graph(p,name)
                        data['topology'][name+str(p)] = {k:g[k] for k in ('edges','cols','degree','cut')}
                        nets[name] = dict(loads=loads, **result)
                    if mode in EP:
                        for k,v in result.items():
                            nets[name][k].setdefault('samples',[]).append(v['t'] if not trial else v)
    for case in data['cases'].values():
        for net in case['nets'].values():
            for k in ('inj','edge'):
                r = net[k]
                if 'samples' in r:
                    samples = sorted(r.pop('samples'))
                    r['p99'] = samples[math.ceil(.99*len(samples))-1]
                    r['mean'] = sum(samples)/len(samples)
    return data


def outputs():
    yield 'parameters.json', json.dumps(C,indent=2)+'\n'
    a = C['linkDefault']
    checks = [dict(a,raw=b,window=w,size=m,latency=t,count=n,payload=s)
              for b,w,m,t,n,s in [(256,64,2**20,1,256,256),(512,1,64,4,1,64),
                                  (64,1024,2**26,.5,8192,4096),(128,128,4096,2,8,1024)]]
    yield 'link-check.json', json.dumps([[x,link(x)] for x in checks],indent=2)+'\n'
    yield 'results.js', 'const DATA = '+json.dumps(sweep(),separators=(',',':'))+';\n'


if __name__ == '__main__':
    for name, body in outputs():
        if '--check' in sys.argv:
            assert (HERE/name).read_text() == body, name
        else:
            (HERE/name).write_text(body)
        print(name, len(body))
