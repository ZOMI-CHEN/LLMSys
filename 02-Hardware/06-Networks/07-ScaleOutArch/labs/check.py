"""Run python3 check.py with Node.js 18+ on PATH. No third party packages."""
import json
import math
from pathlib import Path
import subprocess
from itertools import product
from collections import defaultdict, deque

here = Path(__file__).resolve().parent
# Test exactly the same model as the page, including infeasible choices.
query = r"""
const {physical,sizes,build,simulate,base,mix,service}=require('./model.js');
let topo=[],cases=[];
for(const k of [32,64,128]) for(const n of sizes) for(const r of [1,2,4])
for(const rate of [400,800]) for(const t of [0,1,2,3]){
 const p={...base,k,n,r,rate,t};topo.push([p,build(p)]);
}
for(const fab of [0,1,2]) for(const work of [0,1,2,3]) for(const r of [1,2,4])
for(const inj of [25,100]) for(const z of [0,25,50,100]) for(const local of [20,150]){
 const p={...mix,work,fab,r,inj,skew:z,rotate:z,burst:z/25+1,local};
 const q=simulate(p);delete q.D;delete q.edges;cases.push([p,q,service(p,q.time)]);
}
let networks=[];
for(const n of sizes) for(const t of [4,5,6]){
  const opts=t===6?[4,8,16,32].map(group=>({group})):[2,3].map(dim=>({dim}));
  for(const opt of opts){ const p={n,t,...opt};networks.push([p,physical(p)]); }
}
const cuts=topo.filter(([p])=>p.rate===400).map(([p])=>[p,physical(p)]);
const pd=[];
for(const r of [2,4]) for(const rotate of [0,100]) for(const fab of [0,1,2]){
  const v=simulate({...mix,work:2,burst:2,r,rotate,fab});
  pd.push([r,rotate,fab,v.time,v.upper,Math.max(0,...v.edges.up.map(e=>e.bytes))]);
}
console.log(JSON.stringify({topo,cases,networks,cuts,pd}));
"""
data = json.loads(subprocess.check_output(['node', '-e', query], cwd=here))


def check_topology(p, result):
    k, n, r = p['k'], p['n'], p['r']
    a = k // 2
    u = max(i for i in range(k) if (r+1)*i <= k)
    d = r*u
    t = p['t'] or (1 if n <= k else 2 if n <= k*d else 3)
    assert result['tier'] == t
    limit = [0, k, k*d, k*d*a][t]
    assert result['max'] == limit and result['ok'] == (n <= limit)
    if n > limit:
        return
    # Build actual per-leaf occupancies, including a partial last leaf/pod.
    size = k if t == 1 else d
    leaves = [min(size, n-j) for j in range(0, n, size)]
    pods = [sum(leaves[i:i+a]) for i in range(0,len(leaves),a)] if t == 3 else [n]
    assert max(leaves) + (u if t > 1 else 0) <= k
    assert max(pods) <= (a*d if t == 3 else limit)
    ns = len(pods)*u if t > 1 else 0
    nc = u*a if t == 3 else 0
    # Count links at the higher end and check endpoint-pair distances.
    ls = sum(math.ceil(pop/size)*u for pop in pods) if t > 1 else 0
    sc = nc*len(pods)
    assert (result['leaf'],result['spine'],result['core']) == (len(leaves),ns,nc)
    assert result['switches'] == len(leaves)+ns+nc
    assert (result['ls'],result['sc'],result['links']) == (ls,sc,n+ls+sc)
    assert result['used'] == n+2*(ls+sc) <= k*result['switches']
    hops = n*(n-1)+2*sum(l*(n-l) for l in leaves)+2*sum(m*(n-m) for m in pods)
    assert math.isclose(result['avg'],hops/n/(n-1))
    assert result['worst'] == 1+2*(len(leaves)>1)+2*(len(pods)>1)
    assert math.isclose(result['remote'],p['rate']*0.9/(8*r))


def graph_check(k, r):
    # Exhaustive BFS on small, complete three-tier graphs.
    a, u = k//2, k//(r+1)
    graph = defaultdict(set)
    hosts = []
    def connect(x,y):
        graph[x].add(y)
        graph[y].add(x)
    for p, i, j in product(range(k),range(a),range(u)):
        connect(('leaf',p,i),('agg',p,j))
        connect(('agg',p,j),('core',j,i))
        for b in range(r):
            h = ('host',p,i,j,b)
            hosts.append(h)
            connect(h,('leaf',p,i))
    assert max(map(len, graph.values())) <= k
    for h in hosts:
        dist = {h:0}
        queue = deque([h])
        while queue:
            v = queue.popleft()
            for w in graph[v]:
                if w not in dist:
                    dist[w] = dist[v]+1
                    queue.append(w)
        for j in hosts:
            if h != j:
                assert dist[j] == (6 if h[1]!=j[1] else 4 if h[2]!=j[2] else 2)


def check_traffic(p, q, service):
    # Symmetry yields an independent closed form (per-source payload b).
    w,f,r = p['work'],p['fab'],p['r']
    skew = p['skew']/100
    if w == 0:
        b = 6*8*2**20*1.5
    elif w == 1:
        b = 256*16*6144*2*3/4
    else:
        b = (2244.5 if w==2 else 1824)*2**20*p['burst']/4
    cross = [0,.75,p['rotate']/100,p['rotate']/100][w]
    total = b*(16 if w<2 else 8)
    assert math.isclose(q['volume'],total)
    assert math.isclose(q['cross'],cross*total)
    assert math.isclose(q['upper'],total*[1,cross,0][f])
    peak = 1+3*skew if w==1 else 1
    # At the hottest rail, 3 of 4 source slots use spine links.
    active = 1 if w<2 else 0.5  # Only two P/D senders on each rail
    ratio = [max(r,peak), max(peak,cross*peak*r*active), 1][f]
    net = b*max(100/p['inj'],ratio)/45e9
    relay = b*cross*peak/(p['local']*1e9) if f==2 else 0
    for key,value in [('wan',net),('relay',relay),('time',net+relay),
                      ('bound',max(net,relay)),('bw',total/(net+relay)/1e9),('knee',100/ratio)]:
        assert math.isclose(q[key], value), (key,p,value,q[key])
    assert q['switches'] == 4+(0 if f==2 else 4/r)
    assert q['links'] == 16+4*(q['switches']-4)
    assert q['ports'] == 2*q['links']-16
    if w>=2:
        assert service['stable'] == (net+relay<=.1)
        assert service['good'] == 2*min(p['burst'],math.floor(.03*p['burst']/(net+relay)))


def cabinets():
    # NVIDIA H100 Fig. 5, Table 4; GB200 Figs. 9-10, Table 3; Rubin Table 3.
    for su,n,l,s,host,cables in [(1,31,8,4,252,256),(2,63,16,8,508,512),
                                 (3,95,24,16,764,768),(4,127,32,16,1020,1024)]:
        assert 32*su-1 == n and 8*n+4 == host and 32*l == cables <= 64*s
    assert 8*18*4 == 32*9*2 == 576
    for su,gpu,l,s,c in [(2,1152,64,48,18),(4,2304,128,96,36),
                         (8,4608,256,192,72),(16,9216,512,384,144)]:
        assert gpu == 576*su == l*18 == l*6*3 == s*8*3 == s*24 == c*64
        assert c%6 == 0 and l+s+c == 65*su
    for su,n,l,s,links in [(1,64,8,4,512),(2,128,16,8,1024),(4,256,32,16,2048),
                           (8,512,64,32,4096),(16,1024,128,64,8192)]:
        assert links == n*8 == l*64 == s*128 == su*512


def gb200_routes():
    """Full 16-SU fabric, no UFM or NVLink. Count switch paths, not parallel cables."""
    graph = defaultdict(dict)

    def connect(a, b, count=1):
        assert b not in graph[a]
        graph[a][b] = graph[b][a] = count

    for su, rail in product(range(16), range(4)):
        for rack in range(8):
            leaf = ('leaf', su, rail, rack)
            for tray in range(18):
                connect(('nic', su, rail, rack, tray), leaf)
            for pos in range(6):
                connect(leaf, ('spine', su, rail, pos), 3)
        for pos, member in product(range(6), range(24)):
            connect(('spine', su, rail, pos), ('core', pos, member))

    assert len(graph) == 9216 + 1040
    assert sum(sum(v.values()) for v in graph.values()) == 2 * 27648
    for vertex, edges in graph.items():
        assert sum(edges.values()) == dict(nic=1, leaf=36, spine=48, core=64)[vertex[0]]

    src = ('nic', 0, 0, 0, 0)
    distance, paths = {src: 0}, {src: 1}
    queue = deque([src])
    while queue:
        u = queue.popleft()
        for v in graph[u]:
            if v not in distance:
                distance[v], paths[v] = distance[u] + 1, 0
                queue.append(v)
            if distance[v] == distance[u] + 1:
                paths[v] += paths[u]
    assert len(distance) == len(graph)
    for su, rail, rack, tray in product(range(16), range(4), range(8), range(18)):
        dst = ('nic', su, rail, rack, tray)
        if dst == src:
            continue
        expected = (5, 144) if su or rail else (3, 6) if rack else (1, 1)
        assert (distance[dst]-1, paths[dst]) == expected, dst


def check_networks():
    """Construct small graphs independently, checking distances and explicit cuts."""
    for cfg, v in data['networks']:
        n, t = cfg['n'], cfg['t']
        a = cfg.get('group', 0)
        if t == 6:
            p = a//2
            g, tail = divmod(n, a*p)
            assert v['ok'] == (not tail and not g%2 and 2 <= g <= a*p)
        else:
            assert v['ok'] == (t == 4 or n >= 4**cfg['dim'])
        if not v['ok']:
            continue
        edges = defaultdict(set)

        def wire(i, j):
            edges[i].add(j)
            edges[j].add(i)

        if t == 6:
            assert v['cut'] == g*g//4
            assert v['links'] == n+g*a*(a-1)//2+g*(g-1)//2
            assert v['ports'] == v['links']*2-n
            if n > 1024:
                continue
            for group in range(g):
                for i in range(a):
                    r = group*a+i
                    for j in range(i):
                        wire(r, group*a+j)
                    for j in range(p):
                        wire(r, g*a+r*p+j)
                for delta in range(1, g):
                    other = (group+delta)%g
                    wire(group*a+(delta-1)%a, other*a+(g-delta-1)%a)
            endpoints = range(g*a, g*a+n)
            side = {i for i in edges if i < g*a//2 or g*a <= i < g*a+n//2}
        else:
            shape = v['shape']
            assert math.prod(shape) == n and len(shape) == cfg['dim']
            assert max(shape) <= 2*min(shape) and all(q%2 == 0 for q in shape)
            assert v['links'] == sum(n if t == 5 else n-n//q for q in shape)
            assert v['ports'] == 2*v['links']
            if n > 512:
                continue
            endpoints = list(product(*(range(q) for q in shape)))
            for u in endpoints:
                for i, q in enumerate(shape):
                    if t == 5 or u[i]+1 < q:
                        wire(u, u[:i]+((u[i]+1)%q,)+u[i+1:])
            side = {u for u in endpoints if u[0] < shape[0]//2}
        assert len(side.intersection(endpoints)) == n//2
        assert v['cut'] == sum(len(edges[u]-side) for u in side)
        assert math.isclose(v['cutTb'], v['speed']*v['cut']/1000)
        assert max(map(len, edges.values())) <= v['radix']
        assert sum(map(len, edges.values())) == 2*v['links']
        total = diameter = 0
        for src in endpoints:
            q, dist = deque([src]), {src: 0}
            while q:
                u = q.popleft()
                for dest in edges[u]:
                    if dest not in dist:
                        dist[dest] = dist[u]+1
                        q.append(dest)
            total += sum(dist[u] for u in endpoints)
            diameter = max(diameter, max(dist.values()))
        assert diameter == v['diameter']
        assert math.isclose(total/(n*(n-1)), v['avgLinks'])

    # For a non-blocking Clos a balanced permutation saturates the endpoint cut.
    # Check oversubscribed leaves using an independent per-leaf partition DP.
    for cfg, v in data['cuts']:
        n = cfg['n']
        if not v['ok']:
            continue
        if cfg['r'] == 1 or v['tier'] == 1:
            assert v['cut'] == n//2
        elif n <= 512:
            best = {0: 0}
            for start in range(0,n,v['d']):
                size = min(v['d'],n-start)
                new = {}
                for count, cost in best.items():
                    for x in range(min(size,n//2-count)+1):
                        val = cost+min(x, size-x+v['u'])
                        new[count+x] = min(new.get(count+x,n), val)
                best = new
            assert best[n//2] == v['cut']


if __name__ == '__main__':
    check_networks()
    for r, rotate, fab, time, upper, peak in data['pd']:
        shard = 2244.5 * 2**20 * 2 / 4
        sources = [4, 2 if rotate else 0, 0][fab]
        assert upper == (8*shard if sources else 0)
        assert peak == sources*shard/(4/r)
        extra = shard/150e9 if fab == 2 and rotate else 0
        assert math.isclose(time, max(shard,peak)/45e9+extra)
    print('12 P/D placement and uplink cases passed.')
    print(len(data['networks']), 'grid and Dragonfly settings,',len(data['cuts']),'Clos cut settings checked.')
    for case in data['topo']:
        check_topology(*case)
    for case in data['cases']:
        check_traffic(*case)
    for k,r in [(4,1),(6,2),(8,1),(10,4)]:
        graph_check(k,r)
    cabinets()
    gb200_routes()
    print(len(data['topo']), 'topology settings,', len(data['cases']),
          'traffic settings, 4 small BFS graphs, 9215 GB200 destinations and 3 reference architectures passed.')
