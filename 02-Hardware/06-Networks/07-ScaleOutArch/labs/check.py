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
const {sizes,build,simulate,base,mix,service}=require('./model.js');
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
console.log(JSON.stringify({topo,cases}));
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


if __name__ == '__main__':
    for case in data['topo']:
        check_topology(*case)
    for case in data['cases']:
        check_traffic(*case)
    for k,r in [(4,1),(6,2),(8,1),(10,4)]:
        graph_check(k,r)
    cabinets()
    print(len(data['topo']), 'topology settings,', len(data['cases']),
          'traffic settings, 4 BFS graphs and 3 reference architectures passed.')
