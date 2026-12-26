"""Physical, numerical and book-level invariants; no external modules required."""
import json
import math
import simulate as sim

d = json.loads((sim.HERE/'results.js').read_text().removeprefix('const DATA = ').strip()[:-1])
assert d['config'] == sim.C
assert (sim.C['denseParams'],sim.C['moeParams']) == (50416609280,501384950784)
assert sim.C['tokens']['video'] == 108256 and sim.C['tokens']['image'] == 3856
assert sim.placement(4,'hot') > 144 >= sim.placement(8,'hot')
a = sim.C['linkDefault']
assert sim.link(a)['need'] == 257
assert math.isclose(sim.link(a)['write'],64.4072137791)
assert sim.link(dict(a,size=64))['stalls'] == 0
for key, g in d['topology'].items():
    p = len(g['degree'])
    edges = set(map(tuple,g['edges']))
    assert len(edges) == len(g['edges'])
    assert all(i != j and (j,i) in edges for i,j in edges)
    if key.startswith('Leaf-Spine'):
        assert len(edges)==4*p and g['cut']==p//2 and set(g['degree'])=={1}
        for u in range(p,p+p//2+2):
            assert sum(i==u for i,j in edges)==(4 if u<p+p//2 else p//2)
        for (i,j),path in sim.graph(p,'Leaf-Spine')['routes'].items():
            assert len(path)==(2 if i//2==j//2 else 4)
            nodes=[i]
            for k in path:
                a,b=g['edges'][k]
                assert a==nodes[-1]
                nodes.append(b)
            assert nodes[-1]==j
            if len(path)==4:
                assert nodes[2]==p+p//2+i%2
    else:
        assert sum(g['degree']) == len(edges) - (p if key.startswith('Switch') else 0)
    if key.startswith('Ring'):
        assert g['cut']==2
    if key.startswith('Full'):
        assert len(edges)==p*(p-1) and g['cut']==p*p//4
    if key.startswith('Mesh'):
        assert g['cut']==p//g['cols']
    if key.startswith('Torus'):
        assert g['cut']==(2 if p>4 else 1)*p//g['cols']

assert sim.C['hkv']==6144
assert 128*sim.HW['inject']==32768
assert len(d['topology'])==33 and all('Leaf-Spine' in c['nets'] for c in d['cases'].values())
points = 0
for key, case in d['cases'].items():
    p = len(case['counts'])
    mode = key.rstrip('0123456789')
    m = sim.C['tokens'][mode]
    sent, received = [0]*p,[0]*p
    for i,j,v in case['flows']:
        assert i!=j and v>0
        sent[i]+=v
        received[j]+=v
    if mode in sim.EP:
        assert sum(case['counts'])==m*sim.K
        for i in range(p):
            local = m//p*sim.K - sent[i]//(sim.H*sim.Q)
            assert local>=0 and local+received[i]//(sim.H*sim.Q)==case['counts'][i]
    elif mode in sim.DIT:
        assert set(sent)=={2*sim.C["hkv"]*sim.Q*math.ceil(m/p)*(p-1)}
    else:
        assert set(sent)=={4*(p-1)*m*sim.H*sim.Q//p}
    for name, net in case['nets'].items():
        graph=sim.graph(p,name)
        assert len(net['loads'])==len(graph['edges'])
        balance=[0]*(1+max(max(pair) for pair in graph["edges"]))
        for (i,j),v in zip(graph['edges'],net['loads']):
            balance[i]+=v
            balance[j]-=v
        assert balance==[s-r for s,r in zip(sent,received)]+[0]*(len(balance)-p)
        for k in ('inj','edge'):
            z=net[k]
            assert z['cross']<=z['cut']+1e-8
            assert z['serial']*z['b']*1000>=max(net['loads'])-1e-4
            assert 0<=z['hidden']<=min(z['comp'],z['first'])
            assert math.isclose(z['t'],z['comp']+z['first']+z['last']-z['hidden']+z['sync'])
            if mode in sim.EP:
                assert z['p99']>0 and z['last']>0
            points+=1
for key, value in [('prefill8',3229.61455232),('decode8',79.176992),
                   ('uniform8',1066.108704),('hot8',1898.90833536)]:
    assert math.isclose(d['cases'][key]['nets']['Switch']['inj']['t'],value)
tp = d['cases']['prefill8']['nets']
for name, us in [('Switch',703.808), ('Leaf-Spine',708.288), ('Full Mesh',4830.336)]:
    assert math.isclose(tp[name]['inj']['first'],us)
for key, us in [('uniform8',1066.68), ('hot8',2054.12)]:
    assert round(d['cases'][key]['nets']['Switch']['inj']['p99'],2)==us
assert points==372
print('OK:',points,'operating points,',len(d['topology']),'graphs')

# Confirm the graph-based measurements independently, using closed forms.
from itertools import combinations
assert set(d['architecture']) == set(sim.TOPO + ['Dual-plane'])
for name, rows in d['architecture'].items():
    assert [x['p'] for x in rows] == sim.P_LIST
    for r in rows:
        p = r['p']
        n, m = r['cols'], p//r['cols']
        deg = 2 + (m>2) + (n>2)
        mesh_mean = ((m*m-1)/(3*m)+(n*n-1)/(3*n))*p/(p-1)
        # links, cut, mean, diameter, switches, maximum radix
        expected = {
            'Ring': (p, 2, p*p/(4*(p-1)), p//2, 0, 0),
            'Mesh': (2*p-m-n, m, mesh_mean, m+n-2, 0, 0),
            'Torus': (deg*p//2, m*(2 if n>2 else 1), (m+n)*p/(4*(p-1)), (m+n)//2, 0, 0),
            'Switch': (p, p//2, 2, 2, 1, p),
            'Full Mesh': (p*(p-1)//2, p*p//4, 1, 1, 0, 0),
            'Leaf-Spine': (2*p, p//2, 4-2/(p-1), 4, p//2+2, max(4,p//2)),
            'Dual-plane': (2*p, p, 2, 2, 2, p),
        }[name]
        for k, value in zip(('links','cut','mean','diameter','switches','radix'), expected):
            assert math.isclose(r[k],value), (name,p,k,r[k],value)
        edges = r.get('pairs') or [(i,j) for i,j in d['topology'][name+str(p)]['edges'] if i<j]
        assert len(edges) == r['links']
        endpoints = [sum(i in e for e in edges) for i in range(p)]
        assert (min(endpoints),max(endpoints)) == (r['low'],r['high'])
        for mode,rate in [('inj',256/min(endpoints)), ('edge',64)]:
            assert math.isclose(r[mode]['bisect'],r['cut']*rate)
            assert math.isclose(r[mode]['injection'],256*p if mode=='inj' else sum(endpoints)*rate)
        if p<=8:
            def cut(side):
                return sum((i in side)!=(j in side) for i,j in edges)
            switches=range(p,p+r['switches'])
            assert min(cut(set(a+b)) for a in combinations(range(p),p//2)
                       for k in range(len(switches)+1) for b in combinations(switches,k)) == r['cut']
print('OK: 42 topology sizes, both budgets and minimum cuts at 4 and 8 GPUs')

for pattern, peaks in [('uniform',(9,1,4)), ('pair',(8,4,4)), ('hot',(16,4,16))]:
    case = d['eight'][pattern]
    matrix = case['matrix']
    assert len(matrix)==4 and all(len(row)==4 and sum(row)==4 for row in matrix)
    assert list(map(sum,zip(*matrix))) == ([16,0,0,0] if pattern=='hot' else [4]*4)
    for name,peak in zip(('Ring','Full Mesh','Switch'),peaks):
        r = case['networks'][name]
        g = sim.graph(8,name)
        assert r['peak']==peak and len(r['cross'])==g['cut'] and sum(r['cross'])==16
        loads,_ = sim.route(g,{(i,j+4):n for i,row in enumerate(matrix) for j,n in enumerate(row)})
        assert max(loads)==peak
        delta = [0]*(1+max(max(edge) for edge in g['edges']))
        for (i,j),load in zip(g['edges'],loads):
            delta[i] += load
            delta[j] -= load
        assert delta[:4]==[4]*4 and delta[4:8]==[-sum(col) for col in zip(*matrix)] and not any(delta[8:])
assert d['eight']['uniform']['networks']['Ring']['cross']==[9,7]
print('OK: eight-GPU traffic, directed edge loads and cut conservation')
