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
