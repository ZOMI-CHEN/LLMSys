"""Run python3 verify.py in a checkout with Node.js 18+; no network required."""
from pathlib import Path
import sys
import json
import math
import subprocess
import re
sys.dont_write_bytecode = True
from spec import inputs, backbone, evaluate

root = Path(__file__).resolve().parent
assert (root/'spec.js').read_text() == inputs()
model = evaluate(backbone('moe'))
Pe = 3*6144*2176
assert Pe == model['backbone']['expert_params'] == 40108032
total = model['backbone_params_including_ngram_projection']
fixed = total-48*256*Pe
assert fixed == 8537453568 and fixed+48*16*Pe == model['nominal_active_backbone_params']
assert Pe//128*66 == 20680704
assert 4*39062500*512 == model['ngram']['table_params']
assert model['ngram']['lookup_elements_per_token']*2 == 4096
assert model['ngram']['projection_params'] == 2048*6144
assert math.ceil(1122/128)*128 == 1152 and Pe//4096 == 9792
assert Pe/(6144*4)==1632
assert math.isclose((1-(15/16)**32)*48*Pe*256/1e9,430.35996117504135)
article=(root.parent/'main.md').read_text()
snippets=re.findall(chr(96)*3+r'python\n(.*?)\n'+chr(96)*3,article,re.S)
assert len(snippets)==1
assert not subprocess.check_output([sys.executable,'-c',snippets[0]],text=True)
program='\n'.join((root/f).read_text() for f in ['spec.js','mixtral.js','model.js'])
raw=subprocess.check_output(['node','-'],text=True,input=program+'''
const assert=require('node:assert/strict');
const p={model:'moe',dtype:'FP8',hbm:180,cards:1024,growth:25,storage:800,dpu:40,out:160,up:400,local:24,copy:64,busy:0,core:25600,goal:50};
for(const early of [true,false]){
 const z=coreTraffic(501.384950784,early);
 assert.equal(z.unique,2048);
 assert.equal(z.copies,early?7:1792);
 assert.equal(z.rounds.length,11);
 z.rounds.forEach((r,i)=>assert.equal(r.cross+r.local,2**i));
 assert.equal(z.rounds.reduce((n,r)=>n+r.local,0),early?2040:255);
}
for(const [busy,core,plain,aware] of [[0,25600,73.95,48.26],[50,25600,100.28,82.73],[0,163840,48.26,48.26]]){
 const q={...p,cards:16384,busy,core};
 assert.equal(+distribution(q,'plain').t.toFixed(2),plain);
 assert.equal(+distribution(q,'p2p').t.toFixed(2),aware);
}
const loads=[];
for(const cards of sizes)for(const model of Object.keys(models))for(const dtype of Object.keys(bytes))
 for(const growth of [12.5,25,50,100,200])for(const expand of [true,false])for(const method of methods){
  const d=distribution({...p,cards,growth,dtype,model},method,expand);
  loads.push({cards,model,dtype,growth,expand,method,...d});
 }
Object.assign(p,{nodes:2,hot:16,keep:128,source:'DDR',link:48,out:32,up:200,us:4,base:20});
const trace=routes('zipf',32);
assert.deepEqual(trace,routes('zipf',128).map(r=>r.slice(0,32)));
const results=policies.map(m=>expert(p,m,trace));
for(const [batch,active,t,ok,rate] of [[32,314.68,29.37,64,1089.43],[64,405.79,37.92,64,1687.97],[128,467.28,54.99,0,0]]){
 const h=expert(p,'hot',routes('zipf',batch));
 for(const [x,y] of [[h.workingGB,active],[h.t,t],[h.passed,ok],[h.goodput,rate]])assert.equal(+x.toFixed(2),y);
 const middle=expert({...p,goal:t},'hot',routes('zipf',batch));
 assert(middle.passed>0&&middle.passed<64);
 assert(Math.abs(middle.goodput-1000*batch*middle.passed/(64*h.t))<1e-7);
}
let cases=0;
for(const nodes of [2,4,8])for(const dtype of Object.keys(bytes))for(const mode of ['zipf','uniform'])
 for(const batch of [1,4,8,16,32,64,128]){
  const seq=routes(mode,batch);
  const q={...p,nodes,dtype};
  const ep=expert(q,'ep',seq),full=expert(q,'full',seq);
  assert.equal(full.so,0);assert.equal(ep.t,expert({...q,keep:256},'off',seq).t);
  assert.equal(ep.stored,full.stored/nodes);
  for(const source of ['remote','DDR'])for(const keep of [0,128,256]){
   const a=expert({...q,source,keep},'off',seq);
   assert.equal(a.self+a.away+a.near,48*batch*16);
   assert.equal(a.so,ep.so);assert.equal(a.su,ep.su);
   assert.equal(a.stored,ep.stored*keep/256);
   assert.equal(source==='remote'?a.local:a.sf,0);
   assert(a.t>=ep.t);cases++;
  }
 }
console.log(JSON.stringify({mixtral,loads,results,trace,cases}));
''')
data=json.loads(raw)
for d in data['loads']:
    w={'dense':50416609280,'moe':total}[d['model']]*{'FP8':1,'BF16':2,'INT4':.5}[d['dtype']]/1e9
    n=d['cards']//8
    k=math.ceil(n*d['growth']/100) if d['expand'] else n
    assert d['k']==k and d['ok']==(w<=680)
    m=d['method']
    if m in ('p2p','plain'):
        r,live=0,n if d['expand'] else 1
        while live<k+(n if d['expand'] else 0):
            live*=2
            r+=1
        assert r==d['rounds']
        assert math.isclose(d['sf']+d['so']+d['su'],2*k*w)
        expected=(0 if d['expand'] else w/40)+r*w/160+w/400
        domain_bits=0 if d['expand'] else max(0,r-8)
        start=0 if m=='p2p' else 8
        sends=[2**i for i in range(start,start+domain_bits)]
        assert math.isclose(d['crossGB'],sum(sends)*w)
        expected+=sum(max(0,c*w/25600-w/160) for c in sends)
    else:
        cached=m=='cache'
        assert math.isclose(d['sf'],0 if cached else 2*k*w)
        assert not d['so'] and math.isclose(d['su'],w*k if cached else 0)
        read=w/24 if cached else max(2*k*w/800,2*w/40)
        dma={'gds':0,'cache':w/64,'shared':2*w/64}[m]
        end=0
        for i in range(1,9):
            end=max(end,read*i/8)+dma/8
        expected=end+(w/400 if cached else 0)
    assert math.isclose(expected,d['t'])
print('PASS',len(data['loads']),'distribution schedules,',data['cases'],'offload cases')
from collections import Counter
for policy,d in zip(['full','ep','hot','off'],data['results']):
    totals=Counter()
    steps=[]
    load=[]
    distinct=[]
    for step in data['trace']:
        before=totals.copy()
        send=[Counter(),Counter()]
        recv=[Counter(),Counter()]
        work=Counter()
        missing=set()
        for r,ids in enumerate(step):
            assert len(set(ids))==len(ids)==16
            src=r%16
            for eid in ids:
                dest=eid%16
                if policy=='full' or (policy=='hot' and eid<16):
                    dest=(src//8)*8+eid%8
                if policy=='off' and eid>=128:
                    missing.add(eid)
                work[dest]+=1
                if dest==src:continue
                net=int(src//8==dest//8)
                send[net][src]+=1
                recv[net][dest]+=1
        for i,(key,rate) in enumerate([('so',32),('su',200)]):
            totals[key]+=sum(send[i].values())*24576/1e9
            totals['t'+key[1]]+=max([0,*send[i].values(),*recv[i].values()])*24576/1e6/rate
        totals['compute']+=max(work.values())*.004
        totals['local']+=len(missing)*Pe/1e9
        totals['tl']+=max(Counter(e%16//8 for e in missing).values(),default=0)*Pe/1e6/48
        steps.append(20+48*sum(totals[k]-before[k] for k in ('tl','compute','to','tu')))
        distinct.append(len(set().union(*step)))
        load.append(max(work.values())/(sum(work.values())/16))
    assert all(math.isclose(a,b) for a,b in zip(steps,d['latency']))
    assert math.isclose(sum(distinct)*48*Pe/64/1e9,d['workingGB'])
    assert math.isclose(sum(load)/64,d['skew'])
    passed=sum(t<=50 for t in steps)
    assert passed==d['passed'] and math.isclose(32000*passed/sum(steps),d['goodput'])
    for key,x in totals.items():assert math.isclose(x*48/64,d[key])
    assert math.isclose(d['t'],20+sum(totals[k] for k in ('tl','compute','to','tu'))*48/64)
    print(policy,round(d['stored'],3),'GB',round(d['t'],4),'ms')
assert [round(d['t'],2) for d in data['results']]==[28.81,31.19,29.37,1308.38]
cache=list(reversed(range(4)))
hits=0
for i,pair in enumerate(data['mixtral']):
    assert len(set(pair))==2 and 0<=min(pair)<=max(pair)<8
    if i>=16:hits+=len(set(cache)&set(pair))
    for e in pair:
        if e in cache:cache.remove(e)
        cache=(cache+[e])[-4:]
assert len(data['mixtral'])==64 and hits==46
print('PASS article snippets and 64 Mixtral positions')
# Lay out one real-size expert in a seekable file. Use its absolute offset
# in the 256-expert tensor without materializing the preceding experts.
import tempfile
import struct
d, f, e = 6144, 2176, 37
off = e*d*f
with tempfile.TemporaryFile() as file:
    file.seek(off)
    for row in range(d):
        file.write(bytes((row+col*11)%256 for col in range(256))*(f//256)+
                   bytes((row+col*11)%256 for col in range(f%256)))
    assert file.tell()==(e+1)*d*f
    for row in (0,1,3072,d-1):
        chunks=[]
        for rank in range(4):
            file.seek(off+row*f+rank*(f//4))
            chunks.append(file.read(f//4))
        assert b''.join(chunks)==bytes((row+col*11)%256 for col in range(f))
# INT4 group-interleaved row with two scale bytes and tail padding.
stride=math.ceil((f//128*66)/128)*128
packed=bytearray(stride)
for group in range(f//128):
    for j in range(64):
        packed[group*66+j]=((group+2*j)&15)|(((group+2*j+1)&15)<<4)
    struct.pack_into('<H',packed,group*66+64,group+1)
for col in range(f):
    group,k=divmod(col,128)
    assert (packed[group*66+k//2]>>(4*(k%2)))&15==(group+k)&15
    assert struct.unpack_from('<H',packed,group*66+64)[0]==group+1
assert [i*(f//4)%128 for i in range(4)]==[0,32,64,96]
# Table IDs are part of a row key. Check gather, HBM hits and page amplification.
for spacing,expected_pages in [(1,20),(4,80)]:
    ids=[(j,(t%24)*spacing) for t in range(32) for j in range(4)]
    needed=list(dict.fromkeys(ids))
    hits=set(needed[:16])
    rows=[key for key in needed if key not in hits]
    pages={(j,r//4) for j,r in rows}
    assert (len(ids),len(needed),len(rows),len(pages))==(128,96,80,expected_pages)
    staged={key:k for k,key in enumerate(rows)}
    assert [key if key in hits else rows[staged[key]] for key in ids]==ids
print('PASS file offsets, 4 TP slices, INT4 unpack, scale offsets and 4-table gather')

# Independent layout and route checks on editable draw.io files.
from xml.etree import ElementTree as ET
def owners(layer, expert):
    for rack in range(1,65):
        if (rack-1)//16 != (layer-1)//12:
            continue
        for node in range(2):
            for tp in range(2):
                yield (rack,node,2*(expert%4)+tp,(rack-1)%4*2+node)
assert set(owners(12,37))=={(r,n,g,s) for g in (2,3) for r in range(1,17)
                             for n in range(2) for s in [((r-1)*2+n)%8]}
assert (6,0,2,2) in set(owners(12,37))
assert 4*4*2*32==1024 and Pe*2//2//8==5013504
assert len(set().union(*(set(owners(l,e)) for l in (1,13,25,37) for e in range(4))))==1024
paths={
    'fabric-map':['pool0 D1 S1 L1 R6','R6 C1.0 P5 C3.0 R38'],
    'train-path':['pool0 D1 S1 L1 R6','pool2 D3 S3 L5 R38','R6 C1.0 P5 C3.0 R38'],
    'refit-path':['R6 L1 S1 D2 pool1 D2 S3 L5 R38','R6 C1.0 P5 C3.0 R38'],
    'deploy-path':['pool0 D1 S1 L1 R6','R6 C1.0 P5 C3.0 R38','R6 C1.0 P2 C2.0 R22','R38 C3.0 P11 C4.0 R54'],
    'expert-path':['pool3 D4 S3 L5 R38','R6 C1.0 P5 C3.5 R38'],
    'core-path':['u1 leaf0 sp0 core3 sp7 leaf14 u57','u57 leaf14 sp7 leaf15 u61'],
}
for name,lines in paths.items():
    cells=ET.parse(root.parent/'images'/(name+'.drawio')).findall('.//mxCell')
    ids={c.get('id') for c in cells}
    if name!='core-path':
        assert {f'R{i}' for i in range(1,65)}<=ids
        assert {f'C{i}.{j}' for i in range(1,5) for j in range(8)}<=ids
        assert {f'P{i}' for i in range(1,17)}<=ids
    else:
        assert {f'u{i}' for i in range(1,65)}<=ids
    seen=set()
    for edge in cells:
        if edge.get('edge')!='1':continue
        src,dst=edge.get('source'),edge.get('target')
        assert src in ids and dst in ids
        style=edge.get('style')
        if 'opacity=' in style:continue
        color='#bc5600' if src.startswith(('D','S','L','pool')) or dst.startswith(('D','S','L')) else '#0758be'
        assert 'strokeColor='+color in style
        if 'endArrow=block' in style:seen.add((src,dst))
        if 'startArrow=block' in style:seen.add((dst,src))
    expected=set()
    for path in lines:
        chain=path.split()
        expected.update(zip(chain,chain[1:]))
        if name=='train-path' or (name=='expert-path' and chain[0]=='R6'):
            expected.update(zip(chain[1:],chain))
    assert seen==expected,(name,seen^expected)
    assert article.count('](images/'+name+'.png)')==1
print('PASS training placement and directed payload paths in six cluster diagrams')
