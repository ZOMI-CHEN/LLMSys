"""From a checkout run python3 verify.py with Node available on PATH."""
import json
from pathlib import Path
import math
import subprocess
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[3] / "scripts"))
from llmsys_common import backbone, cache_components, load_config

# Cross-check against the locked workload estimator, not the UI constants.
js = """
const k = require('./model.js');
const caps = [];
for(const model of ['dense','moe','full'])
for(const length of k.lengths)
for(const n of [1,3,32,128])
for(const share of [0,43,100])
for(const tail of [0,1,63])
for(const block of [4,16,256]){
 const p={...k.cap,model,length,n,share,tail,block,mirror:n%2,buffer:256};
 caps.push([p,k.capacity(p)]);
}
const test=p=>k.simulate({...k.perf,...p});
const over=k.capacity({...k.cap,model:'dense',length:256,hbm:16});
console.log(JSON.stringify({caps,over,grid:k.sweep(k.perf),cost:k.cost(),one:test({n:1}),
  closed:[8,16].map(n=>test({n})),
  miss:test({tpot:11}),noSolution:k.cost({...k.perf,length:8,fixed:100}).threshold===Infinity}));
"""
data=json.loads(subprocess.check_output(["node","-e",js],cwd=here))
# Hold the effective link at 24 GB/s. More clients raise throughput but miss the TTFT target.
light, busy = data["closed"]
assert [light["good"], busy["good"]] == [2048, 81]
assert [round(row["goodput"], 2) for row in (light, busy)] == [11.52, 0.50]
assert busy["throughput"] > light["throughput"] and busy["meanWait"] > 600
assert data["over"]["activeLimit"]==0 and data["over"]["active"]>data["over"]["device"]
for p,a in data["caps"]:
    m=backbone("dense" if p["model"]=="dense" else "moe")
    if p["model"]=="full":
        m["attention"]["indexer"]["sharing_group"]=1
    def size(s):
        return sum(cache_components(m,s,1,"bf16").values())
    s=p["length"]*1024+p["tail"]
    n,b=p["n"],p["block"]
    common=s*p["share"]//(100*b)*b
    assert a["logical"]==n*size(s)
    assert a["saved"]==(n-1)*(size(common)-size(0))
    page=size(math.ceil(s/b)*b)
    assert a["allocated"]==n*page-a["saved"]==a["unique"]+a["holes"]
    assert a["cluster"]==sum(a[k] for k in ("device","host","disk","pool"))
    assert a["cluster"]==a["allocated"]*(1+p["mirror"])+p["buffer"]*1024**2
    assert a["active"]==page and a["device"]>=page
    for key,tier in (("device","hbm"),("host","host"),("disk","ssd")):
        assert a[key]<=p[tier]*1024**3
    assert (a["activeLimit"] is None or n<=a["activeLimit"])==(a["allocated"]<=p["hbm"]*1024**3)

v=load_config("llmsys-video")
assert v["default"]["steps"]==30 and v["vae"]["latent_channels"]==16
assert 30*90*160*16*2==13824000
assert load_config("llmsys-world")["dynamics"]["state_dim"]==1024
sparse=cache_components(backbone("moe"),32768,1,"bf16",selected_history=True)
assert sum(sparse.values())==204*1024**2
d=sum(cache_components(backbone("moe"),32768,1,"bf16").values())
assert d==data["cost"]["bytes"]==1912602624
assert math.isclose(data["cost"]["threshold"],d/(.335*1e9))
assert data["noSolution"] and data["miss"]["good"]==0
assert math.isclose(data["one"]["p99"],35+d/24e6)

# Independent event simulation. Heap queues replace the JS rotating slots.
from heapq import heapify, heapreplace
def run(n, route, bw):
    seed=7606
    def wait():
        nonlocal seed
        seed=(1664525*seed+1013904223)%(2**32)
        return -250*math.log((seed+.5)/2**32)
    service=[350,0,d/48e6,d/12e6,d/(bw*1e6)][route]
    delay=[0,.2,2,5,15][route]
    ready=[wait() for _ in range(n)]
    heapify(ready)
    servers=[0.]*(4 if route==0 else 1)
    samples=[]
    for i in range(2304):
        t=ready[0]
        finish=max(t+delay,servers[0])+service
        heapreplace(servers,finish)
        end=finish+20+31*8
        heapreplace(ready,end+wait())
        if i==255: start=end
        if i>=256: samples.append(finish+20-t)
    samples.sort()
    good=sum(t<=600+1e-8 for t in samples)
    return dict(good=good,p50=samples[1023],p99=samples[2027],goodput=good*1000/(end-start))
for row in data["grid"]:
    for i,stats in enumerate(row["results"]):
        for key,value in run(row["n"],i,24).items():
            assert math.isclose(stats[key],value,abs_tol=1e-6)
    for bw,cell in zip([2,4,6,8,12,16,24,32,48,64,96,128],row["cells"]):
        r=run(row["n"],4,bw)
        base=row["results"][0]
        assert math.isclose(cell["delta"],r["goodput"]-base["goodput"],abs_tol=1e-6)
        assert cell["faster"]==(r["p50"]<base["p50"]-1e-8)
print(len(data["caps"]),"capacity cases, 40 path comparisons and 96 heatmap cells passed")

# Check the UI's independent accounting against both locked configurations.
from estimate_decode_workload import estimate

work = """
const w=require('./workload.js');
const points=[];
for (const model of ['dense','moe','full'])
for (const b of [1,4,16,64,128])
for (const s of [1024,2048,32768,131073])
  points.push([model,b,s,w.batch(model,b,s,20)]);
const compare=[48,64].map(limit=>w.run(2,{...w.defaults,limit,load:4,net:192}));
console.log(JSON.stringify({points,compare,grid:w.sweep(),loads:w.loads,
  pd:w.prepare([0,1],w.defaults),single:[0,1,2].map(i=>w.run(i,w.defaults,1))}));
"""
report=json.loads(subprocess.check_output(["node","-e",work],cwd=here))
for model,b,s,r in report["points"]:
    c=backbone("dense" if model=="dense" else "moe")
    if model=="full":
        c["attention"]["indexer"]["sharing_group"]=1
    v=estimate(c,b,s,"bf16","bf16")
    assert math.isclose(v["weight_bytes_expected"],r["weights"],abs_tol=1e-3), (model,b,s,v["weight_bytes_expected"],r["weights"])
    assert v["kv_read_bytes"]==r["history"]
    assert v["kv_read_bytes"]+v["state_read_bytes"]==r["read"]
    assert v["kv_write_bytes"]+v["state_write_bytes"]==r["write"]
    assert sum(cache_components(c,s,b,"bf16").values())==r["state"]
    assert math.isclose(r["rate"],r["read"]/20e6)
for idx,results in enumerate(report["grid"]):
    cards=[1,4,1024][idx]
    for rate,r in zip(report["loads"],results):
        assert r["gpus"]==cards and r["offered"]==cards*rate
        assert r["issued"]==640*128 and 0<=r["good"]<=640
        assert 1<=r["mean"]<=r["maxB"]<=r["limit"]==[4,32,64][idx]
        assert math.isclose(r["gp"],r["good"]*(64 if idx==2 else 1)*1000/r["end"])
        assert math.isclose(r["gp"],r["per"]*cards)
        assert math.isclose(r["tokens"],r["per"]*128)
# A single request exercises queue-free prefill, PD and all 128 decode ages.
prefix=896*2**20
for idx,r in enumerate(report["single"]):
    delay=[64,prefix/48e6+16,(prefix+2**30)/96e6+16][idx]
    bw=1e9 if idx==0 else 3.2e9
    fixed=.45 if idx==0 else 1.2
    times=[fixed+(7e9+2**30+n*131072)/bw for n in range(1,129)]
    assert math.isclose(r["p99"],delay+times[0])
    assert math.isclose(r["tail"],sum(times[1:])/127)
    assert math.isclose(r["end"],delay+sum(times))
for i,t in enumerate(report["pd"]):
    assert math.isclose(t,prefix/96e6+16*(1+i)+2**30/96e6)
lo,hi=report["compare"]
assert lo["good"]==563 and hi["good"]==390
assert lo["p99"]>600>hi["p99"] and lo["tail"]<20<hi["tail"]
print(len(report["points"]),"batch cases, 33 open-loop points, service times and SLO tradeoff passed")

# Physical payload conservation and an independent FCFS event simulation.
extra="""
const w=require('./workload.js'),res=[];
for (const m of ['dense','moe','full'])
for (const b of [1,8,64])
for (const s of [1024,2048,32768,32771])
for (const a of [5,25,100])
for (const hit of [0,75,100])res.push([m,b,s,a,hit,w.residency(m,b,s,a,hit)]);
const p={...w.defaults,net:16,load:.5};
const traces=w.modes.map((_,mode)=>w.prepare(Array.from({length:640},(_,i)=>125*i),{...p,mode}));
const paired=[{mode:3,shareIO:0},{mode:3,shareIO:100},{mode:1,ratio:1,unpack:0}].map(o=>w.run(2,{...p,...o}));
console.log(JSON.stringify({res,traces,paired,rows:w.compare(p)}));
"""
trial=json.loads(subprocess.check_output(["node","-e",extra],cwd=here))
for model,b,s,a,hit,rows in trial["res"]:
    main=(64 if model=="dense" else 54)*1024*b
    full,low,cold=rows
    assert full["hbm"]-low["hbm"]==main*s/2
    assert cold["host"]==main*s
    slots=max(1 if model=="dense" else min(s,2048),math.ceil(s*a/100))
    assert cold["hbm"]+main*(s-slots)==full["hbm"]
    misses=s-slots if model=="dense" else 0 if s==slots else 2048*(100-hit)/100
    assert cold["h2d"]==main*misses and cold["d2h"]==main
    assert full["h2d"]==low["h2d"]==0

from heapq import heappush, heappop

def replay(mode):
    # Queue each transfer at its issue time. PD precedes a simultaneous read.
    io=worker=0
    first,decode,times=[],[],{}
    pending=[(125*i,1,i) for i in range(640)]
    while pending:
        now,request,i=heappop(pending)
        if request:
            fraction=[1,.5,0,.9][mode]
            if fraction:
                io=max(io,now)+fraction*896*2**20/16e6
            work=max(now,worker)+[0,0,112,11.2][mode]
            worker=max(work,io if fraction else now)+16+(4 if mode==1 else 0)
            heappush(pending,(worker,0,i))
        else:
            io=max(now,io)+2**30/16e6
            decode.append(io)
    for t,u in zip(decode,trial["traces"][mode]):
        assert math.isclose(t,u,abs_tol=1e-6)
    assert len(decode)==len(trial["traces"][mode])==640
    # Assign each sequence an absolute departure step 128 rounds after entry.
    end=0
    for g in range(3):
        clock=step=0
        waiting=list(range(g,640,3))
        live={}
        while waiting or live:
            if not live:
                clock=max(clock,decode[waiting[0]])
            while waiting and decode[waiting[0]]<=clock and len(live)<64:
                live[waiting.pop(0)]=step
            traffic=sum((8193+step-start)*131072 for start in live.values())
            clock+=1.2+max((7e9+traffic)/3.2e9,.05*len(live))
            for i,start in list(live.items()):
                if step==start:
                    first.append([i,clock])
                if step-start==127:
                    del live[i]
                    times[i]=clock
            step+=1
        end=max(end,clock)
    ttft=[t-125*i for i,t in first]
    tpot=[(times[i]-t)/127 for i,t in first]
    passed=sum(a<=600 and b<=20 for a,b in zip(ttft,tpot))
    return passed,sorted(ttft)[633],sorted(tpot)[633],64000*passed/end

for mode,row in enumerate(trial["rows"]):

    values=replay(mode)
    for key,value in zip(["good","p99","tail","gp"],values):
        assert math.isclose(value,row[key],abs_tol=1e-6),(mode,key,value,row[key])
    assert row["issued"]==640*128
for endpoint,mode in zip(trial["paired"],[2,0,0]):
    assert all(v==trial["rows"][mode][k] for k,v in endpoint.items())
print(len(trial["res"]),"residency cases, four 640-request traces and three endpoint identities passed")
