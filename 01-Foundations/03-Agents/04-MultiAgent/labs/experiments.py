"""Reproduce supplementary routing, agreement, transport, and topology experiments."""
from collections import Counter
from csv import DictWriter
from itertools import combinations, product
from json import dumps
from math import comb, cos, sin, tau
from pathlib import Path
from random import Random
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
records = []

def emit(experiment, policy, x, metric, value):
    records.append(dict(experiment=experiment, policy=policy, x=x, metric=metric, value=value))

# Each row gives expected quality for Dense, Vision and MoE. None is infeasible.
tasks = [
    ("文本 A", (.86, .82, .93)), ("扫描 B", (None, .92, None)),
    ("数值 C", (.82, .56, .94)), ("文本 D", (.88, .80, .95)),
    ("扫描 E", (None, .91, None)), ("数值 F", (.71, .57, .91)),
]
names = ("Dense", "Vision", "MoE")
costs = (1, 2, 3)
times = (2, 3, 4)
budget = 12

def score(q, j, queue):
    return q - .07 * costs[j] - .025 * (times[j] + queue)

def route(policy):
    load = [0]*3
    remaining = budget
    trace = []
    for i, (task, qualities) in enumerate(tasks):
        feasible = [j for j, q in enumerate(qualities) if q is not None]
        future_min = sum(min(costs[j] for j, q in enumerate(row) if q is not None)
                         for _, row in tasks[i+1:])
        feasible = [j for j in feasible if costs[j] + future_min <= remaining]
        preference = (1 if None in qualities else 0)
        if policy == "规则":
            preference = 2 if task.startswith("数值") else preference
        if policy == "评分":
            j = max(feasible, key=lambda j: score(qualities[j], j, load[j]))
        else:
            j = preference if preference in feasible else min(feasible, key=costs.__getitem__)
        trace.append(dict(task=task, agent=names[j], quality_prior=qualities[j],
                          start_s=load[j], finish_s=load[j]+times[j], cost=costs[j]))
        load[j] += times[j]
        remaining -= costs[j]
    assert remaining >= 0 and len(trace) == len(tasks)
    for name, count in Counter(t["agent"] for t in trace).items():
        emit("routing", policy, name, "jobs", count)
    emit("routing", policy, "all", "makespan_s", max(load))
    emit("routing", policy, "all", "cost", budget-remaining)
    return trace

routes = {policy:route(policy) for policy in ("固定角色", "规则", "评分")}
for task, qualities in tasks:
    for j, q in enumerate(qualities):
        if q is not None:
            emit("matching", names[j], task, "score_empty_queue", round(score(q,j,0), 4))

def majority(n, p):
    return sum(comb(n,k)*p**k*(1-p)**(n-k) for k in range(n//2+1,n+1))

rng = Random(4403)
p = .7
for n, u in product((1, 3, 5, 9), (0, .25, .5, .75, 1)):
    expected = u*p + (1-u)*majority(n,p)
    trials = 10000
    wins = 0
    for _ in range(trials):
        wins += (rng.random() < p if rng.random() < u
                 else sum(rng.random() < p for _ in range(n)) > n//2)
    observed = wins/trials
    assert abs(observed-expected) < .025
    emit("agreement", n, u, "analytic_probability", expected)
    emit("agreement", n, u, "monte_carlo_probability", observed)

# Serialize the same semantic content as inline text/JSON or a reference.
content = {"field":"参数量","value":50.4,"unit":"B","version":"r1","page":12}
body = "报告版本 r1，第 12 页，参数量 50.4 B。"
messages = {
    "文本": body.encode(),
    "JSON": dumps(content, ensure_ascii=False, separators=(",",":")).encode(),
    "引用": b'{"uri":"workspace://r1/12"}',
}
artifact = messages["JSON"]
for peers in (1, 2, 4, 8, 16):
    for name, message in messages.items():
        emit("transport",name,peers,"fanout_bytes",peers*len(message))
        extra = 2+1000*len(artifact)/1_000_000 if name=="引用" else 0
        emit("transport",name,peers,"receive_ms",2+1000*len(message)/1_000_000+extra)

def topology_edges(n, fanout):
    # Preserve a connected backbone and rank peripheral edges deterministically.
    spare = list(combinations(range(1,n),2))
    spare.sort(key=lambda e:(min(e[1]-e[0],n-e[1]+e[0]),e))
    selected = [(0,k) for k in range(1,n)] + spare[:n*(fanout-1)//2]
    return set(selected) | {(b,a) for a,b in selected}

for n in (4, 6, 8, 12):
    for fanout in range(1,n):
        edges = topology_edges(n,fanout)
        emit("topology",n,fanout,"directed_edges",len(edges))
        emit("topology",n,fanout,"max_hops",1 if len(edges)==n*(n-1) else 2)

for length in (128, 512, 2048, 8192, 32768, 131072):
    for policy, size in {
        "INT32 token IDs":4*length,
        "GQA · BF16":2*64*length*8*128*2,
        "GQA · 25% layers":2*16*length*8*128*2,
        "GQA · INT8":2*64*length*8*128,
        "V4-style · BF16":2*(48*min(length,128)*512
                             +23*(length//4)*640+23*(length//128)*512),
    }.items():
        emit("state",policy,length,"bytes",size)

with (HERE/"experiments.csv").open("w",newline="",encoding="utf-8") as stream:
    writer = DictWriter(stream,fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
(HERE/"routing.json").write_text(dumps(routes,ensure_ascii=False,indent=2)+"\n")
for policy, trace in routes.items():
    print(policy, sum(t["cost"] for t in trace), max(t["finish_s"] for t in trace), Counter(t["agent"] for t in trace))
print({name:len(message) for name,message in messages.items()})

def element(tag,**attributes):
    return ET.SubElement(svg,tag,{key:str(value) for key,value in attributes.items()})
def label(x,y,value,fill="#26394a",size=15):
    element("text",x=x,y=y,fill=fill,**{"font-size":size}).text=str(value)
# Render the topology and its adjacency matrix from the same directed edge set.
svg=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",viewBox="0 0 900 385")
element("rect",width=900,height=385,fill="white")
node_count=8
for panel,(name,fanout) in enumerate((("全连接",7),("双向星形",1))):
    offset=panel*450
    edges=topology_edges(node_count,fanout)
    label(offset+33,32,f"{name} · {len(edges)} 条有向边")
    nodes=[(offset+124+86*cos(tau*k/node_count),169+86*sin(tau*k/node_count))
           for k in range(node_count)]
    for a,b in sorted(edges):
        if a<b:
            ax,ay=nodes[a]
            bx,by=nodes[b]
            element("line",x1=ax,y1=ay,x2=bx,y2=by,stroke="#7994ad",
                    opacity=.52,**{"stroke-width":1.5})
    for k,(x,y) in enumerate(nodes):
        element("circle",cx=x,cy=y,r=15,fill="#dcebf5",stroke="#7994ad")
        label(x-8,y+4,k+1,size=13)
    for a in range(node_count):
        label(offset+245,100+20*a,a+1,size=12)
        label(offset+271+20*a,80,a+1,size=12)
        for b in range(node_count):
            fill="#277b81" if (a,b) in edges else "#e8eef2"
            element("rect",x=offset+265+20*b,y=87+20*a,width=18,height=18,fill=fill)
    label(offset+262,272,"行发送 · 列接收",size=13)
    label(offset+33,312,"连线表示两个方向各有一条边",size=13)
assert len(topology_edges(8,7))==56 and len(topology_edges(8,1))==14
ET.ElementTree(svg).write(HERE.parent/"images"/"topology.svg",encoding="utf-8")
