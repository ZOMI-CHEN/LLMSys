"""Event simulation. Times are synthetic seconds, resources are identical slots."""
from pathlib import Path
from xml.etree import ElementTree as ET
import csv

tasks = {
    "A": (8, ()), "B": (12, ()), "C": (10, ()),
    "a": (5, ("A",)), "b": (2, ("B",)), "c": (3, ("C",)),
    "V": (2, ("a", "b", "c"))
}

def run(slots, barrier=False, dispatch=0):
    free = [0]*slots
    ends = {}
    trace = []
    manager_free = 0
    while len(ends) < len(tasks):
        candidates = []
        for name, (duration, deps) in tasks.items():
            if name in ends:
                continue
            if barrier and name in ("a","b","c"):
                deps = ("A","B","C")
            if all(dep in ends for dep in deps):
                ready = max((ends[d] for d in deps), default=0)
                slot = min(range(slots), key=free.__getitem__)
                issue = max(ready, free[slot], manager_free)
                candidates.append((issue, name, slot, duration))
        issue, name, slot, duration = min(candidates)
        start = issue + dispatch
        if dispatch:
            manager_free = start
        ends[name] = free[slot] = start + duration
        trace.append((name, slot, start, ends[name]))
    return trace

root = Path(__file__).resolve().parent
svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 900 385")
def draw(tag, **kw):
    return ET.SubElement(svg, tag, {k:str(v) for k,v in kw.items()})
draw("rect", width=900,height=385,fill="white")
with (root/"schedule.csv").open("w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["policy","task","slot","start_s","finish_s"])
    for i,(label, slots, barrier, overhead) in enumerate([
        ("串行",1,False,0), ("分层屏障",3,True,0),
        ("异步就绪",3,False,0), ("中心派发",3,False,1)]):
        trace = run(slots,barrier,overhead)
        end = max(e for _,_,_,e in trace)
        y = 28+i*89
        draw("text",x=7,y=y,fill="#234").text=f"{label} · {end}s"
        for name,slot,start,finish in trace:
            writer.writerow([label,name,slot,start,finish])
            x=135+17*start
            top=y-15+21*slot
            draw("rect", x=x,y=top,width=17*(finish-start)-1,height=19,
                 fill={"A":"#17688a","B":"#296e60","C":"#85521f"}.get(name.upper(),"#5d518a"))
            draw("text",x=x+4,y=top+15,fill="white").text=name
        print(label,end,slots*end-sum(duration for duration,_ in tasks.values()))
for t in range(0,45,5):
    draw("text",x=135+17*t,y=375,fill="#345").text=f"{t}s"
ET.ElementTree(svg).write(root/"schedule.svg",encoding="utf-8")
assert run(3)[-1][-1] == 16
