"""Event simulation. Times are synthetic seconds, resources are identical slots."""
from pathlib import Path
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
with (root/"schedule.csv").open("w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["policy","task","slot","start_s","finish_s"])
    for label, slots, barrier, overhead in [
        ("串行",1,False,0), ("分层屏障",3,True,0),
        ("异步就绪",3,False,0), ("中心派发",3,False,1)]:
        trace = run(slots,barrier,overhead)
        end = max(e for _,_,_,e in trace)
        for name,slot,start,finish in trace:
            writer.writerow([label,name,slot,start,finish])
        print(label,end,slots*end-sum(duration for duration,_ in tasks.values()))
assert run(3)[-1][-1] == 16
