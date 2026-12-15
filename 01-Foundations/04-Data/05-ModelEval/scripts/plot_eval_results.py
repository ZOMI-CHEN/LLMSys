"""Olmo 3 v1 Table 13 and local replay results, plotted separately."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"svg.hashsalt":"eval55","font.size":12,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False})
rows = list(csv.DictReader(Path("data/olmo3.csv").read_text().splitlines()))
fig, ax = plt.subplots(figsize=(9,3.8),layout="constrained")
for key,color,dy in zip(("Math","Code","GenQA"),("#2863ab","#b95e1d","#008678"),(8,-18,8)):
    y = [float(row[key]) for row in rows]
    ax.plot(range(3),y,"o-",lw=2.8,color=color,ms=8)
    for i,v in enumerate(y):
        ax.annotate(f"{v:.1f}", (i,v),xytext=(0,dy),textcoords="offset points",ha="center",color=color)
    ax.text(2.1,y[-1],f"{key}  {y[-1]-y[-2]:+.1f}",va="center",weight="bold",color=color)
ax.set(xticks=range(3),xticklabels=[r["stage"]+"\n"+r["trillion_tokens"]+" T" for r in rows],
       xlim=(-.23,2.65),ylim=(0,100),ylabel="Olmo 3 7B   /   score")
ax.grid(axis="y",alpha=.25)
fig.savefig("images/olmo-stages.svg", metadata={"Date":None})
r=json.loads(Path("results/comparison.json").read_text())
fig,ax=plt.subplots(figsize=(8,2.6),layout="constrained")
diff=r["paired"]
ax.bar(diff.keys(),diff.values(),color=["#008678" if x>0 else "#b64030" for x in diff.values()])
ax.axhline(0,c="grey",lw=.8)
ax.set(yticks=[-1,0,1],xlabel="Task ID",ylabel="Paired change",
       title=f"Replay   /   mean {r['delta']:+.2%}   /   release gate: {'PASS' if r['passed'] else 'FAIL'}")
fig.savefig("results/paired.svg",metadata={"Date":None})
