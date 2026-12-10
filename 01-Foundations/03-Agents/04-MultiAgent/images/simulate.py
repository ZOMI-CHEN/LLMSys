"""Generate the chapter's deterministic system-model curves using Python 3."""
import csv
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
dense_fixed = 48 * (64 * 128**2 * 4 + 12288 * 4 * 2)
assert dense_fixed == 206045184
panels = [
    ("并行加速比（倍）", "执行槽", range(1, 17),
     [(f"a={a}", lambda n, a=a: 1 / (.1 + .9/n + a*(n-1))) for a in (0, .01, .03)]),
    ("预期错误实例数", "轮次", range(7),
     [(f"v={v}", lambda r, v=v: (2.1*(1-v))**r) for v in (0, .4, .6)]),
    ("完整状态（GiB）", "长度（Ki tokens）", range(1, 65),
     [("Dense", lambda k: (65536*1024*k + dense_fixed)/2**30),
      ("DSA", lambda k: 58368*1024*k/2**30)]),
    ("每轮载荷（KiB）", "节点数", range(3, 17),
     [("全连接", lambda n: n*(n-1)), ("星形", lambda n: 2*(n-1)), ("环", lambda n: n)])]
svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 900 580")
def add(tag, **attrs):
    return ET.SubElement(svg, tag, {k:str(v) for k,v in attrs.items()})
def label(x,y,value,color="#243747"):
    add("text", x=x,y=y,fill=color, **{"font-size":14}).text=str(value)
add("rect",width=900,height=580,fill="white")
with (ROOT/"curves.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["panel","series","x","y"])
    for i,(title,axis,xs,series) in enumerate(panels):
        x0,y0=55+450*(i%2),210+290*(i//2)
        peak=max(fn(x) for _,fn in series for x in xs)
        label(x0,y0-180,title)
        for j in range(3):
            y=y0-70*j
            add("line",x1=x0,x2=x0+340,y1=y,y2=y,stroke="#dae1e6")
            label(x0-42,y+4,round(peak*j/2,1))
        for x in (xs[0],xs[len(xs)//2],xs[-1]):
            label(x0+340*(x-xs[0])/(xs[-1]-xs[0]),y0+19,x)
        label(x0+115,y0+37,axis)
        for j,(name,fn) in enumerate(series):
            color=["#176c91","#ac5419","#17735f"][j]
            points=[]
            for x in xs:
                y=fn(x)
                writer.writerow([title,name,x,y])
                points.append(f"{x0+340*(x-xs[0])/(xs[-1]-xs[0]):.2f},{y0-140*y/peak:.2f}")
            add("polyline",points=" ".join(points),fill="none",stroke=color,**{"stroke-width":3})
            label(x0+j*110,y0-154,name,color)
ET.ElementTree(svg).write(ROOT/"curves.svg", encoding="utf-8")

for name, view in {
    "scaling-errors": "0 0 900 290",
    "model-cache": "0 290 450 290",
    "topology-volume": "450 290 450 290",
}.items():
    panel = deepcopy(svg)
    panel.set("viewBox", view)
    ET.ElementTree(panel).write(ROOT/f"{name}.svg",encoding="utf-8")

assert panels[2][3][1][1](32)==1.78125
