"""Regenerate the Pareto teaching figure and Hyperagents v2 Table 4 plot."""
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREY = "#1c6684", "#a65417", "#607182"

def svg(height, label):
    root = Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 600 {height}",
                   role="img", fill="#213449", **{"aria-label": label, "font-family": "system-ui,sans-serif"})
    shape(root, "rect", width=600, height=height, fill="#ffffff")
    return root

def shape(root, tag, **attrs):
    return SubElement(root, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

def label(root, x, y, value, **attrs):
    shape(root, "text", x=x, y=y, font_size=15, **attrs).text = str(value)

def line(root, x1, y1, x2, y2, color="#d8e2eb", **attrs):
    shape(root, "line", x1=x1, x2=x2, y1=y1, y2=y2, stroke=color, **attrs)

def save(root, name):
    (HERE / f"{name}.svg").write_bytes(tostring(root, encoding="utf-8"))

def pareto_plot():
    candidates = {"P1": (90, 60), "P2": (60, 90), "P3": (75, 75), "P4": (60, 60)}
    scores = list(candidates.values())
    front = sorted((a, b) for a, b in scores if not any(
        x >= a and y >= b and (x, y) != (a, b) for x, y in scores))
    best_a = max(a for a, _ in scores)
    best_b = max(b for _, b in scores)
    x = lambda score: 77 + (score - 50) * 11
    y = lambda score: 250 - (score - 50) * 5
    root = svg(347, "GEPA 教学例的二维 Pareto 前沿")
    for tick in [50, 60, 75, 90]:
        line(root, x(tick), 25, x(tick), 250)
        line(root, 77, y(tick), 545, y(tick))
        label(root, x(tick), 272, tick, text_anchor="middle")
        label(root, 65, y(tick)+5, tick, text_anchor="end")
    line(root, 77, 250, 545, 250, GREY)
    line(root, 77, 25, 77, 250, GREY)
    label(root, 12, 21, "任务 B 得分")
    label(root, 545, 291, "任务 A 得分", text_anchor="end")
    shape(root, "polyline", points=" ".join(f"{x(a)},{y(b)}" for a,b in front),
          fill="none", stroke=BLUE, stroke_width=2)
    for name, (a, b) in candidates.items():
        color = BLUE if a == best_a or b == best_b else ORANGE if (a, b) in front else GREY
        shape(root, "circle", cx=x(a), cy=y(b), r=7, fill=color)
        label(root, x(a)+12, y(b)-7, name, fill=color)
    for offset, text, color in [(77, "逐实例最高", BLUE), (236, "仅属于一般前沿", ORANGE), (426, "被支配", GREY)]:
        shape(root, "circle", cx=offset, cy=321, r=5, fill=color)
        label(root, offset+12, 326, text)
    save(root, "gepa-pareto")

def transfer_plot():
    root = svg(235, "Hyperagents 跨域迁移的 Improvement@50 测试增益中位数")
    x = lambda value: 132 + value * 610
    for tick in [0, .2, .4, .6]:
        line(root, x(tick), 18, x(tick), 182)
        label(root, x(tick), 200, tick, text_anchor="middle")
    for i, (group, value) in enumerate([("不迁移", 0.), ("仅任务层", .100), ("仅元层", .620), ("联合迁移", .630)]):
        y = 24 + i*39
        label(root, 117, y+19, group, text_anchor="end")
        shape(root, "rect", x=x(0), y=y, width=x(value)-x(0), height=23, rx=3, fill=BLUE)
        label(root, x(value)+8, y+18, f"{value:.3f}")
    label(root, 560, 224, "Improvement@50 中位数", text_anchor="end")
    save(root, "hyperagents-transfer")

if __name__ == "__main__":
    pareto_plot()
    transfer_plot()
