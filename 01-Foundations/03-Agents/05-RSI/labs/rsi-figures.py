"""Regenerate the Hyperagents v2 Table 4 plot."""
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

HERE = Path(__file__).resolve().parent
BLUE = "#1c6684"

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
    (HERE.parent / "images" / f"{name}.svg").write_bytes(tostring(root, encoding="utf-8"))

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
    transfer_plot()
