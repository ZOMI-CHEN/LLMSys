"""Redraw the published OpenThoughts3 counts and scores using Python 3."""
from pathlib import Path
from xml.etree import ElementTree as ET

svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 860 242",
                 style="font:16px sans-serif;background:white")
panels = [
    (12, "训练样本（千条）", ["数学", "代码", "科学"], [850, 250, 100], 1000),
    (442, "OpenThinker3-7B 得分（%）", ["AIME 2025", "LiveCodeBench¹", "GPQA Diamond"], [53, 51, 54], 100),
]


def label(x, y, value, size=16, anchor="start"):
    node = ET.SubElement(svg, "text", x=str(x), y=str(y), fill="#183447",
                         attrib={"text-anchor": anchor, "font-size": str(size)})
    node.text = str(value)


for x, title, names, values, maximum in panels:
    label(x, 30, title, 20)
    origin, width = x + 128, 235
    for tick in (0, maximum // 2, maximum):
        tx = origin + width * tick / maximum
        ET.SubElement(svg, "path", d=f"M{tx},50v143", stroke="#d1dddd")
        label(tx, 219, tick, 14, "middle")
    for i, (name, value) in enumerate(zip(names, values)):
        y = i * 46 + 61
        label(origin - 8, y + 16, name, 15, "end")
        length = width * value / maximum
        ET.SubElement(svg, "rect", x=str(origin), y=str(y), width=str(length),
                      height="22", fill=["#286b80", "#328978", "#8073a0"][i])
        label(origin + length + 6, y + 16, value, 15)

ET.ElementTree(svg).write(Path(__file__).with_name("openthoughts-results.svg"),
                          encoding="utf-8", xml_declaration=True)
