"""Redraw the published OpenThoughts3 counts and scores using Python 3."""
from pathlib import Path
from xml.etree import ElementTree as ET

svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 860 470",
                 style="font:16px sans-serif;background:white")
panels = [
    (12, "训练样本（千条）", ["数学", "代码", "科学"], [850, 250, 100], 1000),
    (442, "OpenThinker3-7B 得分（%）", ["AIME 2025", "LiveCodeBench¹", "GPQA Diamond"], [53.3, 51.7, 53.7], 100),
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

# Paired comparisons use the reported cross-domain average, v2 Tables 6–8.
label(12, 268, "训练配方消融 · 学生跨域平均分（%）", 20)
for i, (name, first, second, labels) in enumerate([
    ("数学题教师", 41.6, 44.2, ("R1", "QwQ-32B")),
    ("数学回答筛选", 40.0, 41.6, ("GPT 验证", "随机抽取")),
    ("科学题精确去重", 35.0, 36.2, ("每题 1 答", "每题 16 答")),
]):
    x = 12 + 283 * i
    label(x, 307, name, 17)
    for j, value in enumerate((first, second)):
        y = 330 + j * 40
        label(x, y + 13, labels[j], 14)
        width = 3.1 * value
        ET.SubElement(svg, "rect", x=str(x+78), y=str(y), width=str(width),
                      height="16", fill=["#7e91a1", "#328978"][j])
        label(x+83+width, y+14, value, 14)
label(12, 441, "同组同轴，条长从 0 起算；来源：Guha 等，v2 表 6、7、8。", 14)
ET.ElementTree(svg).write(Path(__file__).resolve().parents[1] / "images" / "openthoughts-results.svg",
                          encoding="utf-8", xml_declaration=True)
