"""Plot BlenderFORGE v1 Table 2, Placement, 200 trials per row."""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

rows = [
    ("Base", 1.5, 9.29), ("RL", 8.5, 10.08),
    ("轨迹 SFT", 24, 8.01), ("轨迹 + 通用 SFT", 25.5, 5.76),
    ("轨迹 SFT + RL", 21, 10.63), ("轨迹 + 通用 SFT + RL", 36, 6.49)
]
chart = Image.new("RGB", (1580, 590), "white")
draw = ImageDraw.Draw(chart)
font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 29)
for x, title in [(24, "训练配置"), (390, "SR@0.5（%） ↑"), (1060, "平均交互轮数 ↓")]:
    draw.text((x, 16), title, "#183647", font)
for i, (name, rate, turns) in enumerate(rows):
    y = 110 + i * 82
    draw.text((24, y), name, "#183647", font, anchor="lm")
    for x, value, scale, color, label in [(390, rate, 15, "#14776b", f"{rate:.1f}"), (1060, turns, 36, "#446ca6", f"{turns:.2f}")]:
        end = x + value * scale
        draw.rectangle((x, y - 15, end, y + 15), color)
        draw.text((end + 12, y), label, color, font, anchor="lm")
chart.save(Path(__file__).with_suffix(".png"))
