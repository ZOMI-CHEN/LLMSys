"""Render the Epoch AI annual language-model compute series (requires Pillow)."""
import csv
from math import log10
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).resolve().parent
with (here / "scaling-trend-data.csv").open(newline="") as file:
    rows = list(csv.DictReader(file))

fontfile = "/System/Library/Fonts/Helvetica.ttc"
def font(size):
    return ImageFont.truetype(fontfile, size)

img = Image.new("RGB", (1500, 820), "#ffffff")
draw = ImageDraw.Draw(img)
ink, muted, blue, green = "#172632", "#3e5263", "#22669b", "#247c69"
left, right, top, bottom = 137, 1415, 149, 604
draw.text((left, 42), "Training compute of notable language models", fill=ink, font=font(38))
draw.text((left, 88), "Annual maximum with an available estimate (FLOP, logarithmic scale)", fill=muted, font=font(25))
x = lambda year: left + 20 + int((year - 2020) * (right - left - 40) / 6)
y = lambda value: round(bottom - (log10(value) - 23) * (bottom - top) / 4)
for exponent in range(23, 28):
    h = y(10**exponent)
    draw.line((left, h, right, h), fill="#d7e2e9", width=2)
    draw.text((left-24, h), f"10^{exponent}", fill=muted, font=font(26), anchor="rm")
for row in rows:
    year=int(row["year"])
    draw.text((x(year), bottom+23), str(year), fill=muted, font=font(25), anchor="mt")
points = [(x(int(row["year"])), y(float(row["training_flop"]))) for row in rows]
draw.line(points, fill=blue, width=6, joint="curve")
for (xx,yy), row in zip(points,rows):
    draw.ellipse((xx-7,yy-7,xx+7,yy+7),fill=blue)
    short = row["model"].split(" (")[0]
    if row["year"]=="2026":
        anchor,dx,dy="ra",-8,17
    else:
        anchor,dx,dy="mb",0,-16 if row["year"]!="2024" else 32
    draw.text((xx+dx,yy+dy),short,fill=ink,font=font(22),anchor=anchor)
for year, first, second in [
    (2020,"Kaplan","Parameters · data · compute"),
    (2022,"Chinchilla","Compute-optimal allocation"),
    (2024,"Reasoning scaling","RL · test-time compute"),
    (2026,"Agent scaling","Interaction · coordination"),
]:
    xx=x(year)
    if year == 2024:
        xx -= 36
    anchor="rm" if year==2026 else "lm"
    draw.text((xx,711),first,fill=green,font=font(24),anchor=anchor)
    draw.text((xx,745),second,fill=muted,font=font(20),anchor=anchor)
draw.text((left,789),"Source: Epoch AI Notable AI Models, snapshot 2026-12-08. Green labels mark research milestones.",fill=muted,font=font(19))
img.save(here.parent / "images" / "scaling-trend.png", optimize=True)
