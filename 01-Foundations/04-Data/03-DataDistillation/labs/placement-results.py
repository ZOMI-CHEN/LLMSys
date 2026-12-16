"""BlenderFORGE v1 Table 2. Each configuration has 200 placement trials."""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

rows = [
    ("Base", 0, 1.5, 1.5, 9.29),
    ("RL", 2, 5, 8.5, 10.08),
    ("轨迹 SFT", 4.5, 13, 24, 8.01),
    ("轨迹 + 通用 SFT", 6.5, 17.5, 25.5, 5.76),
    ("轨迹 SFT + RL", 3, 14, 21, 10.63),
    ("轨迹 + 通用 SFT + RL", 8.5, 24, 36, 6.49),
]
ink = "#203d50"
colors = ["#c56830","#4369a5","#08776c"]
im = Image.new("RGB",(1700,810),"white")
draw = ImageDraw.Draw(im)
def text(x,y,label,anchor="lm",size=27,color=ink):
    font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc",size)
    draw.text((x,y),str(label),color,font,anchor=anchor)

text(20,40,"(a)  不同阈值下的成功率（%）")
text(1070,40,"(b)  交互轮数与 SR@0.5（%）")
for j,color in enumerate(colors):
    text(400+j*188,100,["SR@0.1","SR@0.3","SR@0.5"][j],color=color)
for t in range(0,41,10):
    x = 385 + 15*t
    y = 705 - 14*t
    draw.line((x,134,x,708),"#d7e2e6",2)
    text(x,744,t,"mm")
    draw.line((1120,y,1648,y),"#d7e2e6",2)
    text(1104,y,t,"rm")
for t in range(5,12):
    x = 1120+(t-5)*88
    text(x,744,t,"mm")
    draw.line((x,145,x,705),"#e5edef",2)
text(1384,786,"平均交互轮数","mm")
for i,(name,strict,medium,loose,turns) in enumerate(rows):
    y = 180 + 95*i
    text(12,y,f"{i+1}   {name}")
    for j,value in enumerate([strict,medium,loose]):
        cy = y+(j-1)*22
        draw.rectangle((385,cy-8,385+15*value,cy+8),colors[j])
        text(394+15*value,cy,f"{value:g}",size=21)
    x,y = 1120+88*(turns-5),705-loose*14
    draw.ellipse((x-11,y-11,x+11,y+11),colors[2])
    text(x+16 if turns<9 else x-16,y,f"{i+1} · {turns:.2f}","lm" if turns<9 else "rm",23)
im.save(Path(__file__).resolve().parents[1] / "images" / "placement-results.png")
