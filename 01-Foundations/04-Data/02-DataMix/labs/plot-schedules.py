"""Render the reference's six-segment packing diagram (Pillow)."""
from pathlib import Path
import os
from PIL import Image, ImageDraw, ImageFont

dest = Path(__file__).resolve().parent
font_path = os.getenv('LLMSYS_FONT', '/System/Library/Fonts/STHeiti Medium.ttc')
palette = ['#78899d','#3569ce','#1c9387','#d59c33','#8967c8','#c94776']
def canvas(h):
    image = Image.new('RGB',(1440,h),'white')
    return image, ImageDraw.Draw(image)
def label(draw,x,y,text,size=27,color='#253749',anchor='lm'):
    draw.text((x,y),text,font=ImageFont.truetype(font_path,size),fill=color,anchor=anchor)
image,draw=canvas(690)
lengths=[2048,1536,1024,512,2560,512]
label(draw,28,42,'固定长度 Padding · 每个样本分配 4096 个位置')
def block(y,items):
    x=86
    draw.rectangle((x,y,x+1280,y+42),fill='#edf1f4')
    for i in items:
        w=lengths[i]/4096*1280
        draw.rectangle((x,y,x+w-2,y+42),fill=palette[i])
        label(draw,x+w/2,y+21,f'{chr(65+i)}   {lengths[i]}',22,'white','mm')
        x+=w
for i in range(6): block(84+i*52,[i])
label(draw,28,438,'Sequence Packing · 保持样本边界')
for j,ids in enumerate([[0,1,3],[4,2,5]]):
    assert sum(lengths[i] for i in ids)==4096
    block(490+j*55,ids)
label(draw,28,638,'有效位置 8192     固定分配 24576 · 33.3%     装箱分配 8192 · 100%')
image.save(dest.parent/'images'/'packing-example.png')
