"""Render the reference's two example schedules and six-segment packing diagram (Pillow)."""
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
def stages(name, labels, columns, domains, colors):
    image,draw=canvas(810)
    for n in (0,25,50,75,100):
        y=580-5*n
        draw.line((110,y,1400,y),fill='#dfe6e9',width=2)
        label(draw,98,y,f'{n}%',24,anchor='rm')
    step=1280/len(labels)
    for i,(stage,weights) in enumerate(zip(labels,columns)):
        assert sum(weights)==100
        x=110+step*(i+0.5)
        y=580
        for weight,color in zip(weights,colors):
            if weight:
                h=weight*5
                draw.rectangle((x-step*.34,y-h,x+step*.34,y),fill=color)
                if weight>=8: label(draw,x,y-h/2,f'{weight}%',24,'white','mm')
                y-=h
        label(draw,x,617,stage,24,anchor='mm')
    for j,(domain,color) in enumerate(zip(domains,colors)):
        x=140+j%3*435;y=691+j//3*52
        draw.rectangle((x,y-10,x+23,y+13),fill=color)
        label(draw,x+37,y,domain)
    image.save(dest/(name+'.png'))
stages('stage-weights',['Pre-training','Mid-training','Annealing'],[[65,15,10,10],[40,25,25,10],[20,25,35,20]],['通用语料','代码','数学与高质量知识','长上下文数据'],[palette[i] for i in [0,1,2,4]])
stages('lifecycle-weights',['Pre-training','Mid-training','Cold-start','Reasoning RL','Mixed SFT','Agent / Mixed RL'],[[65,20,10,5,0,0],[25,25,25,15,10,0],[0,10,55,0,35,0],[0,30,50,0,20,0],[20,15,30,0,25,10],[0,15,25,0,40,20]],['通用语料与指令','代码','数学与推理','长上下文','Agent 与交互','偏好与对齐'],palette)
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
image.save(dest/'packing-example.png')
