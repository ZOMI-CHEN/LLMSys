"""Orthographic ray/box intersections for the chair and placement examples."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

folder = Path(__file__).parent
font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 27)
ink = "#19394b"

def boxes(chair, missing=False):
    width, depth, height = (.54, .52, .48) if chair else (1.2, .6, .45)
    yield (0, 0, height-.03), (width, depth, .06)
    for x in [-1,1]:
        for y in [-1,1]:
            if not missing or y < 0:
                yield (x*(width/2-.055), y*(depth/2-.055), (height-.06)/2), (.06,.06,height-.06)
    if chair:
        for x in [-.215,.215]:
            yield (x,.205,.69), (.06,.06,.42)
        yield (0,.205,.85), (.52,.06,.19)

def render(chair, view, missing=False):
    w,h = 520,420
    direction = np.array([.65,-1,.53] if chair else ([0.,-1,0] if view=="front" else [.7,1,.4]))
    direction /= np.linalg.norm(direction)
    right = np.cross([0,0,1],direction)
    right /= np.linalg.norm(right)
    up = np.cross(direction,right)
    y,x = np.mgrid[:h,:w]
    scale = 365 if chair else 315
    origin = (x[...,None]-w/2)*right/scale + (h/2-y[...,None])*up/scale + [0,0,.46 if chair else .23]
    distance = np.full((h,w),-np.inf)
    rgb = np.full((h,w,3),255,dtype=np.uint8)
    for center,size in boxes(chair,missing):
        local = origin-center
        radius = np.array(size)/2
        axis = np.where(direction==0,1e-10,direction)
        a,b = (-radius-local)/axis,(radius-local)/axis
        far = np.maximum(a,b).min(2)
        visible = (far>=np.minimum(a,b).max(2)) & (far>distance)
        distance[visible] = far[visible]
        points = local[visible]+far[visible,None]*direction
        faces = np.abs(points/radius).argmax(1)
        t = points[:,1]+points[:,2]+.006*np.sin(32*points[:,0])
        shade = np.array([.68,.86,1])[faces] + .045*np.sin(390*t)+.035*np.sin(107*t)
        colors = shade[:,None]*[209,153,95]
        if view=="mesh":
            edges = (radius-np.abs(points)<.004).sum(1)>=2
            colors = np.where(edges[:,None],[25,68,86],[211,231,235])
        rgb[visible] = colors
    mask = np.isfinite(distance)
    if view=="depth":
        z = distance[mask]
        z = (z-z.min())/(z.max()-z.min())
        rgb[mask] = np.column_stack([30+185*z,65+165*z,115+60*z])
    if view=="cloud":
        rgb[(x%6>1)|(y%6>1)] = 255
    return Image.fromarray(rgb)

chair = Image.new("RGB",(1560,960),"white")
draw = ImageDraw.Draw(chair)
for i,(mode,title) in enumerate(zip(["rgb","depth","cloud","mesh","wood","tree"],["RGB 渲染","深度 · 近亮远暗","可见点云","网格边界","木纹材质","对象层级"])):
    x,y = i%3*520,i//3*480
    draw.text((x+260,y+22),title,ink,font,anchor="mm")
    if i<4:
        chair.paste(render(True,mode),(x,y+50))
    elif i==4:
        v,u = np.mgrid[:300,:390]
        t = (v+.5)/365 + .006*np.sin(32*u/365)
        grain = 1+.045*np.sin(390*t)+.035*np.sin(107*t)
        chair.paste(Image.fromarray((grain[...,None]*[209,153,95]).astype("uint8")),(x+65,y+105))
    else:
        for j,label in enumerate(["椅子","座面 × 1","椅腿 × 4","靠背立柱 × 2","背板 × 1"]):
            cy = y+105+74*j
            if j:
                draw.line([(x+126,cy-74),(x+126,cy),(x+172,cy)],"#508178",4)
            draw.text((x+(182 if j else 100),cy),label,ink,font,anchor="lm")
chair.save(folder/"chair-views.png")
table = Image.new("RGB",(1120,850),"white")
draw = ImageDraw.Draw(table)
for i in range(4):
    x,y = i%2*560,i//2*420
    draw.text((x+280,y+30),("完整" if i%2==0 else "缺后腿")+" · "+("正面" if i<2 else "斜后方"),ink,font,anchor="mm")
    table.paste(render(False,"front" if i<2 else "back",i%2).crop((0,25,520,395)),(x+20,y+50))
table.save(folder.parent.parent/"05-ModelEval/images/table-check.png")
