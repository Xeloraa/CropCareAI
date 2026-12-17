from PIL import Image, ImageDraw
import random, math
from pathlib import Path
out=Path(__file__).parent
W,H=304,116

def draw(dark=False):
    rng=random.Random(26)
    p= {'sky':'#c6d8c7','upper':'#dce2bd','haze':'#e8d7ab','cloud':'#e9e5c7','mount':'#9cae94','mount2':'#839e86','hill':'#677f64','far':'#87915b','field':'#82934f','edge':'#a6a65d','water':'#aabdb0','wet':'#687f72','bank':'#5a7045','light':'#d5c77d','stem':'#485f3f','rice':'#a5b36a','grain':'#dfcd82','hut':'#6a6750','roof':'#515f50','shade':'#789259'} if not dark else {'sky':'#263c3e','upper':'#354f4e','haze':'#697b6a','cloud':'#7c8e78','mount':'#526c60','mount2':'#425e54','hill':'#384e40','far':'#536648','field':'#5b7141','edge':'#8c9657','water':'#728d83','wet':'#425f5d','bank':'#384f3b','light':'#b6b36a','stem':'#2c4735','rice':'#829e5b','grain':'#c5bb77','hut':'#716e53','roof':'#303e35','shade':'#4e6540'}
    im=Image.new('RGB',(W,H),p['sky']);d=ImageDraw.Draw(im)
    def poly(pts,c): d.polygon(pts,fill=p.get(c,c))
    def line(pts,c,w=1): d.line(pts,fill=p.get(c,c),width=w)
    # flat bands, not a gradient: late-afternoon atmospheric perspective
    d.rectangle((0,0,W,15),fill=p['upper']);d.rectangle((0,32,W,50),fill=p['haze'])
    # clouds, asymmetrical stepped shapes
    for x,y,shape in [(19,11,[8,19,27,18]),(106,23,[7,17,29,20]),(215,12,[11,25,38,31]),(270,29,[7,16,22,13])]:
        for j,n in enumerate(shape): d.rectangle((x+(max(shape)-n)//2,y+j,x+(max(shape)+n)//2,y+j),fill=p['cloud'])
    # distant sun
    d.ellipse((249,13,263,27),fill='#e5d6a2' if not dark else '#c2bc89')
    poly([(0,45),(16,36),(25,38),(48,25),(64,34),(81,28),(96,40),(117,35),(134,43),(155,36),(166,41),(192,24),(208,29),(222,39),(239,33),(261,41),(279,32),(303,43),(303,56),(0,56)],'mount')
    poly([(0,48),(22,43),(39,46),(68,35),(82,42),(104,43),(122,48),(142,40),(154,45),(175,39),(191,47),(216,42),(239,46),(261,38),(280,43),(303,39),(303,56),(0,56)],'mount2')
    poly([(0,52),(24,47),(44,49),(69,45),(87,51),(111,48),(130,52),(157,47),(173,51),(199,46),(221,49),(250,46),(270,50),(303,45),(303,61),(0,61)],'hill')
    # distant grove and palms, spaced silhouettes
    for x in [9,14,26,31,85,92,167,176,215,226,291]:
        y=51+rng.randrange(4); ht=rng.randrange(4,8)
        line([(x,y),(x,y-ht)],'hill');d.rectangle((x-2,y-ht,x+2,y-ht+2),fill=p['hill']);d.point((x,y-ht-1),fill=p['hill'])
    d.rectangle((0,55,W,H),fill=p['field'])
    # receding plots divided by earthen levees; winding irrigation channel
    poly([(0,59),(110,59),(161,65),(0,73)],'far');poly([(172,58),(303,58),(303,71),(202,66)],'far')
    poly([(0,75),(164,67),(149,75),(0,92)],'shade');poly([(208,69),(303,75),(303,93),(191,80)],'shade')
    poly([(155,60),(162,60),(186,64),(198,69),(184,76),(168,83),(170,92),(205,102),(238,115),(208,115),(179,105),(151,96),(145,86),(153,77),(176,68),(174,65)],'bank')
    poly([(159,60),(162,60),(185,65),(191,69),(176,77),(158,84),(158,92),(184,101),(227,115),(213,115),(175,104),(153,95),(151,85),(165,77),(181,69),(181,66)],'water')
    for y in [72,81,89,94,102,110]:
        x={72:180,81:161,89:154,94:158,102:177,110:200}[y];line([(x,y),(x+4+(y-70)//9,y)],'wet')
    # levee outlines and contour bands
    for pts in [[(0,64),(112,61),(151,64)],[(0,74),(100,67),(156,65)],[(0,92),(77,83),(148,76)],[(197,67),(249,70),(303,72)],[(184,81),(240,87),(303,90)]]:
        line(pts,'bank');line([(x,y+1) for x,y in pts],'edge')
    # little field shelter in middle distance
    poly([(222,56),(242,56),(242,64),(222,64)],'hut');poly([(219,56),(229,48),(240,48),(246,56)],'roof');line([(220,56),(245,56)],'bank');line([(225,64),(225,68)],'stem');line([(239,64),(239,67)],'stem');d.rectangle((232,58,235,63),fill=p['roof']);line([(229,49),(240,49)],'light')
    # rows of small seedlings; avoid water / roof using pixel classification
    valid={p['field'],p['far'],p['shade']}; validrgb={tuple(bytes.fromhex(v[1:])) for v in valid}
    for y in range(59,116):
        if y<70 and y%2: continue
        step=max(3,int((y-45)*.14)); offset=rng.randrange(step)
        for x in range(offset,W,step):
            if rng.random()<.22 or im.getpixel((x,y)) not in validrgb:continue
            h=1+(y-57)//17
            if y>91:h+=rng.randrange(2)
            line([(x,y),(x,y-h)],'stem');d.point((x,y-h),fill=p['rice'])
            if h>=3:
                line([(x,y-1),(x-2,y-h)],'rice');d.point((x+1,y-h+1),fill=p['grain'])
    # foreground rice blades and panicles, framing the scene with clusters, not uniform noise
    for x,base,h in [(2,117,30),(9,116,26),(17,117,31),(27,117,22),(40,118,24),(49,119,16),(266,119,19),(279,117,28),(289,118,35),(300,118,31)]:
        bend=rng.choice([-1,1]);mid=x+bend*3;top=x+bend*6;yy=base-h
        line([(x,base),(mid,base-h//2),(top,yy)],'stem',1)
        for k in [-1,1]:
            poly([(x,base),(x+k*5,base-h//2),(x+k*12,base-h//2-5),(x+k*5,base-h//2+4)],'rice')
        for j in range(0,10,2):
            gx=top-bend*(j//3);gy=yy+j
            if 0<=gx<W and 0<=gy<H:
                line([(gx,gy),(gx-2,gy-1)],'grain');d.point((gx+1,gy+1),fill=p['light'])
    return im.resize((912,348),Image.Resampling.NEAREST)
if __name__=='__main__':
    for dark in [False,True]: draw(dark).save(out/('field-dark.png' if dark else 'field-light.png'))
