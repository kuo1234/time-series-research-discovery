"""Render isolated measurement slices. The only overlay is the independent CAL pointer."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root=Path('private')
font=ImageFont.truetype('DejaVuSansMono.ttf',24)
ink='#162e45'


def render(v,marker):
    im=Image.new('RGB',(1024,736),'white')
    pen=ImageDraw.Draw(im)
    lo,hi=np.nanmin(v),np.nanmax(v)
    for length,top,bottom in [(61,22,300),(183,410,546),(549,578,714)]:
        curve=v[(549-length)//2:(549+length)//2]
        dx=960/(length-1)
        if length!=61:
            pen.rectangle((512-30.5*dx,top,512+30.5*dx,bottom),fill='#f0f4fa',outline='#b8c7d5',width=2)
        pts=[]
        for j,y in enumerate(curve):
            if not np.isfinite(y):
                continue
            z=.5 if hi==lo else (hi-y)/(hi-lo)
            pts.append((round(32+j*dx),round(top+5+(bottom-top-10)*z)))
        pen.line(pts,fill=ink,width=3 if length==61 else 2,joint='curve')
        if length!=61:
            continue
        assert len(pts)==61
        end=-1
        for j,(x,y) in enumerate(pts):
            pen.ellipse((x-3,y-3,x+3,y+3),fill=ink)
            pen.line((x,310,x,325 if j%5==0 else 318),fill=ink,width=3)
            if j%5==0:
                text=f'{j:02d}'
                box=pen.textbbox((x,329),text,font=font,anchor='mt')
                assert box[0]>end and box[2]<1024 and box[3]<357
                end=box[2]
                pen.text((x,329),text,font=font,fill=ink,anchor='mt')
    if marker is not None:
        x=32+16*marker
        pen.polygon([(x,359),(x-10,381),(x+10,381)],fill='#b03912')
    return im


if __name__=='__main__':
    meta=(root/'input.json').read_bytes()
    assert sha256(meta).hexdigest()=='f13606579f1b4e613e78585009bc56c7e0b8ad5b2139e8dd7aaa8ad39c156959'
    for q,r in json.loads(meta).items():
        p=root/'input'/(q+'.npy')
        assert sha256(p.read_bytes()).hexdigest()==r['sha']
        assert (r['dot'] is None)==(r['task']=='find')
        im=render(np.load(p,allow_pickle=False),r['dot'])
        im.save(root/'views'/(q+'.png'))
    print('rendered',len(json.loads(meta)))
