import gzip, struct, zipfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import affine_transform
import contourpy
import argparse
parser = argparse.ArgumentParser(description="Render Moe and Vlad Otsu contours on PS-OCT reflectivity.")
parser.add_argument("pilot", type=Path, help="Extracted BCM_UNet_cross_animal directory")
parser.add_argument("--output", type=Path, default=Path("outputs/contours"))
args = parser.parse_args()
root = args.pilot
def load(path):
    raw=gzip.open(path,'rb').read()
    shape=struct.unpack_from('<3h',raw,42)
    dtype={2:'u1',16:'<f4'}[struct.unpack_from('<h',raw,70)[0]]
    offset,slope,inter=struct.unpack_from('<3f',raw,108)
    assert (slope,inter)==(1,0)
    affine=np.eye(4)
    affine[:3]=np.frombuffer(raw,'<f4',12,280).reshape(3,4)
    return np.frombuffer(raw,dtype,offset=int(offset)).reshape(shape,order='F'),affine
scale=4
green='#78df75'
red='#ff6863'
def render(a,m,window):
    gray=np.uint8(255*np.clip((a-window[0])/(window[1]-window[0]),0,1))
    im=Image.fromarray(gray).resize((m.shape[1]*scale,m.shape[0]*scale),Image.Resampling.BILINEAR).convert('RGB')
    draw=ImageDraw.Draw(im)
    tissue=np.isin(m,[1,2])
    for line in contourpy.contour_generator(z=tissue.astype(float)).lines(.5):
        draw.line([tuple(p) for p in (line+.5)*scale],fill=green,width=2)
    for axis in [0,1]:
        u,v=(m[:-1],m[1:]) if axis==0 else (m[:,:-1],m[:,1:])
        for y,x in np.argwhere(((u==1)&(v==2))|((u==2)&(v==1))):
            pt=(x*scale,(y+1)*scale,(x+1)*scale,(y+1)*scale) if axis==0 else ((x+1)*scale,y*scale,(x+1)*scale,(y+1)*scale)
            draw.line(pt,fill=red,width=2)
    return im
out=args.output
out.mkdir(parents=True, exist_ok=True)
preview=Image.new('RGB',(1472,530),'#141414')
draw=ImageDraw.Draw(preview)
font=ImageFont.truetype('DejaVuSans.ttf',22)
with zipfile.ZipFile(out/'BCM_contours.zip','w') as archive:
    for name,axis,left in [('Moe',1,8),('Vlad',0,660)]:
        m,ma=load(root/'results'/name/'Otsu.nii.gz')
        a,aa=load(root/'inputs'/name/'Ref.nii.gz')
        _,ra=load(root/'inputs'/f'{name}_MRI_reference.nii.gz')
        if name=='Moe': a=a[90:250,70:270]
        else: assert np.allclose(aa,ra)
        tr=np.linalg.solve(ra,ma)
        a=affine_transform(a,tr[:3,:3],tr[:3,3],output_shape=m.shape,order=0)
        window=np.percentile(a[a>0],[1,99])
        for i in range(m.shape[axis]):
            section=lambda vol: np.flipud(vol.take(i,axis=axis).T)
            im=render(section(a),section(m),window)
            with archive.open(f'{name}/{name}_{i:03}.png','w') as f: im.save(f,format='PNG')
            if i==m.shape[axis]//2:
                preview.paste(im,(left,38));draw.text((left,5),f'{name}  ·  Section {i}',font=font,fill='white')
    archive.write(__file__, 'render_contours.py')
    archive.writestr('README.txt','Otsu predictions on PS-OCT reflectivity. Green traces gray or white tissue against other labels. Red traces shared gray/white edges. All sections, zero-based, on the previous MRI-grid pilot. Some peripheral sections contain little or no tissue. The grayscale window uses positive reflectivity percentiles 1 and 99 per animal. For reproduction, run python render_contours.py PATH_TO_EXTRACTED_PILOT.')
draw.text((15,487),'Green   Tissue boundary',font=font,fill=green)
draw.text((380,487),'Red   Gray–white interface',font=font,fill=red)
preview.save(out/'BCM_contours.png')
with zipfile.ZipFile(out/'BCM_contours.zip') as z:
    assert len([x for x in z.namelist() if x.endswith('.png')])==370 and z.testzip() is None
