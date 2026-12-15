"""Frame the native MAPDL contours and their original colour legends for print."""
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
def main():
    tags={"deflection":"Vertical displacement (m)","mode":"Vertical modal displacement (normalised)","concrete_stress":"Concrete longitudinal stress (Pa)","steel_stress":"Steel longitudinal stress (Pa)","plastic_strain":"Steel equivalent plastic strain"}
    for name,title in tags.items():
        im=np.asarray(Image.open(next(p for p in [HERE/("ansys_"+name+".png"),HERE/"native"/("ansys_"+name+".png")] if p.exists())).convert("RGB"))
        h,w=im.shape[:2]; y,x=np.ogrid[:h,:w]
        colour=(im.max(2).astype(float)-im.min(2)>65)
        def bbox(mask):
            yy,xx=np.where(mask)
            return min(xx),min(yy),max(xx),max(yy)
        body=bbox(colour&(x<w*.744)&(y>h*.14)&(y<h*.95));leg=bbox(colour&(x>w*.751)&(y<h*.65))
        # Keep the native legend's numeric values as printed, stopping at nearby whitespace.
        x0,y0,x1,y1=body;bodyim=im[max(0,y0-36):min(h,y1+38),max(0,x0-32):min(int(w*.75),x1+32)]
        lx,ly,rx,ry=leg
        sub=im[max(0,ly-18):min(h,ry+18),max(0,lx-14):]
        ink=np.where(sub.min(2)<190)
        right=max(ink[1])+12
        legend=sub[:,:right]
        fig,(a,l)=plt.subplots(1,2,figsize=(7.3,2.95),gridspec_kw={"width_ratios":[4.8,1.17]},layout="constrained")
        a.imshow(bodyim);l.imshow(legend)
        a.set_title(title,fontsize=11,color="#244451",loc="left",pad=7)
        for ax in (a,l):ax.axis("off")
        fig.savefig(HERE/("field_"+name+".pdf"),bbox_inches="tight",pad_inches=.06,dpi=340)
        plt.close(fig)
        print(name,body,leg,bodyim.shape,legend.shape)
if __name__=="__main__":main()
