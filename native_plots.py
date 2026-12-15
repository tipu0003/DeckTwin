"""Create native MAPDL raster exports using the same reference case and element deck."""
from profile_fe import *
def main():
    r=designs().query("split=='test'").iloc[0]
    width=r.pitch_mm/1000; t=r.slab_t_mm/1000; h=r.rib_h_mm/1000
    path=RUN/"graphics"; path.mkdir(exist_ok=True)
    for f in path.glob("*.png"): f.unlink()
    setup=["/show,png","/gfile,1800","/graphics,power","/triad,off","/pnum,node,0","/number,1","/view,1,1,-1.6,.85","/vup,1,z","/auto,1","/replot"]
    geo=["finish","/clear,nostart","/prep7"]
    y=np.array([0,.125,.375,.625,.875,1])*width
    z=np.array([h,h,0,0,h,h])
    count=0
    # Independent solid geometry of a short length of the same transverse section.
    for j in range(5):
        pts=[(x,Y,Z) for x in (0,.3) for Y,Z in [(y[j],z[j]),(y[j+1],z[j+1]),(y[j+1],t),(y[j],t)]]
        for ix,(x,Y,Z) in enumerate(pts,1): geo.append(f"k,{count+ix},{x},{Y},{Z}")
        geo.append("v,"+",".join(str(count+i) for i in range(1,9)))
        count+=8
    settings="/rgb,index,100,100,100,0\n/rgb,index,0,0,0,15\n/gfile,1800\n/graphics,power\n/triad,off\n/number,1\n/view,1,1,-1.6,.85\n/vup,1,z\n/auto,1\n"
    geo+=["/show,png",settings,"/title,Profile geometry - 0.30 m longitudinal cutaway","/edge,1,1","vplot","/show,close","finish"]
    cmd=commands(r,16,8,2,0)
    first=cmd.index("finish\n/solu\nantype,modal")
    cmd=cmd[:first]+"/show,png\n"+settings+"/pnum,mat,1\n/eshape,1\n/edge,1,0\n/title,Concrete solids and deck shells - end region\nesel,s,cent,x,0,.56\neplot\nallsel,all\n/show,close\n"+cmd[first:]
    anchor="finish\n/solu\nantype,static"
    cmd=cmd.replace(anchor,"set,1,imode\n/show,png\n"+settings+"/edge,1,0\n/dscale,1,auto\n/title,Vertical bending mode - arbitrary normalization\nplnsol,u,z\n/show,close\n"+anchor)
    cmd=cmd.replace("set,last\n","set,last\n/show,png\n"+settings+"/edge,1,0\n/dscale,1,1\n/title,Service vertical displacement (m) - 3 kPa\nplnsol,u,z\n/show,close\n")
    stress=""
    for typ,body in [(1,"Concrete"),(2,"Steel deck")]:
        stress+="/show,png\n"+settings+"/pnum,mat,0\n/edge,1,0\n/dscale,1,1\nrsys,0\n"
        stress+=f"esel,s,type,,{typ}\nnsle,s\n"
        if typ==2: stress+="shell,bot\n"
        stress+=f"/title,{body} - longitudinal normal stress (Pa)\nplesol,s,x\nallsel,all\n/show,close\n"
    cmd=cmd.replace("*get,tend,active",stress+"*get,tend,active")
    (path/"views.inp").write_text("\n".join(geo)+"\n"+cmd+"\n/exit,nosav\n")
    exe=Path(os.environ["AWP_ROOT261"])/"ansys/bin/winx64/ANSYS261.exe"
    ret=subprocess.run([str(exe),"-b","-smp","-np","2","-j","native","-i","views.inp","-o","views.out"],cwd=path)
    from shutil import copy2
    figs=sorted(path.glob("native*.png"))
    print(ret.returncode,[(x.name,x.stat().st_size) for x in figs])
    if len(figs)!=6 or ret.returncode: raise RuntimeError("Check graphics log")
    for f,key in zip(figs,["geometry","mesh","mode","deflection","concrete_stress","steel_stress"]): copy2(f,HERE/("ansys_"+key+".png"))
if __name__=="__main__":main()
