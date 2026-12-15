"""Generate and run the paired serviceability benchmark. SI units throughout."""
from pathlib import Path
import os, sys, tempfile, subprocess, time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 261215
RUN = Path(tempfile.gettempdir()) / "deck_profile_261215_v1"
RUN.mkdir(exist_ok=True)
def designs():
    df = pd.read_csv(HERE / "designs.csv")
    df["steel_grade"] = df.steel_sheet_mm.map({0.9:350.,1.0:400.,1.2:450.})
    if len(df)!=320 or df.design_id.nunique()!=320 or df.steel_grade.isna().any():
        raise ValueError("Invalid design manifest")
    return df
def controlled_designs():
    from itertools import product
    rows=[]
    for rib,depth,pitch in product((45.,62.5,80.),(115.,135.,155.),(175.,225.,275.)):
        rows.append([rib,pitch,depth,37.5,1.])
    for strength,sheet in product((25.,37.5,50.),(.9,1.,1.2)):
        rows.append([62.5,225.,135.,strength,sheet])
    df=pd.DataFrame(rows,columns=["rib_h_mm","pitch_mm","slab_t_mm","fc_mpa","steel_sheet_mm"]).drop_duplicates().reset_index(drop=True)
    df["design_id"]=10000+df.index
    df["steel_grade"]=df.steel_sheet_mm.map({.9:350.,1.:400.,1.2:450.})
    return df
def commands(r, nx, ny,nz, nonlinear=0):
    length, width, height, rib = 3.,r.pitch_mm/1000,r.slab_t_mm/1000,r.rib_h_mm/1000
    ec = 4700*np.sqrt(r.fc_mpa)*1e6
    es = (200 if r.steel_grade<=400 else 205)*1e9
    # bottom at crest in the two edge bands, valley through the centre
    zbot = np.interp(np.arange(ny+1)/ny,[0,.125,.375,.625,.875,1],[rib,rib,0,0,rib,rib])
    def node(i,j,k): return 1+(i*(ny+1)+j)*(nz+1)+k
    a=["finish","/clear,nostart","/nopr","/prep7","et,1,185","keyopt,1,2,2","et,2,181","keyopt,2,3,2",
       f"mp,ex,1,{ec:.12g}","mp,prxy,1,.2","mp,dens,1,2400",f"mp,ex,2,{es}","mp,prxy,2,.3","mp,dens,2,7850",
       "sectype,1,shell",f"secdata,{r.steel_sheet_mm/1000},2,0,3","secoffset,top"]
    for i in range(nx+1):
        for j in range(ny+1):
            for k in range(nz+1):
                a.append(f"n,{node(i,j,k)},{length*i/nx:.12g},{width*j/ny:.12g},{zbot[j]+(height-zbot[j])*k/nz:.12g}")
    a+=["type,1","mat,1"]
    for i in range(nx):
        for j in range(ny):
            corners=[(i,j),(i+1,j),(i+1,j+1),(i,j+1)]
            for k in range(nz):
                a.append("e,"+",".join(str(node(x,y,z)) for z in (k,k+1) for x,y in corners))
    a+=["type,2","mat,2","secnum,1"]
    for i in range(nx):
        for j in range(ny):
            a.append("e,"+",".join(str(node(x,y,0)) for x,y in [(i,j),(i+1,j),(i+1,j+1),(i,j+1)]))
    for i in (0,nx):
        for j in range(ny+1):
            a.append(f"d,{node(i,j,0)},uz,0")
    for i in (0,nx): a.append(f"d,{node(i,ny//2,0)},uy,0")
    a += [f"d,{node(0,ny//2,0)},ux,0","finish","/solu","antype,modal","modopt,lanb,6","mxpand,6","solve","finish","/post1","set,first","pfmax=-1","fvert=0","imode=0"]
    for m in range(1,7):
        a += [f"*get,pf,mode,{m},pfact,,direc,z","pf=abs(pf)","*if,pf,gt,pfmax,then","pfmax=pf",f"*get,fvert,mode,{m},freq",f"imode={m}","*endif"]
    a+=["finish","/solu","antype,static","eqslv,sparse","kbc,0", "nlgeom,on" if nonlinear else "nlgeom,off","autots,on" if nonlinear==-1 else "autots,off", "nsubst,4,32,1" if nonlinear==-1 else f"nsubst,{max(1,nonlinear)}"]
    q=6000 if nonlinear else 3000
    for i in range(nx+1):
        for j in range(ny+1):
            f=-q*length*width/nx/ny*(.5 if i in [0,nx] else 1)*(.5 if j in [0,ny] else 1)
            a.append(f"f,{node(i,j,nz)},fz,{f:.12g}")
    a+=["outres,all,last","time,1","solve","finish","/post1","set,last","*get,tend,active,0,set,time",f"*get,uzmid,node,{node(nx//2,ny//2,nz)},u,z","reac=0"]
    for i in [0,nx]:
        for j in range(ny+1): a+= [f"*get,rr,node,{node(i,j,0)},rf,fz","reac=reac+rr"]
    a += ["*cfopen,results,txt,,append",f"*vwrite,{float(r.design_id)},{float(nx)},{float(ny)},{float(nz)},{float(nonlinear)},uzmid,fvert,reac,imode,tend",
          "(5(F8.0,1X),3(E20.12,1X),F5.0,1X,F10.6)","*cfclos","finish"]
    return "\n".join(a)+"\n"
def run(which):
    df=designs()
    if which=="pilot": tasks=[(df.iloc[0],16,8,2,0)]
    elif which=="reference": tasks=[(r,16,8,2,0) for _,r in df.iterrows()]
    elif which=="mesh": tasks=[(r,nx,ny,nz,0) for _,r in df[df.split=="test"].iloc[:16].iterrows() for nx,ny,nz in [(8,8,1),(32,16,4)]]
    elif which=="fine_confirmation":
        tasks=[(r,32,16,4,0) for _,r in df[df.split=="test"].iloc[16:].iterrows()]
    elif which=="fine_calibration":
        tasks=[(r,32,16,4,0) for _,r in df[df.split=="calibration"].iterrows()]
    elif which=="controlled":
        tasks=[(r,nx,ny,nz,0) for _,r in controlled_designs().iterrows() for nx,ny,nz in [(16,8,2),(32,16,4)]]
    elif which=="quality":
        steep=df[90+np.degrees(np.arctan(4*df.rib_h_mm/df.pitch_mm))>155]
        sample=pd.concat([steep,df[df.split=="test"].iloc[:4]]).drop_duplicates("design_id")
        tasks=[(r,nx,ny,nz,0) for _,r in sample.iterrows() for nx,ny,nz in [(32,16,4),(48,24,6)]]
    elif which=="step": tasks=[(r,16,8,2,n) for _,r in df[df.split=="test"].iloc[:6].iterrows() for n in [1,8,-1]]
    else: raise ValueError(which)
    path=RUN/which;path.mkdir(exist_ok=True)
    out=path/"results.txt"
    if out.exists(): out.unlink()
    with (path/"solve.inp").open("w",encoding="ascii") as stream:
        for case in tasks: stream.write(commands(*case))
        stream.write("/exit,nosav\n")
    exe=Path(os.environ.get("AWP_ROOT261",r"C:\Program Files\ANSYS Inc\v261"))/"ansys/bin/winx64/ANSYS261.exe"
    cmd=[str(exe),"-b","-smp","-np","2","-j","deck","-i","solve.inp","-o","solve.out"]
    t=time.perf_counter()
    code=subprocess.run(cmd,cwd=path).returncode
    duration=time.perf_counter()-t
    print(which,code,duration,flush=True)
    if not out.exists():
        print((path/"solve.out").read_text(errors="replace")[-5000:]);raise RuntimeError("Missing solver output")
    result=pd.read_csv(out,sep=r"\s+",header=None,names="design_id nx ny nz substeps uz_m fv_hz reaction_N mode loadtime".split())
    result.to_csv(HERE/(which+".csv"),index=False)
    (HERE/(which+"_time.txt")).write_text(str(duration))
    if code or len(result)!=len(tasks) or not np.allclose(result.loadtime,1): raise RuntimeError("Incomplete solver campaign")
if __name__=="__main__": run(sys.argv[1])
