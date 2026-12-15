"""Independent nonlinear load paths and direct, damped harmonic solutions."""
from profile_fe import *
from shutil import copy2
def top(r,pressure,nx=16,ny=8,nz=2):
    force=[]
    for i in range(nx+1):
        for j in range(ny+1):
            nid=1+(i*(ny+1)+j)*(nz+1)+nz
            w=(.5 if i in (0,nx) else 1)*(.5 if j in (0,ny) else 1)
            force.append(f"f,{nid},fz,{-pressure*3*r.pitch_mm*.001*w/nx/ny:.12g}")
    return force
def mesh(r):
    return commands(r,16,8,2).split("finish\n/solu\nantype,modal")[0].replace("keyopt,2,3,2","keyopt,2,3,2\nkeyopt,2,8,2")
MID=1+(8*9+4)*3+2
def path_case(r,plot):
    p0=3000*.012/abs(r.uz_m)
    es=(200 if r.steel_grade<=400 else 205)*1e9
    a=[mesh(r),f"tb,biso,2,1,2",f"tbdata,1,{r.steel_grade*1e6:.12g},{.01*es:.12g}","finish","/solu","antype,static","nlgeom,on","autots,on","nsubst,2,32,1","kbc,0","outres,all,last"]
    for k in range(1,17):a += [*top(r,p0*k/8),f"time,{k/8}","solve"]
    a+=["finish","/post1"]
    for k in range(1,17):
        a +=[f"set,{k},last","allsel,all",f"*get,uz,node,{MID},u,z","*get,tt,active,0,set,time","reac=0"]
        for i in (0,16):
            for j in range(9):a +=[f"*get,re,node,{1+(i*9+j)*3},rf,fz","reac=reac+re"]
        a+=["esel,s,type,,2","esel,r,cent,x,1,2","shell,bot","etable,plb,eppl,eqv","esort,etab,plb","*get,pb,sort,0,max","eusort","shell,top","etable,plt,eppl,eqv","esort,etab,plt","*get,pt,sort,0,max","eusort","ep=MAX(pb,pt)","allsel,all","*cfopen,data,txt,,append",f"*vwrite,{float(r.design_id)},{float(k)},{p0*k/8:.10g},uz,reac,ep,tt","(2(F8.0,1X),5(E19.11,1X))","*cfclos","etable,eras"]
    if plot:
        a+=["esel,s,type,,2","nsle,s","shell,bot","/show,png","/rgb,index,100,100,100,0","/rgb,index,0,0,0,15","/gfile,1800","/view,1,1,1.6,-.8","/vup,1,z","/edge,1,0","/dscale,1,1","/title,Steel deck equivalent plastic strain - final load step","plesol,eppl,eqv","/show,close","allsel,all"]
    return "\n".join(a)+"\nfinish\n"
def harmonic_case(r):
    f0=r.fv_hz;beta=.04/(2*np.pi*f0)
    # HARFRQ excludes the lower endpoint and includes the upper endpoint.
    a=[mesh(r),"finish","/solu","antype,harmic","hropt,full",f"betad,{beta:.14g}","kbc,1","outres,all,all",*top(r,1),f"harfrq,{.69*f0:.14g},{1.30*f0:.14g}","nsubst,61","solve","finish","/post1"]
    for k in range(1,62):
        a +=[f"set,1,{k},,0",f"*get,ur,node,{MID},u,z","*get,freq,active,0,set,freq",f"set,1,{k},,1",f"*get,ui,node,{MID},u,z","*cfopen,data,txt,,append",f"*vwrite,{float(r.design_id)},{float(k)},freq,ur,ui","(2(F8.0,1X),3(E20.12,1X))","*cfclos"]
    return "\n".join(a)+"\nfinish\n"
def main(kind):
    rows=designs().merge(pd.read_csv(HERE/"reference.csv"),on="design_id").query("split=='test'").iloc[:4]
    path=RUN/kind;path.mkdir(exist_ok=True)
    for fn in list(path.glob("data.txt"))+list(path.glob("pathrun*.png")):fn.unlink()
    with (path/"solve.inp").open("w",encoding="ascii") as st:
        for i,(_,r) in enumerate(rows.iterrows()):
            st.write(path_case(r,int(r.design_id)==1040) if kind=="load_path" else harmonic_case(r))
        st.write("/exit,nosav\n")
    exe=Path(os.environ["AWP_ROOT261"])/"ansys/bin/winx64/ANSYS261.exe"
    tic=time.perf_counter()
    code=subprocess.run([str(exe),"-b","-smp","-np","2","-j","pathrun","-i","solve.inp","-o","solve.out"],cwd=path).returncode
    print(kind,code,time.perf_counter()-tic,flush=True)
    cols="design_id k pressure_Pa uz_m reaction_N max_ep load_factor" if kind=="load_path" else "design_id k f_Hz real_uz_m imag_uz_m"
    df=pd.read_csv(path/"data.txt",sep=r"\s+",header=None,names=cols.split())
    print(df.groupby("design_id").agg(["min","max"]).to_string())
    if code or len(df)!=(64 if kind=="load_path" else 244):raise RuntimeError("Check solver diagnostics")
    if kind=="load_path":
        chk=df.merge(rows[["design_id","pitch_mm"]],on="design_id")
        np.testing.assert_allclose(chk.reaction_N,chk.pressure_Pa*.003*chk.pitch_mm,rtol=2e-4)
        np.testing.assert_allclose(chk.load_factor,chk.k/8)
        copy2(next(path.glob("pathrun*.png")),HERE/"ansys_plastic_strain.png")
    else:
        chk=df.merge(rows[["design_id","fv_hz"]],on="design_id")
        np.testing.assert_allclose(chk.f_Hz/chk.fv_hz,.69+chk.k*.01,rtol=1e-6)
    df.to_csv(HERE/(kind+".csv"),index=False)
if __name__=="__main__":main(sys.argv[1])
