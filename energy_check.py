"""Same-state virtual-work check for the four elastic service cases."""
from response_cases import *
def energy_case(r):
    a=[mesh(r),"finish","/solu","antype,static","nlgeom,off","autots,off","nsubst,1","outres,all,all",*top(r,3000),"solve","finish","/post1","set,last","allsel,all","etable,snrg,sene","ssum","*get,uu,ssum,0,item,snrg","ww=0"]
    for line in top(r,3000):
        _,nid,_,force=line.split(",")
        a += [f"*get,du,node,{nid},u,z",f"ww=ww+({force})*du/2"]
    a += ["*cfopen,data,txt,,append",f"*vwrite,{float(r.design_id)},uu,ww","(F8.0,1X,2(E21.13,1X))","*cfclos","finish"]
    return "\n".join(a)+"\n"
if __name__=="__main__":
    rows=designs().query("split=='test'").iloc[:4]
    path=RUN/"energy";path.mkdir(exist_ok=True)
    if (path/"data.txt").exists():(path/"data.txt").unlink()
    (path/"solve.inp").write_text("".join(energy_case(r) for _,r in rows.iterrows())+"/exit,nosav\n",encoding="ascii")
    exe=Path(os.environ["AWP_ROOT261"])/"ansys/bin/winx64/ANSYS261.exe"
    ret=subprocess.run([str(exe),"-b","-smp","-np","2","-j","energy","-i","solve.inp","-o","solve.out"],cwd=path)
    df=pd.read_csv(path/"data.txt",sep=r"\s+",header=None,names=["design_id","strain_energy_J","external_work_J"])
    df["relative_difference"]=abs(df.strain_energy_J/df.external_work_J-1)
    print(ret.returncode,df.to_string(index=False))
    assert ret.returncode==0 and len(df)==4 and (df.strain_energy_J>0).all() and max(df.relative_difference)<.02
    df.to_csv(HERE/"energy_check.csv",index=False)
