from pathlib import Path
import numpy as np,pandas as pd
from profile_fe import HERE,designs
r=pd.read_csv(HERE/"controlled_responses.csv").query("nx==32")
def val(a,b,c,d,e):
    z=r[(r.rib_h_mm==a)&(r.pitch_mm==b)&(r.slab_t_mm==c)&(r.fc_mpa==d)&(r.steel_sheet_mm==e)].iloc[0]
    return z["deflection_mm"],z["fv_hz"]
keys=[("Rib height (mm)",0,45,80),("Pitch (mm)",1,175,275),("Total depth (mm)",2,115,155),("Concrete strength (MPa)",3,25,50),("Sheet gauge (mm)",4,.9,1.2)]
res=[]
for tag,j,v0,v1 in keys:
    a=[62.5,225,135,37.5,1];b=a.copy();a[j]=v0;b[j]=v1
    u=np.array(val(*a));v=np.array(val(*b));res.append([tag,v0,v1,*u,*v,*(100*(v/u-1))])
ct=pd.DataFrame(res,columns="variable low high d_low f_low d_high f_high pct_d pct_f".split());ct.to_csv(HERE/"controlled_contrasts.csv",index=False);print(ct.to_string(index=False))
p=pd.read_csv(HERE/"load_path.csv");hd=pd.read_csv(HERE/"harmonic.csv");ref=pd.read_csv(HERE/"reference.csv").set_index("design_id");ds=designs().set_index("design_id")
rr=[];hh=[]
for id_,g in p.groupby("design_id",sort=False):
    u=-g.uz_m.to_numpy()*1000;q=g.pressure_Pa.to_numpy()/1000
    q12=np.interp(12,u,q); ep=g.max_ep.to_numpy(); ix=np.flatnonzero(ep>1e-7)
    first=ix[0] if len(ix) else None
    rr.append([int(id_),q12,3*ds.loc[id_,"pitch_mm"]*.001*q12,q[-1],u[-1],0 if first is None else q[max(0,first-1)],0 if first is None else q[first],ep[-1]])
    h=hd[hd.design_id==id_];amp=np.hypot(h.real_uz_m.to_numpy(),h.imag_uz_m.to_numpy());k=np.argmax(amp);f=h.f_Hz.iloc[k]
    hh.append([int(id_),ref.loc[id_,"fv_hz"],f,float(amp[k])*1e6,float(amp[k])/(-ref.loc[id_,"uz_m"]/3000),(2*np.pi*f)**2*amp[k]/np.sqrt(2)])
pc=pd.DataFrame(rr,columns="id q12_kPa load12_kN last_kPa last_mm pl_lo_kPa pl_hi_kPa final_ep".split());pc.to_csv(HERE/"path_events.csv",index=False);print(pc.to_string(index=False))
hc=pd.DataFrame(hh,columns="id modal_Hz peak_Hz peak_um amp_ratio arms_ms2_per_Pa".split());hc.to_csv(HERE/"harmonic_peaks.csv",index=False);print(hc.to_string(index=False))
print(pd.read_csv(HERE/"decision_metrics.csv").query("model in ['Residual graph','Section','Residual RBF']").to_string(index=False))
z=pd.read_csv(HERE/"design_shift.csv")
for (name,model),g in z.groupby(["scenario","model"]):
    if model in ["Residual graph","Residual RBF"]:print(name,model,[g["true_"+k].between(g["lo_"+k],g["hi_"+k]).sum() for k in ["d","f"]])
