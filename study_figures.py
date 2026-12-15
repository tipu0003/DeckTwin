"""Publication figures for the controlled design and solver sensitivity studies."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image
from profile_fe import HERE,designs
from benchmark import FEATURES
C=["#14677B","#A95F31","#607742","#70578B","#394B59"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.2,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"lines.linewidth":1.7,"axes.labelcolor":"#253545","text.color":"#253545"})
def save(fig,n):fig.savefig(HERE/(n+".pdf"),bbox_inches="tight",pad_inches=.07);plt.close(fig)
def frame(n):return pd.read_csv(HERE/(n+".csv"))
def annotated():
    notes={
        "geometry":[("Flat top face",(.48,.37),(.12,.9)),("Trapezoidal rib",(.68,.67),(.54,.88))],
        "mesh":[("Concrete bricks",(.60,.51),(.14,.88)),("Shared interface",(.47,.63),(.31,.14)),("Steel shell",(.64,.71),(.74,.15))]}
    for nm,labels in notes.items():
        im=np.array(Image.open(next(p for p in [HERE/("ansys_"+nm+".png"),HERE/"native"/("ansys_"+nm+".png")] if p.exists())).convert("RGB"))
        fig,ax=plt.subplots(figsize=(7.1,4.5),layout="constrained")
        ax.imshow(im);ax.axis("off")
        for name,(x,y),(u,v) in labels:
            ax.annotate(name,xy=(x,1-y),xytext=(u,v),xycoords="axes fraction",textcoords="axes fraction",ha="center",va="center",fontsize=9.8,color="#182b38",bbox=dict(boxstyle="round,pad=.2",facecolor="white",edgecolor="#738493",linewidth=.6),arrowprops=dict(arrowstyle="-|>",lw=1.15,color="#25374c",shrinkA=1,shrinkB=2))
        save(fig,"annotated_"+nm)
    fig,ax=plt.subplots(figsize=(6.8,3.8),layout="constrained")
    y=np.array([0,1/8,3/8,5/8,7/8,1])*225
    z=np.array([1,1,0,0,1,1])*62.5;t=135
    ax.fill_between(y,z,t,color="#d7e2e2",edgecolor="#436268")
    ax.plot(y,z,color="#894729",lw=3,label="Folded sheet")
    ax.plot([0,225],[t,t],color="#486468");ax.text(112,100,"Concrete",ha="center")
    ax.annotate("Developed sheet length",xy=(69,18),xytext=(5,-28),arrowprops=dict(arrowstyle="->",color=C[1]),fontsize=9)
    for yv,h,lab in [(243,t,"$t$"),(-16,62.5,"$h$")]:
        ax.annotate("",xy=(yv,h),xytext=(yv,0),arrowprops=dict(arrowstyle="<->",color=C[4]));ax.text(yv+4,h/2,lab)
    ax.annotate("",xy=(225,154),xytext=(0,154),arrowprops=dict(arrowstyle="<->",color=C[4]));ax.text(112,158,"one pitch $b$",ha="center")
    for vx in y[1:-1]:ax.plot([vx,vx],[np.interp(vx,y,z),t],ls=":",color="#7d8e94",lw=.8)
    ax.set(xlim=(-30,260),ylim=(-36,174),aspect="equal");ax.axis("off")
    save(fig,"section_definition")
    fig,ax=plt.subplots(figsize=(7.1,3.0),layout="constrained")
    ax.set(xlim=(-.7,4.7),ylim=(-.55,1.55));ax.axis("off")
    for y0,c,typ in [(1,C[0],"C"),(0,C[1],"S")]:
        ax.plot(range(5),[y0]*5,color=c,zorder=0)
        for i in range(5):
            ax.scatter(i,y0,s=540,color=c,zorder=2);ax.text(i,y0,typ+str(i+1),ha="center",va="center",color="white",weight="bold",zorder=3)
    for i in range(5):ax.plot([i,i],[0,1],color="#737d80",lw=1.8,zorder=0)
    ax.text(2,1.37,"Concrete bands",ha="center",color=C[0]);ax.text(2,-.4,"Steel segments",ha="center",color=C[1])
    save(fig,"material_graph")
def plots():
    d=designs();mesh=frame("reference")
    data=d.merge(mesh,on="design_id");r=frame("controlled_responses").query("nx==32")
    fig,ax=plt.subplots(1,2,figsize=(7.45,3.15),layout="constrained")
    for j,(key,title) in enumerate([("deflection_mm","Deflection (mm)"),("fv_hz","Frequency (Hz)")]):
        for i,h in enumerate([45,62.5,80]):
            sub=r.query("rib_h_mm==@h and pitch_mm==225 and fc_mpa==37.5 and steel_sheet_mm==1").sort_values("slab_t_mm")
            ax[j].plot(sub.slab_t_mm,sub[key],marker=["o","s","^"][i],color=C[i],label=f"{h:g} mm rib")
        ax[j].set(xlabel="Overall depth (mm)",ylabel=title,xticks=[115,135,155])
    ax[0].legend(frameon=False,fontsize=8);save(fig,"controlled_effects")
    fig,ax=plt.subplots(1,2,figsize=(7.4,3.15),layout="constrained")
    for si,(split,g) in enumerate(data.groupby("split",sort=False)):
        ax[0].scatter(g.slab_t_mm,g.rib_h_mm,s=10,alpha=.65,color=C[si],label=split.capitalize())
    ax[0].legend(fontsize=7.2,frameon=False,ncol=2);ax[0].set(xlabel="Total depth (mm)",ylabel="Rib height (mm)")
    for j,(gauge,g) in enumerate(data.groupby("steel_sheet_mm")):ax[1].scatter(-1000*g.uz_m,g.fv_hz,color=C[j],s=10,alpha=.65,label=f"{gauge:.1f} mm")
    ax[1].set(xlabel="Reference deflection (mm)",ylabel="Vertical frequency (Hz)");ax[1].legend(fontsize=8,frameon=False)
    save(fig,"design_coverage")
    bond=frame("bond_sensitivity");bond=bond[np.isfinite(bond.chi)&(bond.chi>0)]
    q=bond.groupby("chi").increase_pct.quantile([.05,.5,.95]).unstack()
    fig,ax=plt.subplots(figsize=(6.5,3.5),layout="constrained")
    ax.fill_between(q.index,q[.05],q[.95],color="#BEDCE1",label="5th–95th percentiles");ax.plot(q.index,q[.5],"o-",color=C[0],label="Median")
    ax.set(xscale="log",yscale="log",xlabel="Dimensionless interface stiffness, χ",ylabel="Increase over bonded deflection (%)");ax.grid(axis="y",alpha=.2);ax.legend(frameon=False)
    save(fig,"partial_interaction")
    sh=frame("design_shift")
    names=["Section","Direct graph","Residual ridge","Residual RBF","Residual graph"]
    fig,ax=plt.subplots(1,2,figsize=(7.3,3.6),layout="constrained")
    for j,kind in enumerate(["Deep rib","Thick sheet"]):
        z=sh[sh.scenario==kind];ys=np.arange(len(names))
        for k,tar in enumerate(["d","f"]):
            val=[100*np.abs(g["pred_"+tar]/g["true_"+tar]-1).mean() for n in names for g in [z[z.model==n]]]
            ax[j].scatter(val,ys+(k-.5)*.16,color=C[k],marker=["o","s"][k],label=["Deflection","Frequency"][k])
        ax[j].set(xscale="log",yticks=ys,yticklabels=names if j==0 else [],xlabel="Mean relative error (%)",title=kind+" holdout");ax[j].invert_yaxis();ax[j].grid(axis="x",alpha=.22)
    ax[1].legend(frameon=False,fontsize=8);save(fig,"shift_comparison")
    g=frame("fine_intervals");fig,ax=plt.subplots(1,2,figsize=(7.4,3.5),layout="constrained")
    for j,tar in enumerate(["d","f"]):
        base=g[g.calibration=="Reference calibration"].sort_values("design_id")
        fresh=g[g.calibration=="Fine calibration"].sort_values("design_id")
        ids=np.arange(1,len(base)+1);v=fresh["fine_"+tar];pr=fresh["pred_"+tar]
        for z,fc,lab in [(fresh,"#bfd8df","Fine calibration"),(base,"#c7834c","Reference calibration")]:
            ax[j].fill_between(ids,100*(z["lo_"+tar]/pr.to_numpy()-1),100*(z["hi_"+tar]/pr.to_numpy()-1),color=fc,label=lab)
        ax[j].scatter(ids,100*(v/pr-1),color="#263948",s=10,label="Fine solution")
        ax[j].set(title=["Deflection","Frequency"][j],xlabel="Confirmation design (ordered by ID)",ylabel="Offset from graph prediction (%)")
    ax[0].legend(fontsize=7.2,frameon=False);save(fig,"mesh_intervals")
    s=frame("scores"); fig,(ax,curve)=plt.subplots(1,2,figsize=(8.1,3.9),layout="constrained",gridspec_kw={"width_ratios":[1.,1.08]})
    yy=np.arange(len(s));ax.scatter(s.latency_ms,yy,color=C[0]);ax.set(yticks=yy,yticklabels=s.model,xscale="log",xlabel="Single-design prediction and interval time (ms)");ax.invert_yaxis();ax.grid(axis="x",alpha=.22)
    ax2=ax.twiny();ax2.scatter(s.kib,yy,marker="s",facecolor="none",edgecolor=C[1]);ax2.set_xscale("log");ax2.set_xlabel("Serialised state (KiB)",color=C[1]);ax.tick_params(axis="x",colors=C[0]);ax2.tick_params(axis="x",colors=C[1]);ax.xaxis.label.set_color(C[0])
    vals=frame("budget_results"); vals["macro"]=(vals.delta_mre+vals.freq_mre)/2
    for k,(label,g) in enumerate(vals.groupby("policy",sort=False)):
        quant=g.groupby("n_labels").macro.quantile([.25,.5,.75]).unstack()
        curve.plot(quant.index,quant[.5],marker=["o","^","s"][k],ms=4,color=C[k],label=label)
        curve.fill_between(quant.index,quant[.25],quant[.75],color=C[k],alpha=.10)
    curve.set(xlabel="Revealed reference designs",ylabel="Two-target mean error (%)",yscale="log",xticks=[24,48,96,144,176]);curve.legend(fontsize=7,frameon=False)
    save(fig,"model_cost")
    path=frame("load_path");harm=frame("harmonic")
    fig,ax=plt.subplots(figsize=(6.75,3.65),layout="constrained")
    for i,(id_,g) in enumerate(path.groupby("design_id",sort=False)):
        ax.plot(-1000*g.uz_m,g.pressure_Pa/1000,color=C[i],marker=["o","s","^","D"][i],ms=3,label=f"Design {int(id_)}")
    ax.axvline(12,ls="--",color="#3c4b50",lw=1,label="$L/250$");ax.set(xlabel="Centre deflection (mm)",ylabel="Applied pressure (kPa)");ax.legend(frameon=False,ncol=2,fontsize=8)
    save(fig,"load_paths")
    fig,ax=plt.subplots(1,2,figsize=(7.35,3.45),layout="constrained")
    for i,(id_,g) in enumerate(harm.groupby("design_id",sort=False)):
        rr=mesh[mesh.design_id==id_].iloc[0];amp=np.hypot(g.real_uz_m,g.imag_uz_m)
        ax[0].plot(g.f_Hz,1e6*amp,color=C[i],label=str(int(id_)))
        ax[1].plot(g.f_Hz/rr.fv_hz,amp/(-rr.uz_m/3000),color=C[i],ls=["-","--","-.",":"][i])
    ax[0].set(xlabel="Forcing frequency (Hz)",ylabel="Amplitude per 1 Pa (µm)");ax[1].set(xlabel="Forcing / bending frequency",ylabel="Dynamic / static amplitude");ax[0].legend(frameon=False,fontsize=7.8)
    save(fig,"harmonic_response")
if __name__=="__main__":annotated();plots()
