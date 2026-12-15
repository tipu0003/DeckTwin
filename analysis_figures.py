"""Produce benchmark figures and numerical checks from row-level results."""
from profile_fe import HERE,designs
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
def main():
    d=designs().merge(pd.read_csv(HERE/"reference.csv"),on="design_id")
    p=pd.read_csv(HERE/"predictions.csv"); s=pd.read_csv(HERE/"scores.csv")
    m=pd.read_csv(HERE/"mesh.csv"); t=pd.read_csv(HERE/"step.csv")
    graph=p[p.model=="Residual graph"].set_index("design_id")
    sec=p[p.model=="Section"].set_index("design_id")
    mesh=m[m.nx==32].set_index("design_id").join(d.set_index("design_id"),rsuffix="_ref")
    co=m[m.nx==8].set_index("design_id").loc[mesh.index]
    fine=np.stack((-1000*mesh.uz_m,mesh.fv_hz),axis=-1)
    ref=np.stack((-1000*mesh.uz_m_ref,mesh.fv_hz_ref),axis=-1)
    coarse=np.stack((-1000*co.uz_m,co.fv_hz),axis=-1)
    ae=lambda a,b:100*np.abs(a/b-1)
    out=[]
    for name,arr in [("8/8/1",coarse),("16/8/2",ref),("Residual graph",graph.loc[mesh.index,["pred_d","pred_f"]].to_numpy()),("Section",sec.loc[mesh.index,["pred_d","pred_f"]].to_numpy())]:
        e=ae(arr,fine); out.append([name,*e.mean(0),*e.max(0)])
    pd.DataFrame(out,columns=["method","mean_d","mean_f","max_d","max_f"]).to_csv(HERE/"mesh_comparison.csv",index=False)
    q=t.pivot(index="design_id",columns="substeps",values="uz_m")
    a=d.set_index("design_id");g=graph.iloc[0]; ex=d[d.design_id==g.name].iloc[0]
    macro=lambda frame:ae(frame[["pred_d","pred_f"]].to_numpy(),frame[["true_d","true_f"]].to_numpy()).mean(1)
    b=np.random.default_rng(310).integers(0,len(graph),(10000,len(graph)))
    for name in ["Direct graph","Residual RBF","Section"]:
        comp=p[p.model==name].set_index("design_id").loc[graph.index]
        diff=macro(graph)-macro(comp)
        print("paired pp residual graph minus",name,diff.mean(),np.quantile(diff[b].mean(axis=1),[.025,.975]))
    print("mesh",out)
    print("step max pct vs 8 fixed",ae(q[1],q[8]).max(),ae(q[-1],q[8]).max(),"nonlinear vs 2x linear max pct",ae(q[8],2*a.loc[q.index,"uz_m"]).max())
    print("modes",d['mode'].value_counts().to_dict(),"reaction rel max",max(abs(d.reaction_N/(9*d.pitch_mm)-1)))
    print("domain",d[["rib_h_mm","pitch_mm","slab_t_mm","fc_mpa","steel_sheet_mm","uz_m","fv_hz"]].agg(['min','max']).to_string(),"example",ex[["design_id","rib_h_mm","pitch_mm","slab_t_mm","fc_mpa","steel_sheet_mm","uz_m","fv_hz"]].to_dict(),g.to_dict())
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"axes.labelcolor":"#202c37","text.color":"#202c37"})
    fig,ax=plt.subplots(1,2,figsize=(7.25,3.02),layout="constrained")
    for axis,short,label in zip(ax,["d","f"],["Deflection (mm)","Frequency (Hz)"]):
        tr=graph["true_"+short];pred=graph["pred_"+short];lo=graph["lo_"+short];hi=graph["hi_"+short]
        axis.vlines(tr,lo,hi,color="#9cbfce",lw=1);axis.scatter(tr,pred,s=14,color="#176680",zorder=2)
        limits=[min(tr.min(),lo.min()),max(tr.max(),hi.max())];axis.plot(limits,limits,"--",lw=1,color="#805532")
        axis.set(xlabel="MAPDL reference",ylabel="Graph prediction",title=label)
    fig.savefig(HERE/"parity.pdf",bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(7.25,2.95),layout="constrained")
    for j,axis in enumerate(ax):
        data=[ae(arr,fine)[:,j] for arr in (coarse,ref,graph.loc[mesh.index,["pred_d","pred_f"]].to_numpy())]
        positions=np.arange(3); axis.boxplot(data,positions=positions,widths=.46,showfliers=False,medianprops={"color":"#18262e"})
        for i,v in enumerate(data):axis.scatter(i+np.linspace(-.10,.10,len(v)),np.sort(v),s=11,alpha=.7,color=["#ad7341","#367486","#63724a"][i])
        axis.set_xticks(positions,["Coarse FE","Reference FE","Graph"]);axis.set(ylabel="Difference from fine mesh (%)",title=["Deflection","Frequency"][j])
    fig.savefig(HERE/"refinement.pdf",bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.15,2.76));ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    def box(x,y,w,h,txt,fc):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.009,rounding_size=.018",facecolor=fc,edgecolor="#40616c",linewidth=.9))
        ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=8.6)
    def arrow(x,y,u,v):ax.annotate("",xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle="->",lw=1.1,color="#465563",shrinkA=1,shrinkB=1))
    box(.015,.37,.17,.26,"Profile and\nmaterial data","#e6eff2")
    box(.255,.69,.19,.22,"Section mechanics\n(deflection, frequency)","#eef3e7")
    box(.255,.12,.19,.22,"Ten material nodes\nand shared interfaces","#eef3e7")
    box(.53,.12,.18,.22,"Two message passes\nand mean pooling","#e6eff2")
    box(.54,.69,.17,.22,"Positive response\ncorrection","#e6eff2")
    box(.785,.69,.20,.22,"Calibrated intervals\nfor each response","#f3e9d9")
    box(.785,.12,.20,.22,"Held-out designs\nand finer mesh","#f3e9d9")
    arrow(.185,.56,.255,.78);arrow(.185,.45,.255,.25);arrow(.445,.23,.53,.23);arrow(.62,.34,.62,.69);arrow(.445,.80,.54,.80);arrow(.71,.80,.785,.8);arrow(.885,.69,.885,.34)
    fig.savefig(HERE/"workflow.pdf",bbox_inches="tight",pad_inches=.04);plt.close(fig)
if __name__=="__main__": main()
