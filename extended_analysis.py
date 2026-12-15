"""Bond sensitivity, controlled FE cases, design shifts and decision metrics."""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,kendalltau
import benchmark as b
from predict import read_model
from profile_fe import controlled_designs
H=b.HERE
def partial(d):
    x=d[b.FEATURES].to_numpy();low,n=b.encode(x);A=n[:,:,2];cen=n[:,:,3];J=n[:,:,4];E=n[:,:,5]
    weights=A*E
    EA=np.stack([weights[:,:5].sum(1),weights[:,5:].sum(1)],axis=1)
    ES=np.stack([(weights*cen)[:,:5].sum(1),(weights*cen)[:,5:].sum(1)],axis=1)
    EI=(weights*J).sum(1)
    D0=EI-(ES**2/EA).sum(1);Db=EI-ES.sum(1)**2/EA.sum(1)
    def at(chi,nt):
        mode=np.arange(1,2*nt,2);a=np.pi*mode
        fraction=1. if chi==np.inf else chi/(chi+a**2)
        stiff=D0[:,None]+(Db-D0)[:,None]*fraction
        q=3000*d.pitch_mm.to_numpy()/1000
        return 1000*np.sum(4*q[:,None]/a*(3/a)**4/stiff*np.sin(a/2),axis=1)
    full=at(np.inf,61); np.testing.assert_allclose(full,low[:,0],rtol=2e-10)
    free=at(0.,61); np.testing.assert_allclose(free,low[:,0]*Db/D0,rtol=2e-10)
    out=[]
    for chi in [0,1,10,100,1000,10000,np.inf]:
        val=at(chi,61)
        np.testing.assert_allclose(val,at(chi,121),rtol=2e-10)
        for i,r in d.reset_index(drop=True).iterrows(): out.append([r.design_id,chi,D0[i],Db[i],full[i],val[i],100*(val[i]/full[i]-1)])
    table=pd.DataFrame(out,columns="design_id chi free_rigidity_Nm2 bonded_rigidity_Nm2 bonded_mm deflection_mm increase_pct".split())
    table.to_csv(H/"bond_sensitivity.csv",index=False)
    print("bond",table.groupby("chi").increase_pct.agg(["min","median","max"]).to_string())
def shifts(d):
    y=np.column_stack((-1000*d.uz_m,d.fv_hz));x=d[b.FEATURES].to_numpy()
    ratio=d.rib_h_mm/d.slab_t_mm
    cutoff=ratio[d.split=="train"].quantile(.75)
    records=[]
    for name,ood in [("Deep rib",ratio>cutoff),("Thick sheet",d.steel_sheet_mm>1.1)]:
        it,iv,ic=[np.flatnonzero((d.split==s)&(~ood)) for s in ["train","validation","calibration"]]
        ie=np.flatnonzero((d.split=="test")&ood)
        for model in ["Section","Ridge","Direct graph","Residual ridge","Residual RBF","Residual graph"]:
            candidates=[]
            for choice in b.METHODS[model]:
                fit,ep=b.fit_one(model,choice,x,y,it,iv)
                score=b.errs(y[iv],b.predict(model,fit,x[iv])).mean()
                candidates.append((score,choice,fit,ep))
            _,choice,fit,ep=min(candidates,key=lambda t:t[0])
            pred=b.predict(model,fit,x[ie]);cal=b.predict(model,fit,x[ic])
            k=int(np.ceil(.90*(len(ic)+1)));q=np.sort(abs(np.log(y[ic]/cal)),axis=0)[k-1]
            for j,i in enumerate(ie):records.append([name,model,int(d.design_id.iloc[i]),len(it),len(iv),len(ic),len(ie),cutoff,choice,ep,*y[i],*pred[j],*(pred[j]*np.exp(-q)),*(pred[j]*np.exp(q))])
    rr=pd.DataFrame(records,columns="scenario model design_id ntrain nval ncal ntest cutoff choice epoch true_d true_f pred_d pred_f lo_d lo_f hi_d hi_f".split())
    rr.to_csv(H/"design_shift.csv",index=False)
    for (scenario,model),g in rr.groupby(["scenario","model"]):
        print(scenario,model,len(g),g.iloc[0][["ntrain","nval","ncal","cutoff"]].tolist(),b.errs(g[["true_d","true_f"]].values,g[["pred_d","pred_f"]].values))
def controls():
    new=controlled_designs()
    assert not set(new.design_id)&set(b.designs().design_id)
    r=new.merge(pd.read_csv(H/"controlled.csv"),on="design_id",validate="one_to_many")
    assert len(r)==70 and r.groupby("design_id").size().eq(2).all()
    np.testing.assert_allclose(r.reaction_N,9*r.pitch_mm,rtol=1e-7)
    graph,q=read_model();x=r[b.FEATURES].to_numpy()
    low,_=b.encode(x);pr=b.predict("Residual graph",graph,x)
    r["deflection_mm"]=-1000*r.uz_m;r["section_d"]=low[:,0];r["section_f"]=low[:,1];r["graph_d"]=pr[:,0];r["graph_f"]=pr[:,1]
    r.to_csv(H/"controlled_responses.csv",index=False)
    for nx,g in r.groupby("nx"):print("controlled graph",nx,b.errs(g[["deflection_mm","fv_hz"]].values,g[["graph_d","graph_f"]].values))
def ranking():
    records=[]
    g=pd.read_csv(H/"predictions.csv")
    for m,rows in g.groupby("model"):
        for name,order in [("d",-1),("f",1)]:
            y=rows["true_"+name].values; pr=rows["pred_"+name].values
            i=np.argsort(order*y)[:5];k=np.argsort(order*pr)[:5]
            pair1,y2=np.triu_indices(len(y),1)
            pairwise=np.sum((y[pair1]-y[y2])*(pr[pair1]-pr[y2])<0)
            records.append([m,name,np.median(abs(pr-y)),np.quantile(abs(pr/y-1)*100,.95),spearmanr(y,pr).statistic,kendalltau(y,pr).statistic,len(set(i)&set(k)),pairwise])
    pd.DataFrame(records,columns="model target median_ae p95_are spearman kendall overlap5 inverted_pairs".split()).to_csv(H/"decision_metrics.csv",index=False)
if __name__=="__main__":
    import sys
    d=b.designs().merge(pd.read_csv(H/"reference.csv"),on="design_id")
    if sys.argv[1]=="main":
        with b.threadpool_limits(limits=1):partial(d);ranking();shifts(d)
    else: controls()
