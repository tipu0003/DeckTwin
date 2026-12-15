"""Fit all surrogate controls on the same design partitions and time online predictions."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import copy, io, json, pickle, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from profile_fe import HERE,SEED,designs
torch.set_num_threads(1)
FEATURES=["rib_h_mm","pitch_mm","slab_t_mm","fc_mpa","steel_sheet_mm"]
X_EDGES=np.array([0,.125,.375,.625,.875,1.])
PROFILE=np.array([1.,1.,0.,0.,1.,1.])
GP=np.array([.5-np.sqrt(3/5)/2,.5,.5+np.sqrt(3/5)/2])
GW=np.array([5/18,4/9,5/18])
def encode(X):
    h,b,t,fc,ts=X.T
    h,b,t,ts=[v[:,None]/1000 for v in (h,b,t,ts)]
    E_c=4.7e9*np.sqrt(fc)[:,None]
    E_s=np.where(ts<.0011,200e9,205e9)
    w=b*np.diff(X_EDGES); z=h*PROFILE
    z0=z[:,:-1]; dz=np.diff(z,axis=1)
    qz=z0[:,:,None]+dz[:,:,None]*GP
    T=t[:,:,None]
    Ac=w*((T-qz)@GW); Sc=w*((T**2-qz**2)@GW)/2; Ic=w*((T**3-qz**3)@GW)/3
    ds=np.hypot(w,dz); As=ds*ts; Zs=z0+dz/2
    Ss=As*Zs; Is=As*(Zs**2+dz**2/12)
    EA=E_c*Ac+E_s*As
    ES=E_c*Sc+E_s*Ss
    EI=(E_c*Ic+E_s*Is).sum(axis=1)-ES.sum(axis=1)**2/EA.sum(axis=1)
    mass=(2400*Ac+7850*As).sum(axis=1)
    low=np.column_stack((1000*5*3000*b[:,0]*3**4/(384*EI),np.pi/2*np.sqrt(EI/(mass*3**4))))
    y=b*(X_EDGES[:-1]+np.diff(X_EDGES)/2)
    def layer(A,S,I,E,rho,flag):
        return np.stack(np.broadcast_arrays(y,w,A,S/A,I/A,E,np.zeros_like(A)+rho,np.zeros_like(A)+flag),axis=-1)
    nodes=np.concatenate([layer(Ac,Sc,Ic,E_c,2400,0),layer(As,Ss,Is,E_s,7850,1)],axis=1)
    return low,nodes
def adjacency():
    a=np.zeros((10,10),np.float32)
    for i in range(5):
        a[i,i+5]=a[i+5,i]=1
        if i<4:
            for j in (i,i+5):a[j,j+1]=a[j+1,j]=1
    return torch.tensor(a/a.sum(axis=1,keepdims=True))
class Net(nn.Module):
    def __init__(self,width,graph):
        super().__init__()
        self.graph=graph
        if graph:
            self.register_buffer("adj",adjacency())
            self.embed=nn.Linear(8,width)
            self.messages=nn.ModuleList(nn.Linear(2*width,width) for _ in range(2))
            self.out=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))
        else:self.out=nn.Sequential(nn.Linear(5,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))
    def forward(self,x):
        if self.graph:
            x=self.embed(x)
            for layer in self.messages:
                x=x+torch.nn.functional.silu(layer(torch.cat((x,self.adj@x),dim=-1)))
            x=x.mean(dim=1)
        return self.out(x)
METHODS={"Section":(0,), "Ridge":(.001,1.),"Extra trees":(1,3),"RBF":(.1,.5),"MLP":(16,32),"Direct graph":(16,32),"Residual ridge":(.001,1.),"Residual RBF":(.1,.5),"Residual graph":(16,32)}
def inputs(name,X):
    if name=="Section" or "graph" in name or name.startswith("Residual"):
        low,nodes=encode(X)
    else: low=nodes=None
    return (nodes if "graph" in name else X),low
def transform(X,sc):
    a,b=sc
    return torch.from_numpy(((X-a)/b).astype("float32"))
def predict(name,fit,X):
    raw,low=inputs(name,X)
    if name=="Section":return low
    model,sc,ys,ym=fit
    if sc is None: pred=model.predict(raw)
    else:
        with torch.inference_mode():pred=model(transform(raw,sc)).numpy()
    return np.exp(pred*ys+ym)*(low if name.startswith("Residual") else 1.)
def errs(y,p):
    return 100*np.abs(p/y-1).mean(axis=0)
def fit_one(name,choice,X,y,it,iv):
    if name=="Section":return None,0
    raw,low=inputs(name,X)
    target=np.log(y/low if name.startswith("Residual") else y)
    ym=target[it].mean(0);ys=target[it].std(0);v=(target-ym)/ys
    sc=None;epoch=0
    if name in ("MLP","Direct graph","Residual graph"):
        dims=(0,1) if raw.ndim==3 else (0,)
        sc=(raw[it].mean(axis=dims),raw[it].std(axis=dims).clip(min=1e-12))
        xx=transform(raw,sc); yy=torch.tensor(v,dtype=torch.float32)
        torch.manual_seed(SEED);model=Net(choice,"graph" in name)
        opt=torch.optim.Adam(model.parameters(),lr=.006)
        best=float("inf");state=None
        for e in range(1,451):
            model.train();opt.zero_grad();loss=(model(xx[it])-yy[it]).square().mean()
            loss.backward();opt.step()
            if e%15==0:
                model.eval()
                with torch.no_grad():p=np.exp(model(xx[iv]).numpy()*ys+ym)
                if name.startswith("Residual"):p=p*low[iv]
                score=errs(y[iv],p).mean()
                if score<best: best=score;state=copy.deepcopy(model.state_dict());epoch=e
        model.load_state_dict(state);model.eval()
    else:
        if name in ("Ridge","Residual ridge"): est=Ridge(alpha=choice)
        elif name in ("RBF","Residual RBF"): est=KernelRidge(kernel="rbf",alpha=1e-4,gamma=choice)
        else: est=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=choice,random_state=SEED,n_jobs=1)
        model=make_pipeline(StandardScaler(),est).fit(raw[it],v[it])
    return (model,sc,ys,ym),epoch
def main():
    d=designs().merge(pd.read_csv(HERE/"reference.csv"),on="design_id",validate="one_to_one",sort=False)
    assert len(d)==320 and d.design_id.nunique()==320 and d[FEATURES].duplicated().sum()==0
    X=d[FEATURES].to_numpy(); y=np.column_stack((-1000*d.uz_m,d.fv_hz))
    it,iv,ic,ie=[np.flatnonzero(d.split==s) for s in ["train","validation","calibration","test"]]
    d[["design_id","split"]+FEATURES].to_csv(HERE/"designs.csv",index=False)
    scores=[];preds=[];epochs=[];configs=[]
    names=list(METHODS)
    for name in names:
        trials=[]
        for choice in METHODS[name]:
            st=time.perf_counter()
            fit,e=fit_one(name,choice,X,y,it,iv)
            val=errs(y[iv],predict(name,fit,X[iv])).mean()
            runtime=time.perf_counter()-st
            trials.append((val,choice,fit,e,runtime))
            configs.append(dict(model=name,choice=choice,epoch=e,validation_mre=val,seconds=runtime))
        _,choice,fit,e,_=min(trials,key=lambda t:t[0])
        p=predict(name,fit,X);s=np.abs(np.log(y[ic]/p[ic]))
        k=int(np.ceil((len(ic)+1)*.9));q=np.sort(s,axis=0)[k-1]
        lo=p*np.exp(-q);hi=p*np.exp(q)
        cover=((lo[ie]<=y[ie]) & (y[ie]<=hi[ie])).sum(axis=0)
        width=(hi[ie]-lo[ie]).mean(axis=0); er=errs(y[ie],p[ie]); times=[]
        for i in range(125):
            xx=X[ie[i%len(ie)]][None]
            st=time.perf_counter_ns();testp=predict(name,fit,xx); ci=(testp*np.exp(-q),testp*np.exp(q)); elapsed=(time.perf_counter_ns()-st)*1e-6
            if i>=5: times.append(elapsed)
        size=len(pickle.dumps((fit,q),protocol=5))/1024
        row=dict(model=name,choice=choice,epoch=e,train_s=sum(t[-1] for t in trials),latency_ms=np.median(times),kib=size,delta_mre=er[0],freq_mre=er[1],delta_cover=int(cover[0]),freq_cover=int(cover[1]),delta_width=width[0],freq_width=width[1])
        scores.append(row);print(row,flush=True)
        for i in ie:
            preds.append([name,int(d.design_id.iloc[i]),*y[i],*p[i],*lo[i],*hi[i]])
    pd.DataFrame(scores).to_csv(HERE/"scores.csv",index=False)
    pd.DataFrame(configs).to_csv(HERE/"selection.csv",index=False)
    pd.DataFrame(preds,columns=["model","design_id","true_d","true_f","pred_d","pred_f","lo_d","lo_f","hi_d","hi_f"]).to_csv(HERE/"predictions.csv",index=False)
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
