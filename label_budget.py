"""Design-budget replay on the fixed training pool and an independent scalar mechanics check."""
from benchmark import *
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from scipy.linalg import solve
from scipy.spatial.distance import cdist
def main():
    d=designs().merge(pd.read_csv(HERE/"reference.csv"),on="design_id")
    tr=d.split.eq("train").values;te=d.split.eq("test").values
    X=d[FEATURES].to_numpy();Y=np.column_stack((-1000*d.uz_m,d.fv_hz));low,nodes=encode(X)
    scaler=StandardScaler().fit(X[tr]);u=scaler.transform(X);y=np.log(Y/low)
    ids=np.flatnonzero(tr); test=np.flatnonzero(te);K=rbf_kernel(u,gamma=.1)
    def prediction(lab,target):
        center=y[lab].mean(0)
        return K[np.ix_(target,lab)]@solve(K[np.ix_(lab,lab)]+1e-4*np.eye(len(lab)),y[lab]-center,assume_a="pos")+center
    records=[]; picks=[]
    for run in range(10):
        base=np.random.default_rng(1200+run).permutation(ids)
        for policy in ["Random","Farthest design","Committee"]:
            rng=np.random.default_rng(3800+run);lab=list(base[:24]);remaining=list(base[24:])
            for target in [24,48,96,144,176]:
                if len(lab)<target:
                    need=target-len(lab)
                    if policy=="Random": selected=remaining[:need]
                    elif policy=="Farthest design":
                        selected=[];avail=remaining.copy();dist=cdist(u[avail],u[lab]).min(1)
                        for _ in range(need):
                            a=int(np.argmax(dist));i=avail[a];selected.append(i)
                            dist=np.minimum(dist,cdist(u[avail],u[[i]]).ravel());dist[a]=-1
                    else:
                        ensemble=np.stack([prediction(rng.choice(lab,max(12,round(.75*len(lab))),replace=False),remaining) for _ in range(8)])
                        scale=y[lab].std(axis=0).clip(1e-10)
                        score=(ensemble.std(0)/scale).mean(1)
                        selected=[remaining[i] for i in np.argsort(-score,kind="stable")[:need]]
                    lab.extend(selected);remaining=[i for i in remaining if i not in set(selected)]
                for i in lab:picks.append([run,policy,target,int(d.design_id.iloc[i])])
                pr=low[test]*np.exp(prediction(lab,test))
                er=errs(Y[test],pr);records.append([run,policy,target,*er])
    results=pd.DataFrame(records,columns=["seed_index","policy","n_labels","delta_mre","freq_mre"]);results.to_csv(HERE/"budget_results.csv",index=False)
    pd.DataFrame(picks,columns=["seed_index","policy","n_labels","design_id"]).to_csv(HERE/"budget_picks.csv.gz",index=False)
    print(results.groupby(["policy","n_labels"])[["delta_mre","freq_mre"]].median().to_string())
    m=(nodes[:,:,2]*nodes[:,:,6]).sum(1);q=3000*X[:,1]/1000
    inv=lambda Y:1536*m*(Y[:,0]/1000)*Y[:,1]**2/(5*np.pi**2*q)
    np.testing.assert_allclose(inv(low),1,rtol=1e-10)
    print("invariant reference",np.quantile(inv(Y),[0,.5,1]))
    pred=pd.read_csv(HERE/"predictions.csv").query("model=='Residual graph'").set_index("design_id").loc[d.design_id[te]]
    J=1536*m[te]*(pred.pred_d.values/1000)*pred.pred_f.values**2/(5*np.pi**2*q[te])
    print("invariant graph v ref",np.mean(abs(J-inv(Y)[te])),max(abs(J-inv(Y)[te])))
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
