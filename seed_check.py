"""Assess variation from network initialization, holding design splits and width fixed."""
from concurrent.futures import ProcessPoolExecutor
import benchmark as b
import pandas as pd
import numpy as np
def one(seed):
    with b.threadpool_limits(limits=1):
        b.SEED=seed
        d=b.designs().merge(pd.read_csv(b.HERE/"reference.csv"),on="design_id")
        X=d[b.FEATURES].to_numpy(); y=np.column_stack((-1000*d.uz_m,d.fv_hz))
        it,iv,ie=[np.flatnonzero(d.split==s) for s in ["train","validation","test"]]
        rows=[]
        for name in ["Direct graph","Residual graph"]:
            fit,epoch=b.fit_one(name,32,X,y,it,iv)
            er=b.errs(y[ie],b.predict(name,fit,X[ie]))
            rows.append([seed,name,epoch,*er])
        return rows
if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[r for block in pool.map(one,[261215,261216,261217,261218,261219]) for r in block]
    df=pd.DataFrame(rows,columns=["seed","model","epoch","delta_mre","freq_mre"])
    df.to_csv(b.HERE/"seed_check.csv",index=False)
    print(df.groupby("model")[["delta_mre","freq_mre"]].agg(["min","max"]).to_string())
