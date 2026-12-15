"""Export and verify portable parameters or predict one intact strip from five inputs."""
import sys
import numpy as np
import pandas as pd
import torch
import benchmark as b
WEIGHTS=b.HERE/"residual_graph.npz"
def read_model():
    with np.load(WEIGHTS,allow_pickle=False) as z:
        net=b.Net(int(z["width"]),True)
        net.load_state_dict({k:torch.from_numpy(z["p_"+k]) for k in net.state_dict()});net.eval()
        return (net,(z["xmean"],z["xstd"]),z["ys"],z["ym"]),z["q"]
def export():
    d=b.designs().merge(pd.read_csv(b.HERE/"reference.csv"),on="design_id")
    x=d[b.FEATURES].to_numpy(); y=np.column_stack((-1000*d.uz_m,d.fv_hz))
    it,iv,ic,ie=[np.flatnonzero(d.split==s) for s in ["train","validation","calibration","test"]]
    fit,_=b.fit_one("Residual graph",32,x,y,it,iv)
    model,sc,ys,ym=fit
    q=np.sort(np.abs(np.log(y[ic]/b.predict("Residual graph",fit,x[ic]))),axis=0)[int(np.ceil(.90*(len(ic)+1)))-1]
    np.savez_compressed(WEIGHTS,width=32,xmean=sc[0],xstd=sc[1],ys=ys,ym=ym,q=q,**{"p_"+k:v.numpy() for k,v in model.state_dict().items()})
    restored,q=read_model();pred=b.predict("Residual graph",restored,x[ie])
    p=pd.read_csv(b.HERE/"predictions.csv");p=p[p.model=="Residual graph"].set_index("design_id").loc[d.design_id.iloc[ie]]
    for actual,keys in [(pred,["pred_d","pred_f"]),(pred*np.exp(-q),["lo_d","lo_f"]),(pred*np.exp(q),["hi_d","hi_f"])]:
        np.testing.assert_allclose(actual,p[keys],rtol=2e-6,atol=1e-8)
    print("Verified two predictions and four bounds for all 48 test designs")
if __name__=="__main__":
    if len(sys.argv)==2 and sys.argv[1]=="--export": export()
    elif len(sys.argv)==6:
        vals=np.array([[float(v) for v in sys.argv[1:]]])
        fit,q=read_model();y=b.predict("Residual graph",fit,vals)
        print(pd.DataFrame(np.stack([y[0],y[0]*np.exp(-q),y[0]*np.exp(q)]),index=["mean","lower","upper"],columns=["deflection_mm","frequency_Hz"]))
    else: print("python predict.py rib_mm pitch_mm depth_mm concrete_MPa sheet_mm")
