"""Evaluate a frozen predictor on a disjoint, target-matched mesh calibration and confirmation split."""
from pathlib import Path
import numpy as np
import pandas as pd
import benchmark as b
from predict import read_model
def main():
    d=b.designs().set_index("design_id")
    model,original_q=read_model()
    def load(group,split):
        frame=pd.read_csv(b.HERE/(group+".csv")).set_index("design_id")
        assert (d.loc[frame.index,"split"]==split).all() and frame.index.is_unique and (frame.nx==32).all() and np.allclose(frame.loadtime,1)
        np.testing.assert_allclose(frame.reaction_N,9*d.loc[frame.index,"pitch_mm"],rtol=1e-7)
        y=np.column_stack((-1000*frame.uz_m,frame.fv_hz))
        p=b.predict("Residual graph",model,d.loc[frame.index,b.FEATURES].to_numpy())
        return frame.index,y,p
    ci,cy,cp=load("fine_calibration","calibration")
    ei,ey,ep=load("fine_confirmation","test")
    initial=set(pd.read_csv(b.HERE/"mesh.csv").design_id)
    assert len(ci)==48 and len(ei)==32 and not set(ci)&set(ei) and not initial&set(ei)
    q=np.sort(np.abs(np.log(cy/cp)),axis=0)[44]
    rows=[]
    for name,bounds in [("Reference calibration",original_q),("Fine calibration",q)]:
        low=ep*np.exp(-bounds);high=ep*np.exp(bounds)
        for i,ident in enumerate(ei):rows.append([name,int(ident),*ey[i],*ep[i],*low[i],*high[i]])
        cov=((ey>=low)&(ey<=high)).sum(0)
        print(name,"quantiles",bounds,"covered",cov,"widths",(high-low).mean(0),"mre",b.errs(ey,ep))
    pd.DataFrame(rows,columns=["calibration","design_id","fine_d","fine_f","pred_d","pred_f","lo_d","lo_f","hi_d","hi_f"]).to_csv(b.HERE/"fine_intervals.csv",index=False)
if __name__=="__main__":main()
