"""Recalculate published summary metrics from the distributed numerical records."""
from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent
d=pd.read_csv(root/"designs.csv").set_index("design_id")
r=pd.read_csv(root/"reference.csv").set_index("design_id")
assert d.index.is_unique and d.index.equals(r.index)
assert d.split.value_counts().to_dict()=={"train":176,"validation":48,"calibration":48,"test":48}
p=pd.read_csv(root/"predictions.csv");scores=pd.read_csv(root/"scores.csv").set_index("model")
assert len(scores)==9 and len(p)==432
for name,g in p.groupby("model"):
    g=g.set_index("design_id");s=scores.loc[name]
    assert g.index.is_unique and set(g.index)==set(d.query("split=='test'").index)
    ref=r.loc[g.index]
    np.testing.assert_allclose(ref.uz_m*-1000,g.true_d)
    np.testing.assert_allclose(ref.fv_hz,g.true_f)
    for target,key in [("d","delta"),("f","freq")]:
        y=g["true_"+target];lo=g["lo_"+target];hi=g["hi_"+target]
        np.testing.assert_allclose(100*abs(g["pred_"+target]/y-1).mean(),s[key+"_mre"])
        assert y.between(lo,hi).sum()==s[key+"_cover"]
        np.testing.assert_allclose((hi-lo).mean(),s[key+"_width"])
for name,count in [("reference",320),("mesh",32),("step",18),("quality",14),("fine_calibration",48),("fine_confirmation",32)]:
    z=pd.read_csv(root/(name+".csv")); assert len(z)==count
    assert not z.duplicated(["design_id","nx","substeps"]).any()
    assert np.allclose(z.loadtime,1) and (z.uz_m<0).all() and (z.fv_hz>0).all()
    expected=3*d.loc[z.design_id,"pitch_mm"].to_numpy()/1000*np.where(z.substeps==0,3000,6000)
    np.testing.assert_allclose(z.reaction_N,expected,rtol=1e-5)
fine=pd.read_csv(root/"fine_intervals.csv")
for name,g in fine.groupby("calibration"):
    expected=29 if name=="Fine calibration" else 0
    assert len(g)==32 and g.design_id.is_unique
    assert (g.fine_d.between(g.lo_d,g.hi_d).sum(),g.fine_f.between(g.lo_f,g.hi_f).sum())==(expected,expected)
c=pd.read_csv(root/"controlled_responses.csv")
assert len(c)==70 and c.design_id.nunique()==35
assert not set(c.design_id)&set(d.index)
np.testing.assert_allclose(c.reaction_N,9*c.pitch_mm,rtol=1e-7)
p=pd.read_csv(root/"load_path.csv"); h=pd.read_csv(root/"harmonic.csv")
assert len(p)==64 and len(h)==244 and p.design_id.nunique()==h.design_id.nunique()==4
pe=pd.read_csv(root/"path_events.csv").set_index("id"); hp=pd.read_csv(root/"harmonic_peaks.csv").set_index("id")
for ident,g in p.groupby("design_id"):
    q=g.pressure_Pa.to_numpy()/1000;u=-g.uz_m.to_numpy()*1000
    assert np.all(np.diff(u)>0)
    np.testing.assert_allclose(np.interp(12,u,q),pe.loc[ident,"q12_kPa"])
    np.testing.assert_allclose(g.reaction_N,g.pressure_Pa*.003*d.loc[ident,"pitch_mm"],rtol=2e-4)
    hh=h[h.design_id==ident];amp=np.hypot(hh.real_uz_m,hh.imag_uz_m).to_numpy()
    np.testing.assert_allclose(1e6*amp.max(),hp.loc[ident,"peak_um"])
    np.testing.assert_allclose(hh.f_Hz.iloc[np.argmax(amp)],hp.loc[ident,"peak_Hz"])
energy=pd.read_csv(root/"energy_check.csv"); assert len(energy)==4 and max(energy.relative_difference)<5e-5
bond=pd.read_csv(root/"bond_sensitivity.csv");assert len(bond)==2240 and np.isfinite(bond.deflection_mm).all()
picks=pd.read_csv(root/"budget_picks.csv.gz"); assert set(picks.design_id)<=set(d.query("split=='train'").index)
assert picks.groupby(["seed_index","policy","n_labels"]).design_id.nunique().eq(picks.groupby(["seed_index","policy","n_labels"]).size()).all()
cost=pd.read_csv(root/"budget_results.csv");assert len(cost)==150
summary=pd.read_csv(root/"solver_summary.csv");assert sum(summary.configurations)==546 and summary.mapdl_errors.sum()==0
print("Verified 546 numerical configurations, all nine model comparisons, calibration, load limits, harmonic peaks and training-only acquisition.")
