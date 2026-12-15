from pathlib import Path
import re,pandas as pd
from profile_fe import HERE,RUN
rows=[]
for n in ["reference","mesh","step","quality","fine_calibration","fine_confirmation","controlled","load_path","harmonic","energy"]:
    raw=(RUN/n/"solve.out").read_text(errors="replace")
    err=re.findall(r"NUMBER OF ERROR +MESSAGES ENCOUNTERED=\s*(\d+)",raw)
    warn=re.findall(r"NUMBER OF WARNING +MESSAGES ENCOUNTERED=\s*(\d+)",raw)
    secs=re.findall(r"Elapsed Time \(sec\)\s*=\s*([\d.]+)",raw)
    d=pd.read_csv(HERE/(("energy_check" if n=="energy" else n)+".csv"))
    if n in ["load_path","harmonic","energy"]:count=d.design_id.nunique()
    else:count=len(d)
    assert err and int(err[-1])==0 and secs,(n,err,secs)
    tt=HERE/(n+"_time.txt");rows.append([n,count,len(d),float(tt.read_text()) if tt.exists() else None,float(secs[-1]),int(err[-1]),int(warn[-1]) if warn else 0])
df=pd.DataFrame(rows,columns=["batch","configurations","records","batch_wall_seconds","mapdl_elapsed_seconds","mapdl_errors","mapdl_warnings"])
df.to_csv(HERE/"solver_summary.csv",index=False)
print(df.to_string(index=False))
