"""Apply the rescue calibration rule to the original model, without fitting it."""
import csv
import json
import sys
import tarfile
import joblib
import numpy as np
from loop_rescue import OUT, additional_boxes, iter_amounts, representation, split_digits

model,_=joblib.load(OUT/"transfer-digit.joblib")
seen=set()
with tarfile.open(sys.argv[1]) as ar:
    val=list(iter_amounts(ar,"train",seen))
    list(iter_amounts(ar,"test",seen))
    for s in ("train","test"):
        list(iter_amounts(ar,s,seen,split_digits))
    fresh=[v for s in ("train","test") for v in iter_amounts(ar,s,seen,additional_boxes)]
matched=[v for v in fresh if int(v[0][0][:8],16)%3==0]
def cutoff(rows,rate):
    a=sorted((model.predict_proba(representation(r[3],bb))[:,1].max() for r,bb in rows),reverse=True)
    return float(np.nextafter(a[int(rate*len(a))],np.inf))
threshold=max(cutoff(val,.025),cutoff(matched,.0125))
with (OUT/"loop-rescue-test.csv").open() as f:
    logs=list(csv.DictReader(f))
result=dict(threshold=threshold,test=len(logs),fp=sum(float(r["old_clean"])>=threshold for r in logs),
            missed=sum(float(r["old_edit"])<threshold for r in logs))
(OUT/"loop-control.json").write_text(json.dumps(result,indent=2))
print(result)
