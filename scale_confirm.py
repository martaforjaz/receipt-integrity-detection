"""Second, disjoint confirmation cohort after the WildReceipt false-alert excess."""
import argparse
import csv
import json
import joblib
import numpy as np
from PIL import Image
from scipy.stats import binom
from cord_digit import receipts, OUT
from scale_transfer import diffusion, multiscale, split_digits
from transfer_digit import representation


def run(paths):
    clf,_=joblib.load(OUT/"scale-digit.joblib")
    old,_=joblib.load(OUT/"transfer-digit.joblib")
    oldcut=json.loads((OUT/"wild-threshold.json").read_text())["threshold"]
    def predict(field,bb):
        return float(clf.predict_proba(multiscale(field,bb))[:,1].max())
    seen=set()
    # Exclude every eligible page from previous CORD experiments before rescanning.
    oldrows=[list(receipts(path,seen)) for path in paths]
    gen=diffusion(oldrows[0])
    def cutoff(vals):
        k=max(i for i in range(len(vals)) if binom.cdf(i,len(vals),.05)<=.01)
        return float(np.nextafter(sorted(vals,reverse=True)[k],np.inf))
    with (OUT/"scale-transfer.csv").open() as f:
        wild=[float(r["new_clean"]) for r in csv.DictReader(f)]
    cord=[predict(row[3],bb) for group in oldrows for row,bb in group]
    cut=max(cutoff(wild),cutoff(cord))
    joblib.dump((clf,cut),OUT/"scale-digit-calibrated.joblib",compress=3)
    logs=[]
    for path in paths:
        for row,bb in receipts(path,seen,split_digits):
            seed=int(row[0][:8],16)
            rng=np.random.default_rng(seed)
            i=int(rng.integers(len(bb)))
            before=int(row[2].replace(".","")[i])
            d=(before+int(rng.integers(1,10)))%10
            f=row[3]
            box=bb[i]
            lo,hi=np.percentile(np.array(f),[5,95])
            tile=Image.fromarray(np.uint8(hi-(hi-lo)*gen(d,seed))).resize(f.crop(box).size,Image.Resampling.LANCZOS)
            edit=f.copy()
            edit.paste(tile,box[:2])
            diff=np.asarray(f)!=np.asarray(edit)
            assert diff.any() and diff.sum()==diff[box[1]:box[3],box[0]:box[2]].sum()
            logs.append([row[0],before,d,*[old.predict_proba(representation(a,bb))[:,1].max() for a in (f,edit)],
                         predict(f,bb),predict(edit,bb)])
    def counts(i,t):
        return dict(false_alerts=sum(int(r[i]>=t) for r in logs),detected=sum(int(r[i+1]>=t) for r in logs),
                    missed=sum(int(r[i+1]<t) for r in logs))
    result=dict(cord_calibration=len(cord),wild_calibration=len(wild),threshold=cut,test=len(logs),
                previous=counts(3,oldcut),revised=counts(5,cut))
    with (OUT/"scale-confirm.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("page original target old_clean old_edit new_clean new_edit".split())
        w.writerows(logs)
    (OUT/"scale-confirm.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("parquets",nargs="+")
    run(p.parse_args().parquets)
