"""Evaluate contextual single-digit forensics on official CORD-v2 splits."""
import argparse
import csv
import hashlib
import io
import json
import re

import joblib
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFont
from sklearn.ensemble import ExtraTreesClassifier

from single_digit import OUT, boxes, modify, nmf_bank, signature
from evaluate_real import learn_generator


def receipts(path, seen, segment=boxes):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
        for r in batch.to_pylist():
            g=json.loads(r["ground_truth"])
            words=[w for line in g["valid_line"] if line["category"]=="total.total_price"
                   for w in line["words"] if not w["is_key"] and re.fullmatch(r"\d[\d,.]*",w["text"])]
            if len(words)!=1:
                continue
            word=words[0]
            im=Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
            key=hashlib.sha256(im.tobytes()).hexdigest()
            q=word["quad"]
            rect=[]
            for fn in (min,max):
                rect.extend(fn(q[f"{axis}{i}"] for i in range(1,5)) for axis in "xy")
            field=im.crop(tuple(rect))
            value=word["text"].replace(",",".")
            if min(field.size)<3:
                continue
            bb=segment(field,value)
            cropkey=hashlib.sha256(field.tobytes()).hexdigest()
            if len(bb)<3 or key in seen or cropkey in seen:
                continue
            seen.update([key,cropkey])
            yield (key,"",value,field),bb


def descriptor(field,bb):
    rows=[]
    for b in bb:
        im=field.crop(b)
        a=np.asarray(im,dtype=float)/255
        vals=[*np.quantile(a,[0,.02,.1,.25,.5,.75,.9,.98,1]),a.std()]
        hist=np.bincount(np.uint8(a*255).ravel(),minlength=256)/a.size
        vals.extend([hist.max(),hist@hist])
        for ax in (0,1):
            d=np.abs(np.diff(a,axis=ax))
            vals.extend([d.mean(),np.quantile(d,.9),(d<.008).mean()])
        for edge in (a[0],a[-1],a[:,0],a[:,-1]):
            vals.extend([edge.mean(),edge.std()])
        rows.append(vals)
    rows=np.array(rows)
    return np.array([np.r_[s,s-np.median(np.delete(rows,i,0),axis=0),signature(field.crop(bb[i]))]
                     for i,s in enumerate(rows)])


def experiment(train,val,test):
    seen=set()
    fonts=[ImageFont.truetype(f,29) for f in ("arial.ttf","arialbd.ttf","times.ttf","cour.ttf","calibri.ttf","tahoma.ttf")]
    bank=nmf_bank(fonts)
    X,y=[],[]
    train_count=0
    for row,bb in receipts(train,seen):
        train_count+=1
        clean=descriptor(row[3],bb)
        X.extend(clean)
        y.extend([0]*len(bb))
        for replica in range(4):
            variant=(hashlib.sha256(f"{row[0]}:{replica}".encode()).hexdigest(),*row[1:])
            edit,b,*_=modify(variant,bb,bank)
            X.append(descriptor(edit,bb)[bb.index(b)])
            y.append(1)
    clf=ExtraTreesClassifier(n_estimators=250,min_samples_leaf=2,class_weight="balanced",random_state=52).fit(X,y)
    def predict(field,bb):
        return clf.predict_proba(descriptor(field,bb))[:,1].max()
    calibration=[predict(row[3],bb) for row,bb in receipts(val,seen)]
    # Conservative limit set before evaluating test; never adjust on test outcomes.
    cutoff=np.nextafter(max(calibration),np.inf)
    joblib.dump((clf,cutoff),OUT/"cord-digit.joblib",compress=3)
    prior,old_cut=joblib.load(OUT/"single-digit.joblib")
    unseen_generator=learn_generator(fonts)
    scores=[]
    for row,bb in receipts(test,seen):
        edit,b,original,changed=modify(row,bb,bank)
        fields=(row[3],edit)
        old=[prior.predict_proba([signature(f.crop(k)) for k in bb])[:,1].max() for f in fields]
        other,b2,*_=modify(row,bb,unseen_generator)
        assert b2==b
        scores.append([row[0],original,changed,str(b),*old,*[predict(f,bb) for f in fields],predict(other,bb)])
    with (OUT/"cord-digit-test.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("page before after bbox old_clean old_edit new_clean new_edit new_vae".split())
        w.writerows(scores)
    def counts(col,cut):
        return dict(false_alerts=sum(int(r[col]>=cut) for r in scores),
                    detected=sum(int(r[col+1]>=cut) for r in scores),
                    missed=sum(int(r[col+1]<cut) for r in scores))
    result=dict(train=train_count,calibration=len(calibration),test=len(scores),threshold=float(cutoff),
                old=counts(4,old_cut),new=counts(6,cutoff),
                unseen_vae_missed=sum(int(r[8]<cutoff) for r in scores))
    (OUT/"cord-digit-results.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("train","val","test"):
        p.add_argument(name)
    args=p.parse_args()
    experiment(args.train,args.val,args.test)
