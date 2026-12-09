"""Independent confirmation after clean-only calibration on the first audit."""
import csv
import io
import json
import tarfile
from pathlib import Path
import re

import joblib
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from context_audit import (OUT,digest,kernel_generator,contextual,features,profiles,
                           representation,receipts,boxes,split_digits,extra_regions,
                           additional_boxes,make_edit)


def fitted_regions(im,txt):
    # Fit expected character widths to valleys in the ink projection.
    a=np.asarray(im,float)
    lo,hi=np.percentile(a,[4,96])
    if hi-lo<20:
        return []
    mask=a<lo+.49*(hi-lo)
    ink=mask.sum(0)
    cols=np.flatnonzero(ink>=max(1,int(im.height*.1)))
    if len(cols)<4:
        return []
    left,right=cols[0],cols[-1]+1
    widths=np.array([1 if ch.isdigit() else .55 for ch in txt])
    unit=(right-left)/widths.sum()
    if unit<3:
        return []
    cost=gaussian_filter1d(ink.astype(float),.65)/im.height
    states={left:(0.,[])}
    for j,w in enumerate(widths):
        mid=left+unit*widths[:j+1].sum()
        options=[right] if j==len(txt)-1 else range(max(left+1,int(mid-.65*unit)),min(right,int(mid+.65*unit)+1))
        nxt={}
        for stop in options:
            for start,(loss,edges) in states.items():
                delta=(stop-start)/unit
                if not .2<delta<1.85:
                    continue
                penalty=(delta-w)**2+(0 if stop==right else 3*cost[stop])
                if stop not in nxt or loss+penalty<nxt[stop][0]:
                    nxt[stop]=(loss+penalty,edges+[(start,stop)])
        states=nxt
    if right not in states:
        return []
    bb=[]
    for c,(s,e) in zip(txt,states[right][1]):
        if c.isdigit():
            ys,xs=np.where(mask[:,s:e])
            if not len(xs) or xs.max()-xs.min()<1 or ys.max()-ys.min()<3:
                return []
            bb.append((s+xs.min(),ys.min(),s+xs.max()+1,ys.max()+1))
    return bb


def main():
    folder=Path("tmp")
    cal=list(csv.DictReader((OUT/"context-audit.csv").open()))
    cut=float(np.nextafter(max(float(r["revised_clean"]) for r in cal),np.inf))
    supplement=joblib.load(OUT/"context-audit.joblib")["model"]
    bundle=joblib.load(OUT/"profile-transfer.joblib")
    old=joblib.load(OUT/"transfer-digit.joblib")[0]
    rescue=joblib.load(OUT/"loop-rescue.joblib")["rescue"]
    def score(f,bb):
        a=old.predict_proba(representation(f,bb))[:,1]
        b=rescue.predict_proba(features(f,bb))[:,1]
        c=bundle["profiles"].predict_proba(profiles(f,bb))[:,1]
        prior=float((.4*np.maximum(a,.45*a+.55*b)+.6*c).max())
        return prior,max(prior,float(supplement.predict_proba(contextual(f,bb))[:,1].max()))
    joblib.dump(dict(model=supplement,threshold=cut),OUT/"context-confirm.joblib",compress=3)
    dev=list(receipts(next(folder.glob("train-00000-of-00004*.parquet")),set()))
    unseen=kernel_generator(dev)
    excluded=set()
    for path in OUT.glob("*.csv"):
        if path.name=="context-confirm.csv":
            continue
        for r in csv.DictReader(path.open()):
            excluded.add(r.get("page",r.get("page_hash","")))
    for p in folder.glob("*.parquet"):
        for batch in pq.ParquetFile(p).iter_batches(columns=["image"],batch_size=8):
            for r in batch.to_pylist():
                excluded.add(digest(Image.open(io.BytesIO(r["image"]["bytes"])).convert("L").tobytes()))
    candidates=[]
    known_crops=set()
    with tarfile.open(folder/"wildreceipt.tar") as ar:
        for split in ["train","test"]:
            for raw in ar.extractfile(f"wildreceipt/{split}.txt"):
                row=json.loads(raw)
                totals=[a for a in row["annotations"] if a["label"]==23]
                if not totals:
                    continue
                page=Image.open(io.BytesIO(ar.extractfile("wildreceipt/"+row["file_name"]).read())).convert("L")
                key=digest(page.tobytes())
                for t in totals:
                    q=np.array(t["box"]).reshape(-1,2)
                    f=page.crop(tuple(np.r_[q.min(0),q.max(0)].astype(int)))
                    ch=digest(f.tobytes())
                    txt=re.sub("[^0-9]",".",t["text"].strip().replace(" ",""))
                    if min(f.size)<3:
                        continue
                    if re.fullmatch(r"\$?[0-9]+[.,][0-9]{2}",t["text"]) and any(fn(f,txt) for fn in [boxes,split_digits,additional_boxes,extra_regions]):
                        excluded.add(key)
                    if key in excluded:
                        known_crops.add(ch)
                    elif re.fullmatch(r"[0-9]+[.,][0-9]{2}",t["text"]) and sum(c.isdigit() for c in txt)>=3:
                        bb=fitted_regions(f,txt)
                        if bb:
                            candidates.append(((key,"",txt,f),bb,ch))
    logs=[]
    for row,bb,ch in candidates:
        key=row[0]
        if key in excluded or ch in known_crops:
            continue
        excluded.add(key)
        known_crops.add(ch)
        edit,i,src,d=make_edit(row,bb,unseen,int(key[:8],16))
        x,y=score(row[3],bb)
        v,w=score(edit,bb)
        logs.append([key,src,d,x,v,y,w])
    def count(i,t):
        return dict(missed=sum(r[i+1]<t for r in logs),false_positive=sum(r[i]>=t for r in logs))
    result=dict(n=len(logs),clean_calibration=len(cal),threshold=cut,prior=count(3,bundle["cutoff"]),revised=count(5,cut))
    with (OUT/"context-confirm.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("page source intended prior_clean prior_edit revised_clean revised_edit".split())
        w.writerows(logs)
    (OUT/"context-confirm.json").write_text(json.dumps(result,indent=2))
    print(result)

if __name__=="__main__":
    main()
