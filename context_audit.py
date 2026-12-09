"""Compare two frozen scoring rules on previously unused WildReceipt pages."""
import csv
import io
import json
import re
import sys
import tarfile
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import beta
from sklearn.decomposition import KernelPCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import NearestNeighbors

from frozen_audit import OUT, digest, generator, make_edit, profiles, features, representation, receipts
from profile_transfer import extra_regions, additional_boxes, boxes, split_digits


def kernel_generator(dev):
    bank = [[] for _ in range(10)]
    for row, regions in dev:
        for d, rect in zip(row[2].replace(".", ""), regions, strict=True):
            a = np.asarray(row[3].crop(rect).resize((16,24), Image.Resampling.LANCZOS), float)
            bank[int(d)].append(((a.max()-a)/max(1,np.ptp(a))).ravel())
    spaces = []
    for glyphs in bank:
        model = KernelPCA(n_components=min(16,len(glyphs)-1), kernel="rbf", gamma=.022,
                          fit_inverse_transform=True, alpha=.01, random_state=47)
        z = model.fit_transform(glyphs)
        neighbors = NearestNeighbors(n_neighbors=min(len(z),5)).fit(z).kneighbors(z, return_distance=False)
        spaces.append((model,z,neighbors))

    def draw(d,seed):
        rng = np.random.default_rng(seed)
        model,z,neighbors = spaces[d]
        i = rng.integers(len(z))
        j = rng.choice(neighbors[i,1:])
        weight = rng.uniform(.2,.8)
        sample = model.inverse_transform([weight*z[i]+(1-weight)*z[j]])[0]
        return sample.reshape(24,16).clip(0,1)
    return draw


def contextual(field, regions):
    page=np.asarray(field,float)
    rows=[]
    for x,y,r,b in regions:
        a=page[y:b,x:r]
        outside=np.ones(page.shape,bool)
        outside[y:b,x:r]=False
        ref=page[outside]
        q=np.percentile(ref,[1,3,5,8,92,95,97,99])
        smooth=gaussian_filter(a,.8)
        rows.append([*np.percentile(a,[0,1,5,15,50,85,95,99,100]),
                     *[np.mean(a<t) for t in q],np.mean(abs(a-smooth)),
                     *np.percentile(abs(a-smooth),[50,85,98]),
                     np.mean(abs(np.diff(a,axis=0))),np.mean(abs(np.diff(a,axis=1))),
                     np.mean(a==a.min()),np.mean(a==a.max()),np.log(a.size)])
    v=np.array(rows)
    return np.column_stack([v,v-np.median(v,axis=0)])


def projection_boxes(field,text):
    # Use local contrast normalization and alternate column occupancy thresholds.
    a=np.asarray(field,float)
    for sigma in [max(2,field.height*.45),max(1,field.height*.22)]:
        contrast=gaussian_filter(a,sigma)-a
        for level in [.12,.25,.36,.48]:
            mask=contrast>level*max(1,np.percentile(contrast,98))
            for frac in [.04,.12,.20]:
                col=mask.sum(0)>=max(1,int(field.height*frac))
                runs=np.flatnonzero(np.diff(np.r_[False,col,False])).reshape(-1,2)
                if len(runs)!=len(text):
                    continue
                bb=[]
                for c,(x,r) in zip(text,runs):
                    if c.isdigit():
                        ys=np.flatnonzero(mask[:,x:r].any(1))
                        if r-x<2 or len(ys)<4:
                            break
                        bb.append((x,ys[0],r,ys[-1]+1))
                if len(bb)==sum(c.isdigit() for c in text) and len(bb)>=3:
                    return bb
    return []


def main(folder):
    prior=list(csv.DictReader((OUT/"frozen-audit.csv").open()))
    records={r["page"]:r for r in prior}
    pack=joblib.load(OUT/"profile-transfer.joblib")
    cutoff=pack["cutoff"]
    old=joblib.load(OUT/"transfer-digit.joblib")[0]
    rescue=joblib.load(OUT/"loop-rescue.joblib")["rescue"]
    def old_score(f,bb):
        a=old.predict_proba(representation(f,bb))[:,1]
        b=rescue.predict_proba(features(f,bb))[:,1]
        c=pack["profiles"].predict_proba(profiles(f,bb))[:,1]
        return (.4*np.maximum(a,.45*a+.55*b)+.6*c).max()

    dev=list(receipts(next(folder.glob("train-00000-of-00004*.parquet")),set()))
    gru=generator(dev)
    excluded=set(records)
    for p in folder.glob("*.parquet"):
        for batch in pq.ParquetFile(p).iter_batches(columns=["image"],batch_size=8):
            for r in batch.to_pylist():
                excluded.add(digest(Image.open(io.BytesIO(r["image"]["bytes"])).convert("L").tobytes()))
    for path in OUT.glob("*.csv"):
        if path.name in {"context-audit.csv","context-confirm.csv"}:
            continue
        for r in csv.DictReader(path.open()):
            excluded.add(r.get("page",r.get("page_hash","")))
    train=[]
    fresh=[]
    cal=[]
    old_crops=set()
    with tarfile.open(folder/"wildreceipt.tar") as archive:
        for split in ["train","test"]:
            for raw in archive.extractfile(f"wildreceipt/{split}.txt"):
                row=json.loads(raw)
                totals=[a for a in row["annotations"] if a["label"]==23]
                if not totals:
                    continue
                page=Image.open(io.BytesIO(archive.extractfile("wildreceipt/"+row["file_name"]).read())).convert("L")
                key=digest(page.tobytes())
                candidates=[]
                for t in totals:
                    q=np.array(t["box"]).reshape(-1,2)
                    field=page.crop(tuple(np.r_[q.min(0),q.max(0)].astype(int)))
                    if min(field.size)<4:
                        continue
                    rawval=t["text"]
                    txt=re.sub("[^0-9]",".",rawval.strip().replace(" ",""))
                    if not re.fullmatch(r"[^0-9]{0,5}[0-9][0-9.,: ]*[0-9][^0-9]{0,2}",rawval.strip()):
                        continue
                    rec=(key,"",txt,field)
                    crop=digest(field.tobytes())
                    standard=re.fullmatch(r"\$?[0-9]+[.,][0-9]{2}",rawval)
                    bb=extra_regions(field,txt)
                    if standard:
                        classic=boxes(field,txt)
                        prev=classic or split_digits(field,txt) or additional_boxes(field,txt) or bb
                        if prev:
                            excluded.add(key)
                            old_crops.add(crop)
                            if classic and split=="train":
                                cal.append((rec,classic))
                    if key in records and bb and key not in {r[0][0] for r in train}:
                        train.append((rec,bb))
                        old_crops.add(crop)
                    if key not in excluded:
                        new=projection_boxes(field,txt)
                        if new:
                            candidates.append((rec,new,crop))
                if candidates:
                    fresh.append(candidates[0])
    assert len(train)==len(prior)
    X,y,w=[],[],[]
    for row,bb in train:
        field=row[3]
        edit,i,src,d=make_edit(row,bb,gru,int(row[0][:8],16))
        saved=records[row[0]]
        assert (src,d)==(int(saved["old_digit"]),int(saved["intended_digit"]))
        X.extend(contextual(field,bb))
        y.extend([0]*len(bb))
        w.extend([1]*len(bb))
        X.append(contextual(edit,bb)[i])
        y.append(1)
        w.append(3 if float(saved["score_edit"])<cutoff else 1)
    model=ExtraTreesClassifier(n_estimators=220,min_samples_leaf=2,class_weight="balanced",random_state=66).fit(X,y,sample_weight=w)
    def scores(f,bb):
        a=float(old_score(f,bb))
        b=float(model.predict_proba(contextual(f,bb))[:,1].max())
        return a,max(a,b)
    cv=[scores(row[3],bb)[1] for row,bb in cal]
    threshold=max(cutoff,float(np.nextafter(sorted(cv,reverse=True)[int(.016*len(cv))],np.inf)))
    joblib.dump(dict(model=model,threshold=threshold),OUT/"context-audit.joblib",compress=3)
    unseen=kernel_generator(dev)
    logs=[]
    for row,bb,crop in fresh:
        key=row[0]
        if key in excluded or crop in old_crops:
            continue
        excluded.add(key)
        old_crops.add(crop)
        edit,i,src,d=make_edit(row,bb,unseen,int(key[:8],16))
        c0,c1=scores(row[3],bb)
        e0,e1=scores(edit,bb)
        logs.append([key,src,d,c0,e0,c1,e1])
    def metrics(i,t):
        return dict(missed=sum(r[i+1]<t for r in logs),false_positive=sum(r[i]>=t for r in logs))
    result=dict(n=len(logs),calibration=len(cv),threshold=threshold,prior=metrics(3,cutoff),revised=metrics(5,threshold))
    with (OUT/"context-audit.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow("page source target prior_clean prior_edit revised_clean revised_edit".split())
        writer.writerows(logs)
    (OUT/"context-audit.json").write_text(json.dumps(result,indent=2))
    print(result)

if __name__=="__main__":
    main(Path(sys.argv[1]))
