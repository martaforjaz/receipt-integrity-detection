"""Failure-directed revision, calibrated and tested on disjoint receipt hashes."""
import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from PIL import Image
from scipy.ndimage import median_filter
from sklearn.ensemble import ExtraTreesClassifier
from loop_rescue import OUT, receipts, representation, features, make_edit, train_rbm, additional_boxes
from wild_threshold import iter_amounts
from single_digit import boxes
from scale_transfer import split_digits


def profiles(im,bb):
    values=[]
    for box in bb:
        a=np.asarray(im.crop(box).resize((16,24),Image.Resampling.BILINEAR),float)
        ink=(a.max()-a)/max(1,np.ptp(a))
        v=[]
        for level in (.25,.5,.75):
            m=ink>level
            for axis in (0,1):
                p=m.mean(axis=axis)
                transitions=np.abs(np.diff(m.astype(float),axis=axis)).sum(axis=axis)
                for arr in (p,transitions):
                    v.extend(np.mean(z) for z in np.array_split(arr,4))
        values.append(v)
    v=np.array(values)
    return np.column_stack([features(im,bb),v,v-np.median(v,axis=0)])


def implicit_generator(source):
    """Neural coordinate renderer with learned per-glyph style embeddings."""
    torch.manual_seed(108)
    torch.set_num_threads(2)
    imgs,ds=[],[]
    for row,bb in source:
        for d,b in zip(row[2].replace(".",""),bb,strict=True):
            a=np.asarray(row[3].crop(b).resize((16,24),Image.Resampling.LANCZOS),float)
            imgs.append(((a.max()-a)/max(1,np.ptp(a))).ravel())
            ds.append(int(d))
    target=torch.tensor(np.array(imgs),dtype=torch.float32)
    classes=torch.eye(10)[ds]
    coords=torch.cartesian_prod(torch.linspace(-1,1,24),torch.linspace(-1,1,16))
    basis=torch.cat([coords,*[f(coords*k*np.pi) for k in (1,2,4,8) for f in (torch.sin,torch.cos)]],1)
    style=nn.Embedding(len(ds),6)
    net=nn.Sequential(nn.Linear(34,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,1),nn.Sigmoid())
    opt=torch.optim.Adam([*style.parameters(),*net.parameters()],lr=.002)
    for _ in range(1100):
        ix=torch.randint(len(ds),(768,))
        xy=torch.randint(384,(768,))
        pred=net(torch.cat([basis[xy],classes[ix],style(ix)],1)).flatten()
        loss=(pred-target[ix,xy]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    @torch.no_grad()
    def draw(d,seed):
        rng=np.random.default_rng(seed)
        i,j=rng.choice(np.flatnonzero(np.asarray(ds)==d),2)
        z=.65*style.weight[i]+.35*style.weight[j]
        return net(torch.cat([basis,classes[i].expand(384,-1),z.expand(384,-1)],1)).reshape(24,16).numpy()
    return draw


def extra_regions(field,text):
    b=additional_boxes(field,text)
    if b:
        return b
    a=np.asarray(field)
    for ink in [a,median_filter(a,3)]:
        lo,hi=np.percentile(ink,[3,97])
        for frac in (.28,.42,.55,.68):
            mask=ink<lo+(hi-lo)*frac
            # Suppress isolated specks when separating characters into columns.
            substantial=mask.sum(0)>=max(2,round(field.height*.09))
            runs=np.where(np.diff(np.r_[False,substantial,False]))[0].reshape(-1,2)
            if len(runs)!=len(text):
                continue
            bb=[]
            for c,(x,r) in zip(text,runs):
                if not c.isdigit():
                    continue
                yy=np.where(mask[:,x:r].any(1))[0]
                if len(yy)<4 or r-x<2:
                    break
                bb.append((int(x),int(yy[0]),int(r),int(yy[-1]+1)))
            if len(bb)==sum(c.isdigit() for c in text) and len(bb)>=3:
                return bb
    return []


def new_cord(paths,seen):
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
            for r in batch.to_pylist():
                g=json.loads(r["ground_truth"])
                ws=[w for l in g["valid_line"] if l["category"]=="total.total_price" for w in l["words"]
                    if not w["is_key"] and re.fullmatch(r"(?:Rp\.?\s*)?[0-9][0-9,.]*",w["text"],re.I)]
                if len(ws)!=1:
                    continue
                im=Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
                key=hashlib.sha256(im.tobytes()).hexdigest()
                if key in seen:
                    continue
                w=ws[0]
                q=w["quad"]
                rect=tuple(fn(q[f"{axis}{i}"] for i in range(1,5)) for fn in (min,max) for axis in "xy")
                field=im.crop(rect)
                if min(field.size)<4:
                    continue
                txt=re.sub(r"[^0-9]",".",w["text"].replace(" ",""))
                b=extra_regions(field,txt)
                h=hashlib.sha256(field.tobytes()).hexdigest()
                if len(b)>=3 and h not in seen:
                    seen.update([h,key])
                    yield (key,"",txt,field),b


def run(wild,paths):
    seen=set()
    src=[list(receipts(p,seen)) for p in paths]
    for p in paths:
        list(receipts(p,seen,split_digits))
    with tarfile.open(wild) as ar:
        bases=[list(iter_amounts(ar,s,seen)) for s in ("train","test")]
        for fn in (split_digits,additional_boxes):
            for s in ("train","test"):
                rows=list(iter_amounts(ar,s,seen,fn))
                if fn==additional_boxes and s=="train":
                    historic=rows
                elif fn==additional_boxes:
                    historic+=rows
        fresh=[v for s in ("train","test") for v in iter_amounts(ar,s,seen,extra_regions)]
    fresh+=list(new_cord(paths,seen))
    records={r["page"]:r for r in csv.DictReader((OUT/"loop-rescue-test.csv").open())}
    old=joblib.load(OUT/"transfer-digit.joblib")[0]
    pack=joblib.load(OUT/"loop-rescue.joblib")
    rbm=train_rbm(src[0]+src[1])
    X,y,weight=[],[],[]
    replicated=0
    for row,bb in historic+bases[1]:
        X.extend(profiles(row[3],bb))
        y.extend([0]*len(bb))
        weight.extend([1]*len(bb))
        for j in range(3):
            seed=int(row[0][:8],16)+j
            edit,i,_,d=make_edit(row,bb,rbm,seed)
            rec=records.get(row[0])
            miss=j==0 and rec is not None and float(rec["revised_edit"])<pack["threshold"]
            replicated+=int(miss)
            X.append(profiles(edit,bb)[i])
            y.append(1)
            weight.append(4 if miss else (2 if d in (0,3,9) else 1))
    assert replicated==18
    clf=ExtraTreesClassifier(n_estimators=200,min_samples_leaf=2,class_weight="balanced",random_state=63).fit(X,y,sample_weight=weight)
    def scores(f,b):
        a=old.predict_proba(representation(f,b))[:,1]
        c=pack["rescue"].predict_proba(features(f,b))[:,1]
        prior=np.maximum(a,.45*a+.55*c)
        aux=clf.predict_proba(profiles(f,b))[:,1]
        return prior.max(),(.4*prior+.6*aux).max()
    def iscal(row):
        return int(hashlib.sha256(("cal76"+row[0]).encode()).hexdigest()[:8],16)%4==0
    val=[v for v in fresh if iscal(v[0])]
    test=[v for v in fresh if not iscal(v[0])]
    def cutoff(data,rate):
        vals=sorted((scores(r[3],b)[1] for r,b in data),reverse=True)
        return float(np.nextafter(vals[int(len(vals)*rate)],np.inf))
    cut=max(cutoff(val,.015),cutoff(bases[0],.025))
    joblib.dump(dict(profiles=clf,cutoff=cut),OUT/"profile-transfer.joblib",compress=3)
    unknown=implicit_generator(src[0])
    logs=[]
    for row,bb in test:
        e,i,old_digit,d=make_edit(row,bb,unknown,int(row[0][:8],16))
        a,c=scores(row[3],bb)
        z,t=scores(e,bb)
        logs.append([row[0],old_digit,d,a,z,c,t])
    def count(i,t):
        return dict(missed=sum(int(r[i+1]<t) for r in logs),false_alerts=sum(int(r[i]>=t) for r in logs))
    result=dict(test=len(test),fresh_calibration=len(val),wild_calibration=len(bases[0]),cutoff=cut,
                prior=count(3,pack["threshold"]),revised=count(5,cut))
    with (OUT/"profile-transfer.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("page old_digit new_digit previous_clean previous_edit revised_clean revised_edit".split())
        w.writerows(logs)
    (OUT/"profile-transfer.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wild")
    p.add_argument("parquet",nargs="+")
    a=p.parse_args()
    run(a.wild,a.parquet)
