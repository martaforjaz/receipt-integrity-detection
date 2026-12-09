"""Boundary texture supplement to the frozen native-texture model."""
import csv
import json
import sys

import joblib
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
from scipy.stats import beta
from sklearn.ensemble import ExtraTreesClassifier
from tesserocr import PSM, PyTessBaseAPI

from native_texture import ROOT, MODEL, OUT, baseline, revised, receipts, independent_generator, make_edit
from coru_strokes import atlas_generator
from context_audit import digest

CANDIDATE=OUT/"boundary-texture.joblib"


def boundary_features(field,boxes):
    page=np.asarray(field,float)
    rows=[]
    for x,y,r,b in boxes:
        glyph=page[y:b,x:r]
        lo,hi=np.percentile(glyph,[5,95])
        scale=max(10,hi-lo)
        normalized=(glyph-lo)/scale
        row=[np.log(glyph.shape[1]),np.log(glyph.shape[0]),scale]
        for arr in (normalized,normalized.T):
            gradient=np.diff(arr,axis=0)
            row.extend(np.percentile(np.abs(gradient),[25,50,80,95]))
            if arr.shape[0]>=3:
                curvature=np.diff(gradient,axis=0)
                row.extend(np.percentile(np.abs(curvature),[25,50,80,95]))
            else:
                row.extend([0]*4)
        for s in (.7,1.5):
            residual=abs(normalized-gaussian_filter(normalized,s))
            for subset in (normalized<.1,normalized>.9):
                row.extend(np.percentile(residual[subset],[30,75,95]) if subset.any() else [0]*3)
        edges=[]
        if x>0: edges.append(abs(page[y:b,x]-page[y:b,x-1]))
        if r<page.shape[1]: edges.append(abs(page[y:b,r-1]-page[y:b,r]))
        if y>0: edges.append(abs(page[y,x:r]-page[y-1,x:r]))
        if b<page.shape[0]: edges.append(abs(page[b-1,x:r]-page[b,x:r]))
        jumps=np.concatenate(edges)/scale if edges else [0]
        row.extend(np.percentile(jumps,[25,50,80,95,99]))
        rows.append(row)
    mat=np.array(rows)
    return np.column_stack((mat,mat-np.median(mat,axis=0)))


def tensor_generator(dev):
    """Class-conditional bilinear glyph model with sampled coefficients."""
    bank=[[] for _ in range(10)]
    for row,bb in dev:
        for digit,box in zip(row[2].replace(".",""),bb,strict=True):
            tile=np.asarray(row[3].crop(box).resize((22,30),Image.Resampling.LANCZOS),float)
            bank[int(digit)].append((tile.max()-tile)/max(1,np.ptp(tile)))
    params=[]
    for tiles in bank:
        tiles=np.array(tiles)
        mean=tiles.mean(0)
        v=tiles-mean
        u=np.linalg.eigh(np.einsum("nij,nkj->ik",v,v))[1][:,-12:]
        w=np.linalg.eigh(np.einsum("nji,njk->ik",v,v))[1][:,-10:]
        codes=u.T@v@w
        params.append((mean,u,w,codes))
    def draw(d,seed):
        mean,u,w,codes=params[d]
        rng=np.random.default_rng(seed)
        a,b=rng.integers(len(codes),size=2)
        mix=rng.uniform(.12,.3)
        code=(1-mix)*codes[a]+mix*codes[b]+rng.normal(size=codes[a].shape)*codes.std(0)*.08
        return (mean+u@code@w.T).clip(0,1)
    return draw


def records(folder):
    return json.loads((folder/"manifest.json").read_bytes())


def fit(dev):
    native=joblib.load(MODEL)
    known={r["page"]:r for r in csv.DictReader((OUT/"native-texture.csv").open())}
    historic={r["page"] for r in csv.DictReader((OUT/"coru-strokes.csv").open())}
    X,y,weights=[],[],[]
    for folder,gen in [(ROOT/"coru-fields",atlas_generator(dev)),(ROOT/"coru-val-fields",independent_generator(dev))]:
        for row in records(folder):
            key=row["key"]
            if key not in (known if folder.name=="coru-val-fields" else historic):
                continue
            f=Image.open(folder/(key+".png")); bb=row["boxes"]
            X.extend(boundary_features(f,bb)); y.extend([0]*len(bb)); weights.extend([1]*len(bb))
            for j in range(3):
                e,i,_,_=make_edit((key,"",row["value"].replace(",","."),f),bb,gen,int(key[:8],16)+j)
                prev=known.get(key)
                missed=j==0 and prev and prev["confirmed"]=="True" and float(prev["new_edit"])<native["threshold"]
                X.append(boundary_features(e,bb)[i]); y.append(1); weights.append(3 if missed else 1)
    clf=ExtraTreesClassifier(n_estimators=240,min_samples_leaf=2,random_state=151,class_weight="balanced").fit(X,y,sample_weight=weights)
    joblib.dump(dict(model=clf),CANDIDATE,compress=3)


def eval_holdout(dev):
    native=joblib.load(MODEL)
    older,_=baseline()
    clf=joblib.load(CANDIDATE)["model"]
    def score(f,bb):
        a=revised(older(f,bb),native["model"],f,bb)
        b=float(clf.predict_proba(boundary_features(f,bb))[:,1].max())
        return a,.3*a+.7*b
    allrows=[(folder,r) for folder in [ROOT/"coru-fresh-test",ROOT/"coru-fresh-val"] for r in records(folder)]
    fresh_keys=[r["key"] for folder,r in allrows]
    historic={r["key"] for folder in [ROOT/"coru-fields",ROOT/"coru-val-fields"] for r in records(folder)}
    assert len(set(fresh_keys))==len(fresh_keys) and not historic.intersection(fresh_keys)
    cal,test=[],[]
    for folder,r in allrows:
        target=cal if int(digest(("boundary-cal"+r["key"]).encode())[:8],16)%4==0 else test
        target.append((folder,r))
    clean=[score(Image.open(folder/(r["key"]+".png")),r["boxes"])[1] for folder,r in cal]
    cut=float(np.nextafter(sorted(clean,reverse=True)[int(.01*len(clean))],np.inf))
    joblib.dump(dict(model=clf,threshold=cut,previous_weight=.3,calibration=[r["key"] for _,r in cal]),CANDIDATE,compress=3)
    gen=tensor_generator(dev)
    def read(api,im):
        pad=ImageOps.expand(im,3,fill=int(np.percentile(np.asarray(im),90)))
        api.SetImage(pad.resize((pad.width*2,pad.height*2),Image.Resampling.LANCZOS))
        return api.GetUTF8Text().strip().replace(",",".")
    logs=[]
    with PyTessBaseAPI(path=str(ROOT),lang="eng",psm=PSM.SINGLE_WORD) as api:
        api.SetVariable("tessedit_char_whitelist","0123456789.,")
        for folder,row in test:
            key=row["key"]; f=Image.open(folder/(key+".png")); bb=row["boxes"]
            value=row["value"].replace(",",".")
            e,i,src,d=make_edit((key,"",value,f),bb,gen,int(key[:8],16))
            chars=list(value); chars[[k for k,c in enumerate(value) if c.isdigit()][i]]=str(d)
            ok=read(api,f)==value and read(api,e)=="".join(chars)
            a,b=score(f,bb); c,h=score(e,bb)
            logs.append([key,src,d,ok,a,c,b,h])
    result=dict(calibration=len(cal),threshold=cut)
    for name,data in [("all",logs),("confirmed",[r for r in logs if r[3]])]:
        result[name]={"n":len(data)}
        for label,t,k in [("prior",native["threshold"],4),("revised",cut,6)]:
            fp=sum(r[k]>=t for r in data)
            result[name][label]=dict(missed=sum(r[k+1]<t for r in data),false_positives=fp,
                upper95=float(beta.ppf(.95,fp+1,len(data)-fp)))
    with (OUT/"boundary-texture.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow("page source intended confirmed prior_clean prior_edit revised_clean revised_edit".split());w.writerows(logs)
    (OUT/"boundary-texture.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    dev=list(receipts(next(ROOT.glob("train-00000-of-00004*.parquet")),set()))
    if sys.argv[1]=="fit":
        fit(dev)
    else:
        eval_holdout(dev)
