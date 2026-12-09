"""Train on previously evaluated CORU photos. Freeze before opening the independent partition."""
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
from scipy.stats import beta
from sklearn.decomposition import FastICA
from sklearn.ensemble import ExtraTreesClassifier
from tesserocr import PyTessBaseAPI, PSM

from coru_strokes import atlas_generator
from context_audit import OUT, features, make_edit, profiles, receipts, representation

ROOT=Path("tmp")
MODEL=OUT/"native-texture.joblib"


def texture(field,boxes):
    page=np.asarray(field,dtype=float)
    rows=[]
    for x,y,r,b in boxes:
        glyph=page[y:b,x:r]
        mask=np.ones(page.shape,bool)
        mask[y:b,x:r]=False
        reference=page[mask]
        values=[np.log(glyph.size),np.log(glyph.shape[0])]
        for level in (2,5,10,50,90,95,98):
            q=np.percentile(reference,level)
            values.extend([np.mean(glyph<q),np.mean(np.abs(glyph-q)<=1.5)])
        for sigma in (.65,1.25,2.5):
            high=np.abs(glyph-gaussian_filter(glyph,sigma))
            for strip in (glyph<=np.percentile(glyph,25),glyph>=np.percentile(glyph,75)):
                values.extend(np.percentile(high[strip],[25,50,90]))
        for axis in (0,1):
            dif=np.abs(np.diff(glyph,axis=axis))
            values.extend([np.mean(dif==0),np.mean(dif<=2),*np.percentile(dif,[25,75,95])])
        rows.append(values)
    mat=np.array(rows)
    return np.column_stack([mat,mat-np.median(mat,axis=0)])


def independent_generator(dev):
    """Class-specific independent-component renderer with perturbed latent coefficients."""
    bank=[[] for _ in range(10)]
    for row,bb in dev:
        for digit,box in zip(row[2].replace(".",""),bb,strict=True):
            a=np.asarray(row[3].crop(box).resize((20,28),Image.Resampling.LANCZOS),float)
            bank[int(digit)].append(((a.max()-a)/max(1,np.ptp(a))).ravel())
    spaces=[]
    for rows in bank:
        ica=FastICA(n_components=min(12,len(rows)-2),random_state=513,max_iter=900,tol=.004)
        codes=ica.fit_transform(rows)
        spaces.append((ica,codes))
    def draw(d,seed):
        rng=np.random.default_rng(seed)
        ica,codes=spaces[d]
        z=codes[rng.integers(len(codes))].copy()
        z+=rng.normal(0,.12,len(z))
        return ica.inverse_transform(z[None])[0].reshape(28,20).clip(0,1)
    return draw


def baseline():
    base=joblib.load(OUT/"transfer-digit.joblib")[0]
    rescue=joblib.load(OUT/"loop-rescue.joblib")["rescue"]
    prof=joblib.load(OUT/"profile-transfer.joblib")
    def score(f,bb):
        a=base.predict_proba(representation(f,bb))[:,1]
        b=rescue.predict_proba(features(f,bb))[:,1]
        c=prof["profiles"].predict_proba(profiles(f,bb))[:,1]
        return float((.4*np.maximum(a,.45*a+.55*b)+.6*c).max())
    return score,prof["cutoff"]


def revised(old,clf,f,bb):
    return .25*old+.75*float(clf.predict_proba(texture(f,bb))[:,1].max())


def fit(dev):
    folder=ROOT/"coru-fields"
    history={r["page"]:r for r in csv.DictReader((OUT/"coru-strokes.csv").open())}
    records=json.loads((folder/"manifest.json").read_bytes())
    gen=atlas_generator(dev)
    old,oldcut=baseline()
    X,y,weights=[],[],[]
    for row in records:
        key=row["key"]
        if key not in history:
            continue
        f=Image.open(folder/(key+".png"))
        bb=row["boxes"]
        X.extend(texture(f,bb)); y.extend([0]*len(bb)); weights.extend([1]*len(bb))
        for j in range(4):
            e,i,_,_=make_edit((key,"",row["value"].replace(",","."),f),bb,gen,int(key[:8],16)+j)
            x,t,r,b=bb[i]
            small=(r-x)*(b-t)<=741
            failed=j==0 and history[key]["confirmed"]=="True" and float(history[key]["profile_edit"])<oldcut
            X.append(texture(e,bb)[i]); y.append(1); weights.append(1+small+failed)
    clf=ExtraTreesClassifier(n_estimators=240,min_samples_leaf=2,class_weight="balanced",random_state=48).fit(X,y,sample_weight=weights)
    vals=[]
    for row in records:
        if row["key"] not in history:
            f=Image.open(folder/(row["key"]+".png"))
            bb=row["boxes"]
            vals.append(revised(old(f,bb),clf,f,bb))
    cut=float(np.nextafter(sorted(vals,reverse=True)[int(.01*len(vals))],np.inf))
    joblib.dump(dict(model=clf,threshold=cut,calibration=len(vals),baseline="profile-transfer",old_weight=.25),MODEL,compress=3)


def evaluate(dev):
    folder=ROOT/"coru-val-fields"
    records=json.loads((folder/"manifest.json").read_bytes())
    pack=joblib.load(MODEL)
    clf,cut=pack["model"],pack["threshold"]
    old,oldcut=baseline()
    gen=independent_generator(dev)
    logs=[]
    def read(api,im):
        im=ImageOps.expand(im,3,fill=int(np.percentile(np.asarray(im),90)))
        api.SetImage(im.resize((im.width*2,im.height*2),Image.Resampling.LANCZOS))
        return api.GetUTF8Text().strip().replace(",",".")
    with PyTessBaseAPI(path=str(ROOT),lang="eng",psm=PSM.SINGLE_WORD) as api:
        api.SetVariable("tessedit_char_whitelist","0123456789.,")
        for row in records:
            key=row["key"]
            f=Image.open(folder/(key+".png")); bb=row["boxes"]
            value=row["value"].replace(",",".")
            e,i,src,d=make_edit((key,"",value,f),bb,gen,int(key[:8],16))
            chars=list(value)
            chars[[k for k,c in enumerate(value) if c.isdigit()][i]]=str(d)
            ok=read(api,f)==value and read(api,e)=="".join(chars)
            a,b=old(f,bb),old(e,bb)
            logs.append([key,src,d,ok,a,b,revised(a,clf,f,bb),revised(b,clf,e,bb)])
    result=dict(calibration=pack["calibration"],threshold=cut)
    for name,data in [("all",logs),("confirmed",[r for r in logs if r[3]])]:
        result[name]={"n":len(data)}
        for label,t,k in [("old",oldcut,4),("new",cut,6)]:
            fp=sum(r[k]>=t for r in data)
            result[name][label]=dict(missed=sum(r[k+1]<t for r in data),false_positives=fp,
                                     fpr_upper_95=float(beta.ppf(.95,fp+1,len(data)-fp)))
    with (OUT/"native-texture.csv").open("w",newline="") as stream:
        w=csv.writer(stream); w.writerow("page source target confirmed old_clean old_edit new_clean new_edit".split()); w.writerows(logs)
    (OUT/"native-texture.json").write_text(json.dumps(result,indent=2))
    print(result)

if __name__=="__main__":
    dev=list(receipts(next(ROOT.glob("train-00000-of-00004*.parquet")),set()))
    if sys.argv[1]=="fit":
        fit(dev)
    else:
        evaluate(dev)
