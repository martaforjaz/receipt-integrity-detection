"""Locked CORD transfer experiment. See transfer-results.json for the evaluation."""
import argparse
import csv
import hashlib
import json

import joblib
import numpy as np
from PIL import Image, ImageFont
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.mixture import GaussianMixture

from cord_digit import OUT, descriptor, receipts
from single_digit import learn_generator, modify, nmf_bank


def representation(field, regions):
    base = descriptor(field, regions)
    whole = np.asarray(field, dtype=float)
    q = np.quantile(whole,[.02,.05,.1,.90,.95,.98])
    extra = []
    for x,y,r,b in regions:
        a = whole[y:b,x:r]
        residual = np.abs(a-gaussian_filter(a,.8))
        border = np.r_[a[0],a[-1],a[:,0],a[:,-1]]
        extra.append([*(np.mean(a<v) for v in q),*(np.mean(a>v) for v in q),
                      *np.quantile(residual,[.25,.5,.75,.95]),*np.quantile(border,[.05,.95]),
                      np.std(a)/(1+whole.std()),a.min()-q[1],a.max()-q[-2]])
    extra=np.array(extra)
    return np.column_stack((base,extra,extra-np.median(extra,axis=0)))


def independent_generator(rows):
    # Learn class-specific latent distributions from authentic development glyphs.
    pools={str(d):[] for d in range(10)}
    for row,regions in rows:
        for digit,region in zip(row[2].replace(".",""),regions,strict=True):
            a=np.asarray(row[3].crop(region).resize((16,24),Image.Resampling.LANCZOS),dtype=float)
            pools[digit].append(((a.max()-a)/max(1.,np.ptp(a))).ravel())
    models={}
    for d,x in pools.items():
        p=PCA(n_components=min(8,len(x)-1),random_state=17)
        z=p.fit_transform(x)
        g=GaussianMixture(n_components=min(3,len(x)//5),covariance_type="diag",random_state=17).fit(z)
        models[d]=(p,g)
    return models


def unseen_edit(row,regions,models):
    rng=np.random.default_rng(int(row[0][:16],16))
    i=int(rng.integers(len(regions)))
    old=row[2].replace(".","")[i]
    new=str((int(old)+int(rng.integers(1,10)))%10)
    p,g=models[new]
    k=rng.choice(len(g.weights_),p=g.weights_)
    z=rng.normal(g.means_[k],np.sqrt(g.covariances_[k]))
    ink=p.inverse_transform(z[None,:]).reshape(24,16).clip(0,1)
    field=row[3]
    lo,hi=np.percentile(np.asarray(field),[5,95])
    tile=Image.fromarray(np.uint8(hi-(hi-lo)*ink)).resize(field.crop(regions[i]).size,Image.Resampling.LANCZOS)
    edit=field.copy()
    x,y,r,b=regions[i]
    edit.paste(tile,(x,y))
    diff=np.asarray(edit)!=np.asarray(field)
    assert diff.any() and diff.sum()==diff[y:b,x:r].sum()
    return edit,old,new


def run(train,cal,test):
    seen=set()
    training=list(receipts(train,seen))
    fonts=[ImageFont.truetype(f,29) for f in ("arial.ttf","arialbd.ttf","times.ttf","cour.ttf","calibri.ttf","tahoma.ttf")]
    generators=[nmf_bank(fonts),learn_generator(fonts)]
    X,y=[],[]
    for row,regions in training:
        X.extend(representation(row[3],regions))
        y.extend([0]*len(regions))
        for j in range(8):
            key=hashlib.sha256(f"{row[0]}/{j}".encode()).hexdigest()
            field,region,*_=modify((key,*row[1:]),regions,generators[j%2])
            X.append(representation(field,regions)[regions.index(region)])
            y.append(1)
    clf=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,class_weight="balanced",random_state=31).fit(X,y)
    def predict(im,regions):
        return clf.predict_proba(representation(im,regions))[:,1].max()
    val=[predict(row[3],regions) for path in cal for row,regions in receipts(path,seen)]
    cut=float(np.nextafter(sorted(val,reverse=True)[int(.01*len(val))],np.inf))
    joblib.dump((clf,cut),OUT/"transfer-digit.joblib",compress=3)
    third=independent_generator(training)
    prior,prior_cut=joblib.load(OUT/"cord-digit.joblib")
    logs=[]
    for path in test:
        for row,regions in receipts(path,seen):
            edit,old,new=unseen_edit(row,regions,third)
            fields=[row[3],edit]
            logs.append([row[0],old,new,*[prior.predict_proba(descriptor(f,regions))[:,1].max() for f in fields],
                         *[predict(f,regions) for f in fields]])
    with (OUT/"transfer-test.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("page original_digit replacement_digit prior_original prior_edit revised_original revised_edit".split())
        w.writerows(logs)
    def counts(i,c):
        return dict(false_alerts=sum(int(r[i]>=c) for r in logs),detected=sum(int(r[i+1]>=c) for r in logs),
                    missed=sum(int(r[i+1]<c) for r in logs))
    report=dict(training=len(training),calibration=len(val),cutoff=cut,test=len(logs),
                prior=counts(3,prior_cut),revised=counts(5,cut))
    (OUT/"transfer-results.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("train")
    p.add_argument("--cal",nargs="+",required=True)
    p.add_argument("--test",nargs="+",required=True)
    args=p.parse_args()
    run(args.train,args.cal,args.test)
