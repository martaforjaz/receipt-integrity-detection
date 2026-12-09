"""Frozen baseline plus a shape-aware rescue score for one-digit changes."""
import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
import joblib
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, label, median_filter
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import BernoulliRBM
from scipy.special import expit
from scale_transfer import split_digits, diffusion
from transfer_digit import representation, OUT, receipts
from wild_threshold import iter_amounts
from single_digit import boxes


def geometry(im):
    a=np.asarray(im.resize((20,28),Image.Resampling.BILINEAR),dtype=float)
    ink=(a.max()-a)/max(1,np.ptp(a))
    out=[]
    for level in (.25,.45,.65,.8):
        mask=ink>level
        holes=binary_fill_holes(mask)^mask
        out.extend([label(holes)[1],holes.mean(),mask.mean(),*holes.reshape(4,7,2,10).mean((1,3)).ravel()])
    return out


def features(im,bb):
    g=np.array([geometry(im.crop(b)) for b in bb])
    return np.column_stack([representation(im,bb),g,g-np.median(g,axis=0)])


def make_edit(row,bb,gen,seed):
    rng=np.random.default_rng(seed)
    i=int(rng.integers(len(bb)))
    before=int(row[2].replace(".","")[i])
    d=(before+int(rng.integers(1,10)))%10
    im=row[3]
    lo,hi=np.percentile(np.asarray(im),[5,95])
    tile=Image.fromarray(np.uint8(hi-(hi-lo)*gen(d,seed))).resize(im.crop(bb[i]).size,Image.Resampling.LANCZOS)
    edit=im.copy()
    x,y,r,b=bb[i]
    edit.paste(tile,(x,y))
    diff=np.asarray(im)!=np.asarray(edit)
    assert diff.any() and diff.sum()==diff[y:b,x:r].sum()
    return edit,i,before,d


def train_rbm(rows):
    pools=[[] for _ in range(10)]
    for row,bb in rows:
        for d,b in zip(row[2].replace(".",""),bb,strict=True):
            a=np.asarray(row[3].crop(b).resize((16,24),Image.Resampling.LANCZOS),float)
            pools[int(d)].append(((a.max()-a)/max(1,np.ptp(a))).ravel())
    models=[BernoulliRBM(n_components=32,n_iter=100,learning_rate=.045,batch_size=12,random_state=d).fit(x)
            for d,x in enumerate(pools)]
    def draw(d,seed):
        m=models[d]
        rng=np.random.default_rng(seed)
        v=rng.random(384)<.4
        for _ in range(40):
            h=rng.random(32)<expit(m.components_@v+m.intercept_hidden_)
            prob=expit(h@m.components_+m.intercept_visible_)
            v=rng.random(384)<prob
        return prob.reshape(24,16)
    return draw


def additional_boxes(im,value):
    a=np.asarray(im)
    for source in [median_filter(a,size=(3,1)),median_filter(a,size=3),a]:
        lo,hi=np.percentile(source,[4,96])
        for f in (.48,.35,.65,.23,.77):
            bw=Image.fromarray(np.uint8(source>lo+(hi-lo)*f)*255)
            b=boxes(bw,value)
            if len(b)>=3:
                return b
    return []


def run(wild,paths):
    old,_=joblib.load(OUT/"transfer-digit.joblib")
    oldcut=json.loads((OUT/"wild-threshold.json").read_text())["threshold"]
    with (OUT/"scale-confirm.csv").open() as f:
        prior={r["page"]:r for r in csv.DictReader(f)}
    seen=set()
    source=[list(receipts(p,seen)) for p in paths]
    known=diffusion(source[0])
    X,y,weights=[],[],[]
    misses=0
    for p in paths:
        for row,bb in receipts(p,seen,split_digits):
            record=prior[row[0]]
            clean=features(row[3],bb)
            X.extend(clean)
            y.extend([0]*len(clean))
            weights.extend([1]*len(clean))
            for j in range(3):
                seed=int(row[0][:8],16)+j
                edit,i,b,d=make_edit(row,bb,known,seed)
                failed=j==0 and float(record["old_edit"])<oldcut
                if j==0:
                    assert (str(b),str(d))==(record["original"],record["target"])
                misses+=int(failed)
                X.append(features(edit,bb)[i])
                y.append(1)
                weights.append(3 if failed else 1)
    assert misses==31
    clf=ExtraTreesClassifier(n_estimators=180,min_samples_leaf=3,class_weight="balanced",random_state=89).fit(X,y,sample_weight=weights)
    def scores(im,bb):
        a=old.predict_proba(representation(im,bb))[:,1]
        b=clf.predict_proba(features(im,bb))[:,1]
        return a.max(),np.maximum(a,.45*a+.55*b).max()
    with tarfile.open(wild) as ar:
        base=[list(iter_amounts(ar,s,seen)) for s in ("train","test")]
        for s in ("train","test"):
            list(iter_amounts(ar,s,seen,split_digits))
        fresh=[v for s in ("train","test") for v in iter_amounts(ar,s,seen,additional_boxes)]
    # Hash allocation precedes scoring. Include matched-domain calibration pages.
    val=[v for v in fresh if int(v[0][0][:8],16)%3==0]
    test=[v for v in fresh if int(v[0][0][:8],16)%3!=0]
    def thresh(rows,rate):
        a=sorted((scores(r[3],b)[1] for r,b in rows),reverse=True)
        return float(np.nextafter(a[int(rate*len(a))],np.inf))
    cut=max(thresh(base[0],.025),thresh(val,.0125))
    joblib.dump(dict(rescue=clf,threshold=cut,base="transfer-digit.joblib"),OUT/"loop-rescue.joblib",compress=3)
    unknown=train_rbm(source[0]+source[1])
    logs=[]
    for row,bb in test:
        e,i,b,d=make_edit(row,bb,unknown,int(row[0][:8],16))
        a,c=scores(row[3],bb)
        z,t=scores(e,bb)
        logs.append([row[0],b,d,a,z,c,t])
    def counts(i,t):
        return dict(fp=sum(int(r[i]>=t) for r in logs),caught=sum(int(r[i+1]>=t) for r in logs),
                    missed=sum(int(r[i+1]<t) for r in logs))
    with (OUT/"loop-rescue-test.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("page from to old_clean old_edit revised_clean revised_edit".split())
        w.writerows(logs)
    result=dict(test=len(logs),matched_cal=len(val),other_cal=len(base[0]),cut=cut,
                baseline=counts(3,oldcut),revised=counts(5,cut))
    print(result)
    (OUT/"loop-rescue.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wild")
    p.add_argument("cord",nargs="+")
    a=p.parse_args()
    run(a.wild,a.cord)
