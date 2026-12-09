"""Cross-generator, paired test on previously unused SROIE receipt pages."""
import argparse
import csv
import hashlib
import json

import joblib
import numpy as np
import torch
from PIL import Image, ImageFont
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import NMF
from sklearn.ensemble import ExtraTreesClassifier

from evaluate_real import learn_generator, printed
from real_detector import OUT, describe, samples


def boxes(field, value):
    a = np.array(field)
    lo, hi = np.percentile(a, [5, 95])
    ink = a < (lo+hi)/2
    cols = np.where(np.diff(np.r_[False, ink.any(0), False]))[0].reshape(-1, 2)
    if len(cols) != len(value):
        return []
    result = []
    for c,(left,right) in zip(value,cols):
        if c == ".":
            continue
        y = np.where(ink[:, left:right].any(1))[0]
        if right-left < 2 or len(y)<4:
            return []
        result.append((int(left),int(y[0]),int(right),int(y[-1]+1)))
    return result


def nmf_bank(fonts):
    # Per-class nonnegative dictionary, sampled in latent coefficient space.
    bank = {}
    for c in "0123456789":
        x = np.stack([np.asarray(printed(c,f)).ravel()/255 for f in fonts])
        m = NMF(n_components=3,init="nndsvda",random_state=12,max_iter=1200)
        bank[c] = m.fit_transform(x),m.components_
    return bank


def modify(row, regions, generator):
    key, _, value, field = row
    rng = np.random.default_rng(int(key[:16],16))
    idx = int(rng.integers(len(regions)))
    box = regions[idx]
    before = value.replace(".","")[idx]
    digit = str((int(before)+int(rng.integers(1,10)))%10)
    if isinstance(generator,dict):
        weights, basis = generator[digit]
        coef = rng.dirichlet(np.ones(len(weights))*.6) @ weights
        ink = (coef@basis).reshape(24,16).clip(0,1)
    else:
        torch.manual_seed(int(key[:8],16))
        label = torch.eye(10)[int(digit)].reshape(1,10)
        with torch.no_grad():
            ink = generator(torch.cat([torch.randn(1,4),label],1)).reshape(24,16).numpy()
    lo,hi=np.percentile(np.array(field),[5,95])
    tile=Image.fromarray(np.uint8(hi-(hi-lo)*ink)).resize(field.crop(box).size,Image.Resampling.LANCZOS)
    edit=field.copy()
    edit.paste(tile,box[:2])
    diff=np.asarray(edit)!=np.asarray(field)
    x,y,r,b=box
    assert diff.any() and diff.sum()==diff[y:b,x:r].sum()
    return edit,box,before,digit


def signature(im):
    a=np.asarray(im.resize((12,18),Image.Resampling.BILINEAR)).astype(float)/255
    a=(a-a.min())/max(.03,a.max()-a.min())
    return [*a.reshape(6,3,4,3).mean((1,3)).ravel(),np.abs(a-gaussian_filter(a,1)).mean(),
            *np.quantile(a,[.1,.25,.5,.75,.9])]


def assess(clf, rows):
    return np.array([clf.predict_proba([signature(field.crop(b)) for b in bb])[:,1].max()
                     for field,bb in rows])


def run(devpath,freshpath):
    fonts=[ImageFont.truetype(f,29) for f in ("arial.ttf","arialbd.ttf","times.ttf","cour.ttf","calibri.ttf","tahoma.ttf")]
    vae=learn_generator(fonts)
    nmf=nmf_bank(fonts)
    pages,crops=set(),set()
    dev=list(samples(devpath,pages,crops,set()))
    with (OUT/"real-v2-test.csv").open() as f:
        previous={r["page"] for r in csv.DictReader(f)}
    with (OUT/"real-scores.csv").open() as f:
        prior_all={r["page_hash"] for r in csv.DictReader(f)}
    fresh=list(samples(freshpath,pages,crops,set()))
    def eligible(rows):
        return [(r,b) for r in rows if (b:=boxes(r[3],r[2]))]
    train=eligible(dev)
    val=eligible([r for r in fresh if r[0] in previous])
    test=eligible([r for r in fresh if r[0] not in previous|prior_all])
    x,y=[],[]
    for row,bb in train:
        edited,b,_,_=modify(row,bb,vae)
        x.extend([signature(row[3].crop(b)),signature(edited.crop(b))])
        y.extend([0,1])
    clf=ExtraTreesClassifier(n_estimators=200,min_samples_leaf=3,random_state=31).fit(x,y)
    v=assess(clf,[(r[3],b) for r,b in val])
    # Two percent validation budget provides headroom for the five percent test goal.
    cut=float(np.nextafter(sorted(v,reverse=True)[int(.02*len(v))],np.inf))
    joblib.dump((clf,cut),OUT/"single-digit.joblib",compress=3)
    old,old_cut=joblib.load(OUT/"real-detector.joblib")
    edits=[modify(r,b,nmf) for r,b in test]
    # Original digit intervals serve as oracle geometry for the local classifier.
    # Both arms receive every digit interval; the classifier does not receive the edited index.
    a=assess(clf,[(r[3],b) for r,b in test])
    z=assess(clf,[(e[0],b) for (_,b),e in zip(test,edits)])
    oa=old.predict_proba([describe(r[3]) for r,_ in test])[:,1]
    oz=old.predict_proba([describe(e[0]) for e in edits])[:,1]
    with (OUT/"single-digit.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("page from to box old_clean old_edit new_clean new_edit".split())
        for ((r,_),e,p,q,s,t) in zip(test,edits,oa,oz,a,z):
            w.writerow([r[0],e[2],e[3],e[1],p,q,s,t])
    result=dict(train=len(train),validation=len(val),validation_fp=int(sum(v>=cut)),
                fresh_before_segmentation=sum(r[0] not in previous|prior_all for r in fresh),
                test=len(test),merchants=len({r[1] for r,_ in test}),threshold=cut,
                previous=dict(fp=int(sum(oa>=old_cut)),tp=int(sum(oz>=old_cut))),
                revised=dict(fp=int(sum(a>=cut)),tp=int(sum(z>=cut))))
    (OUT/"single-digit.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("development")
    p.add_argument("fresh")
    args=p.parse_args()
    run(args.development,args.fresh)
