"""Failure-driven, multiscale digit detector and independent latent diffusion test."""
import argparse
import csv
import json
import tarfile
import joblib
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import binom
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from torch import nn
from missed_analysis import replay
from wild_threshold import iter_amounts
from transfer_digit import OUT, representation
from single_digit import boxes


def multiscale(field, bb):
    rows=[]
    for b in bb:
        glyph=field.crop(b)
        v=[np.log(glyph.width),np.log(glyph.height)]
        for size in ((12,18),(24,36),glyph.size):
            a=np.asarray(glyph.resize(size,Image.Resampling.BILINEAR),dtype=float)/255
            for sigma in (.7,1.6):
                res=np.abs(a-gaussian_filter(a,sigma))
                v.extend([res.mean(),np.quantile(res,.9)])
        rows.append(v)
    arr=np.array(rows)
    return np.column_stack([representation(field,bb),arr,arr-np.median(arr,axis=0)])


def split_digits(field,value):
    # Use alternative ink cutoffs on pages skipped by the earlier segmentation.
    a=np.array(field)
    lo,hi=np.percentile(a,[5,95])
    for fraction in (.40,.60,.32,.70):
        binary=Image.fromarray(np.uint8(a>=lo+(hi-lo)*fraction)*255)
        regions=boxes(binary,value)
        if len(regions)>=3:
            return regions
    return []


def diffusion(rows):
    tiles,labels=[],[]
    for row,bb in rows:
        for d,b in zip(row[2].replace(".",""),bb,strict=True):
            a=np.asarray(row[3].crop(b).resize((16,24),Image.Resampling.LANCZOS),dtype=float)
            tiles.append(((a.max()-a)/max(1.,np.ptp(a))).ravel())
            labels.append(int(d))
    torch.manual_seed(72)
    torch.set_num_threads(2)
    p=PCA(n_components=20,whiten=True,random_state=4)
    x=torch.tensor(p.fit_transform(tiles),dtype=torch.float32)
    classes=torch.eye(10)[labels]
    model=nn.Sequential(nn.Linear(32,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,20))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    steps=32
    alpha=1-torch.linspace(.002,.24,steps)
    bar=alpha.cumprod(0)
    def noise(z,c,t):
        phase=t[:,None]*torch.pi/steps
        return model(torch.cat([z,c,phase.sin(),phase.cos()],1))
    for _ in range(1800):
        ix=torch.randint(len(x),(96,))
        t=torch.randint(steps,(96,))
        eps=torch.randn_like(x[ix])
        z=bar[t,None].sqrt()*x[ix]+(1-bar[t,None]).sqrt()*eps
        loss=(noise(z,classes[ix],t)-eps).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    @torch.no_grad()
    def sample(d,seed):
        torch.manual_seed(seed)
        z=torch.randn(1,20)
        for t in reversed(range(steps)):
            z=(z-(1-alpha[t])*noise(z,torch.eye(10)[[d]],torch.tensor([t]))/(1-bar[t]).sqrt())/alpha[t].sqrt()
            if t:
                z+=(((1-bar[t-1])/(1-bar[t]))*(1-alpha[t])).sqrt()*torch.randn_like(z)
        return p.inverse_transform(z.numpy()).reshape(24,16).clip(0,1)
    return sample


def run(wild,cord):
    _,cal,examples,seen,summary=replay(wild,cord)
    X,y,weights=[],[],[]
    for row,bb,edit,i,missed in examples:
        X.extend(multiscale(row[3],bb))
        y.extend([0]*len(bb))
        weights.extend([1]*len(bb))
        X.append(multiscale(edit,bb)[i])
        y.append(1)
        weights.append(2 if missed else 1)
    clf=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,class_weight="balanced",random_state=48)
    clf.fit(X,y,sample_weight=weights)
    def prob(field,bb):
        return clf.predict_proba(multiscale(field,bb))[:,1].max()
    val=[prob(row[3],bb) for row,bb in cal]
    k=max(i for i in range(len(val)) if binom.cdf(i,len(val),.05)<=.01)
    cut=float(np.nextafter(sorted(val,reverse=True)[k],np.inf))
    joblib.dump((clf,cut),OUT/"scale-digit.joblib",compress=3)
    gen=diffusion([(row,bb) for row,bb,*_ in examples])
    old,_=joblib.load(OUT/"transfer-digit.joblib")
    oldcut=json.loads((OUT/"wild-threshold.json").read_text())["threshold"]
    scores=[]
    with tarfile.open(wild) as archive:
        for split in ("train","test"):
            for row,bb in iter_amounts(archive,split,seen,split_digits):
                seed=int(row[0][:8],16)
                rng=np.random.default_rng(seed)
                i=int(rng.integers(len(bb)))
                before=int(row[2].replace(".","")[i])
                d=(before+int(rng.integers(1,10)))%10
                orig=row[3]
                b=bb[i]
                lo,hi=np.percentile(np.array(orig),[5,95])
                tile=Image.fromarray(np.uint8(hi-(hi-lo)*gen(d,seed))).resize(orig.crop(b).size,Image.Resampling.LANCZOS)
                edit=orig.copy()
                edit.paste(tile,b[:2])
                diff=np.asarray(edit)!=np.asarray(orig)
                assert diff.any() and diff.sum()==diff[b[1]:b[3],b[0]:b[2]].sum()
                scores.append([row[0],before,d,*[old.predict_proba(representation(f,bb))[:,1].max() for f in (orig,edit)],
                               prob(orig,bb),prob(edit,bb)])
    def counts(i,c):
        return dict(false_alerts=sum(int(r[i]>=c) for r in scores),detected=sum(int(r[i+1]>=c) for r in scores),
                    missed=sum(int(r[i+1]<c) for r in scores))
    with (OUT/"scale-transfer.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("page original_digit replacement_digit old_clean old_edit new_clean new_edit".split())
        w.writerows(scores)
    result=dict(diagnosis=summary,calibration=len(cal),threshold=cut,test=len(scores),previous=counts(3,oldcut),revised=counts(5,cut))
    (OUT/"scale-transfer.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wild")
    p.add_argument("cord")
    args=p.parse_args()
    run(args.wild,args.cord)
