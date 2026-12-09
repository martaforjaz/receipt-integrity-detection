"""Four-directed revision and paired evaluation on independent, readable CORU totals."""
import csv
import io
import json
import tarfile
from pathlib import Path

import joblib
import numpy as np
from PIL import Image,ImageOps
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, sobel
from scipy.special import expit
from scipy.stats import beta
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier
from tesserocr import PyTessBaseAPI,PSM
from context_audit import OUT,digest,kernel_generator,make_edit,representation,features,profiles,contextual,receipts
from wild_threshold import iter_amounts


def strokes(im,bb):
    vectors=[]
    for box in bb:
        a=np.asarray(im.crop(box).resize((24,32),Image.Resampling.BILINEAR),float)/255
        gx,gy=sobel(a,1),sobel(a,0)
        mag=np.hypot(gx,gy)
        theta=np.mod(np.arctan2(gy,gx),np.pi)
        bins=(theta*6/np.pi).astype(int)%6
        dark=(a.max()-a)/max(.02,np.ptp(a))
        v=[]
        for i in range(4):
            for j in range(3):
                sl=np.s_[i*8:(i+1)*8,j*8:(j+1)*8]
                v.extend(np.bincount(bins[sl].ravel(),weights=mag[sl].ravel(),minlength=6)/64)
                v.append(dark[sl].mean())
        vectors.append(v)
    arr=np.array(vectors)
    return np.column_stack([arr,arr-np.median(arr,axis=0),contextual(im,bb)])


def atlas_generator(development):
    """Fit class-conditional shape atlases in signed-distance space; sample a deformed atlas."""
    classes=[[] for _ in range(10)]
    for row,bb in development:
        for d,box in zip(row[2].replace(".",""),bb,strict=True):
            a=np.asarray(row[3].crop(box).resize((24,32),Image.Resampling.LANCZOS),float)
            mask=a<(a.min()+a.max())/2
            if mask.any() and not mask.all():
                classes[int(d)].append((distance_transform_edt(mask)-distance_transform_edt(~mask)).clip(-8,8).ravel())
    banks=[]
    for rows in classes:
        fit=KMeans(n_clusters=min(8,len(rows)),random_state=174,n_init=5).fit(rows)
        banks.append((fit.cluster_centers_.reshape(-1,32,24),np.bincount(fit.labels_)/len(rows)))
    grid=np.indices((32,24),dtype=float)
    def draw(d,seed):
        rng=np.random.default_rng(seed)
        centers,p=banks[d]
        center=centers[rng.choice(len(p),p=p)]
        disp=gaussian_filter(rng.normal(size=grid.shape),(0,3,3))
        coords=grid+disp*(rng.uniform(.25,.65)/max(.01,disp.std()))
        image=expit(map_coordinates(center,coords,order=1,mode="nearest")/rng.uniform(.5,.9))
        return image
    return draw


def run():
    root=Path("tmp")
    dev=list(receipts(next(root.glob("train-00000-of-00004*.parquet")),set()))
    train_gen=kernel_generator(dev)
    X,y,weights=[],[],[]
    with tarfile.open(root/"wildreceipt.tar") as tar:
        for row,bb in list(iter_amounts(tar,"train",set()))[:360]:
            X.extend(strokes(row[3],bb)); y.extend([0]*len(bb)); weights.extend([1]*len(bb))
            for rep in range(5):
                seed=int(row[0][:8],16)+rep
                edit,i,_,target=make_edit(row,bb,train_gen,seed)
                X.append(strokes(edit,bb)[i]); y.append(1); weights.append(4 if target==4 else 1)
    clf=ExtraTreesClassifier(n_estimators=180,min_samples_leaf=2,class_weight="balanced",random_state=340).fit(X,y,sample_weight=weights)
    base=joblib.load(OUT/"transfer-digit.joblib")[0]
    rescue=joblib.load(OUT/"loop-rescue.joblib")["rescue"]
    prof=joblib.load(OUT/"profile-transfer.joblib")
    ctx=joblib.load(OUT/"context-confirm.joblib")
    def scores(field,bb):
        a=base.predict_proba(representation(field,bb))[:,1]
        b=rescue.predict_proba(features(field,bb))[:,1]
        c=prof["profiles"].predict_proba(profiles(field,bb))[:,1]
        p=(.4*np.maximum(a,.45*a+.55*b)+.6*c).max()
        h=max(p,ctx["model"].predict_proba(contextual(field,bb))[:,1].max())
        v=clf.predict_proba(strokes(field,bb))[:,1].max()
        return float(p),float(h),float(.55*h+.45*v)
    folder=root/"coru-fields"
    manifest=json.loads((folder/"manifest.json").read_bytes())
    def calibration(r):
        return int(digest(("calibration"+r["key"]).encode())[:8],16)%3==0
    cal=[r for r in manifest if calibration(r)]
    clean=[scores(Image.open(folder/(r["key"]+".png")),r["boxes"])[2] for r in cal]
    cutoff=float(np.nextafter(sorted(clean,reverse=True)[int(.01*len(clean))],np.inf))
    joblib.dump(dict(specialist=clf,threshold=cutoff,baseline="context-confirm.joblib",weights=[.55,.45]),OUT/"coru-strokes.joblib",compress=3)
    heldout=atlas_generator(dev)
    cuts=[prof["cutoff"],ctx["threshold"],cutoff]
    logs=[]
    def read(api,im):
        im=ImageOps.expand(im,3,fill=int(np.percentile(np.asarray(im),90)))
        api.SetImage(im.resize((im.width*2,im.height*2),Image.Resampling.LANCZOS))
        return api.GetUTF8Text().strip().replace(",",".")
    with PyTessBaseAPI(path=str(root),lang="eng",psm=PSM.SINGLE_WORD) as api:
        api.SetVariable("tessedit_char_whitelist","0123456789.,")
        for r in manifest:
            if calibration(r):
                continue
            key=r["key"]
            f=Image.open(folder/(key+".png"))
            val=r["value"].replace(",",".")
            edit,i,src,d=make_edit((key,"",val,f),r["boxes"],heldout,int(key[:8],16))
            chars=list(val)
            chars[[j for j,c in enumerate(val) if c.isdigit()][i]]=str(d)
            readable=read(api,f)==val and read(api,edit)=="".join(chars)
            logs.append([key,r["file"],src,d,readable,*scores(f,r["boxes"]),*scores(edit,r["boxes"])])
    result=dict(calibration=len(cal),thresholds=cuts,all_pairs=len(logs))
    for name,rows in [("all",logs),("ocr_confirmed",[r for r in logs if r[4]])]:
        result[name]=dict(n=len(rows))
        for j,version in enumerate(["profile","context","new"]):
            fp=sum(r[5+j]>=cuts[j] for r in rows)
            missed=sum(r[8+j]<cuts[j] for r in rows)
            fours=[r for r in rows if r[3]==4]
            result[name][version]=dict(missed=missed,fp=fp,upper95=float(beta.ppf(.95,fp+1,len(rows)-fp)),fours=len(fours),missed_fours=sum(r[8+j]<cuts[j] for r in fours))
    with (OUT/"coru-strokes.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow("page id source target confirmed profile_clean context_clean new_clean profile_edit context_edit new_edit".split());w.writerows(logs)
    (OUT/"coru-strokes.json").write_text(json.dumps(result,indent=2))
    print(result)

if __name__=="__main__":
    run()
