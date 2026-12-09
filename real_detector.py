"""Fit, calibrate and externally test an amount-crop classifier by merchant."""
import argparse
import csv
import hashlib
import io
import json
import re

import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageFont
from sklearn.ensemble import ExtraTreesClassifier

from detector import ROOT, metrics, score
from evaluate_real import aligned_features, learn_generator, replacement

OUT = ROOT / "artifacts"


def describe(field):
    a = np.asarray(field.convert("L"), dtype=float) / 255
    hist = np.bincount(np.rint(a * 255).astype(int).ravel(), minlength=256) / a.size
    stats = [*aligned_features(field), hist.max(), np.square(hist).sum(),
             hist[:4].sum(), hist[-4:].sum(), *np.quantile(a, [.01,.05,.25,.75,.95,.99])]
    for axis in (0, 1):
        grad = np.abs(np.diff(a, axis=axis))
        stats.extend([grad.mean(), (grad < .005).mean(), *np.quantile(grad, [.5,.8,.95,.99])])
        profile = (a < (np.quantile(a,.05) + np.quantile(a,.95))/2).mean(axis=axis)
        stats.extend([profile.std(), (profile == 0).mean(), np.abs(np.diff(profile)).mean()])
    return stats


def samples(path, pages, crops, exclude):
    for row in pq.read_table(path).to_pylist():
        words, tags = row["words"], row["ner_tags"]
        merchant = re.sub(r"[^A-Z0-9]", "", "".join(w.upper() for w,t in zip(words,tags) if t==0))
        totals = [(w,b) for w,t,b in zip(words,tags,row["bboxes"]) if t==3]
        if not merchant or merchant in exclude or len(totals)!=1:
            continue
        text, box = totals[0]
        if not re.fullmatch(r"[0-9]+[.][0-9]{2}",text):
            continue
        im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("L")
        key = hashlib.sha256(im.tobytes()).hexdigest()
        patch = im.crop(tuple(round(b*im.size[i%2]/1000) for i,b in enumerate(box)))
        crop_id = hashlib.sha256(patch.tobytes()).hexdigest()
        if min(patch.size)<2 or key in pages or crop_id in crops:
            continue
        pages.add(key)
        crops.add(crop_id)
        yield key, merchant, text, patch


def jpeg(im):
    buf=io.BytesIO()
    im.save(buf,"JPEG",quality=70)
    buf.seek(0)
    return Image.open(buf).convert("L")


def run(dev_path, test_path):
    pages, crops = set(), set()
    dev = list(samples(dev_path,pages,crops,set()))
    merchants = {m for _,m,_,_ in dev}
    groups = sorted(merchants, key=lambda m:hashlib.sha256(m.encode()).digest())
    calibration = set(groups[::3])
    fit_rows = [r for r in dev if r[1] not in calibration]
    val_rows = [r for r in dev if r[1] in calibration]
    fonts=[ImageFont.truetype(f,29) for f in ("arial.ttf","arialbd.ttf","times.ttf","cour.ttf","calibri.ttf","tahoma.ttf")]
    decoder=learn_generator(fonts)

    def variants(row):
        key, _, value, original=row
        torch.manual_seed(int(key[:8],16))
        changed=value[:-1]+str((int(value[-1])+1)%10)
        return original,replacement(changed,original.size,original,decoder,fonts[0])

    x=[describe(p) for r in fit_rows for p in variants(r)]
    clf=ExtraTreesClassifier(n_estimators=240,min_samples_leaf=3,max_features=.8,random_state=19)
    clf.fit(x,np.tile([0,1],len(fit_rows)))
    val=clf.predict_proba([describe(r[3]) for r in val_rows])[:,1]
    limit=int(.05*len(val))
    cut=float(np.nextafter(sorted(val,reverse=True)[limit],np.inf))
    joblib.dump((clf,cut),OUT/"real-detector.joblib",compress=3)
    test=list(samples(test_path,pages,crops,merchants))
    old=np.load(OUT/"model.npz")
    logs=[]
    for r in test:
        clean,edit=variants(r)
        versions=[clean,edit,jpeg(clean),jpeg(edit)]
        pred=clf.predict_proba([describe(p) for p in versions])[:,1]
        logs.append([r[0],r[1],*[float(score(aligned_features(p),old)) for p in versions[:2]],*pred])
    with (OUT/"real-v2-test.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("page merchant old_clean old_edit new_clean new_edit jpeg_clean jpeg_edit".split())
        w.writerows(logs)
    scores=np.array([r[2:] for r in logs]).T
    report=dict(fit=len(fit_rows), calibration=len(val_rows), calibration_false=int(sum(val>=cut)),
                test=len(test), test_merchants=len({r[1] for r in test}), threshold=cut,
                old=metrics(*scores[:2],float(old["threshold"])), new=metrics(*scores[2:4],cut),
                jpeg70=metrics(*scores[4:],cut))
    (OUT/"real-v2-results.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("benchmark")
    p.add_argument("development")
    p.add_argument("unseen")
    sub.add_parser("inspect-crop").add_argument("crop")
    args=parser.parse_args()
    if args.action=="benchmark":
        run(args.development,args.unseen)
    else:
        model,cut=joblib.load(OUT/"real-detector.joblib")
        with Image.open(args.crop) as im:
            prob=float(model.predict_proba([describe(im)])[0,1])
        print(json.dumps(dict(score=prob,threshold=cut,review=prob>=cut)))
