"""Recalibrate the frozen CORD classifier on WildReceipt clean pages."""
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
from scipy.stats import binom

from transfer_digit import OUT, receipts, independent_generator, representation, unseen_edit
from single_digit import boxes


def iter_amounts(archive, split, seen, segment=boxes):
    for raw in archive.extractfile(f"wildreceipt/{split}.txt"):
        row=json.loads(raw)
        entries=[a for a in row["annotations"] if a["label"]==23]
        valid=[a for a in entries if re.fullmatch(r"\$?[0-9]+[.,][0-9]{2}",a["text"])]
        if not valid:
            continue
        blob=archive.extractfile("wildreceipt/"+row["file_name"]).read()
        page=Image.open(io.BytesIO(blob)).convert("L")
        key=hashlib.sha256(page.tobytes()).hexdigest()
        if key in seen:
            continue
        for entry in valid:
            poly=np.array(entry["box"]).reshape(-1,2)
            rect=tuple(np.rint(np.r_[poly.min(0),poly.max(0)]).astype(int))
            field=page.crop(rect)
            if min(field.size)<3:
                continue
            text=entry["text"].replace(",",".")
            # Treat a separated currency sign like punctuation for segmentation.
            regions=segment(field,text.replace("$","."))
            cropkey=hashlib.sha256(field.tobytes()).hexdigest()
            if len(regions)<3 or cropkey in seen:
                continue
            seen.update([key,cropkey])
            yield (key,"",text.lstrip("$"),field),regions
            break


def run(wild,cord):
    seen=set()
    generator=independent_generator(list(receipts(cord,seen)))
    model,previous=joblib.load(OUT/"transfer-digit.joblib")
    def predict(field,bb):
        return float(model.predict_proba(representation(field,bb))[:,1].max())
    with tarfile.open(wild) as archive:
        val=[predict(row[3],bb) for row,bb in iter_amounts(archive,"train",seen)]
        # Lowest order-statistic cutoff with a one-sided 95% tolerance bound.
        k=max(i for i in range(len(val)) if binom.cdf(i,len(val),.05)<=.05)
        cut=float(np.nextafter(sorted(val,reverse=True)[k],np.inf))
        settings=dict(threshold=cut,calibration_count=len(val),
                      calibration_alerts=sum(x>=cut for x in val),previous=float(previous))
        (OUT/"wild-threshold.json").write_text(json.dumps(settings,indent=2))
        rows=[]
        for row,bb in iter_amounts(archive,"test",seen):
            edit,original,new=unseen_edit(row,bb,generator)
            rows.append([row[0],original,new,predict(row[3],bb),predict(edit,bb)])
    def counts(t):
        return dict(false_alerts=sum(a>=t for *_,a,b in rows),detected=sum(b>=t for *_,a,b in rows),
                    missed=sum(b<t for *_,a,b in rows))
    result=dict(**settings,test_count=len(rows),baseline=counts(float(previous)),revised=counts(cut))
    with (OUT/"wild-threshold-test.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["page","original_digit","replacement_digit","score_clean","score_edit"])
        writer.writerows(rows)
    (OUT/"wild-threshold-results.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wild")
    p.add_argument("cord_generator_training")
    a=p.parse_args()
    run(a.wild,a.cord_generator_training)
