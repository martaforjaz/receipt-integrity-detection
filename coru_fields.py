"""Extract one confidently transcribed total from each eligible CORU test photo.

Inputs: abdoelsayed/CORU, revision b032b74f26346da8c4c090d37079b51adbadcb6d,
Receipt/test.zip and Receipt/test.json under tmp as coru-test.zip and coru-test.json.
Category 2 is 'total' in Receipt/labels.txt. Tesseract reads the annotated field.
"""
import csv
import io
import json
import re
import sys
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.fft import dctn
from tesserocr import PyTessBaseAPI, PSM, RIL
from context_audit import digest, extra_regions


def word_read(api, im):
    api.SetImage(im)
    api.Recognize()
    it=api.GetIterator()
    found=[]
    if it:
        while True:
            try:
                word=(it.GetUTF8Text(RIL.WORD) or "").strip()
                if re.fullmatch(r"[0-9]{1,7}[.,][0-9]{2}",word) and it.Confidence(RIL.WORD)>=80:
                    found.append((word,it.BoundingBox(RIL.WORD)))
            except RuntimeError:
                pass
            if not it.Next(RIL.WORD):
                break
    return found


def page_fingerprint(image):
    """Low-frequency fingerprint used to exclude near-identical photos."""
    small=np.asarray(image.resize((32,32),Image.Resampling.LANCZOS),float)
    coefficients=dctn(small,norm="ortho")[:8,:8].ravel()[1:]
    return int.from_bytes(np.packbits(coefficients>np.median(coefficients)).tobytes(),"big")


def main(split="test",fresh=False,paired_holdout=False):
    root=Path("tmp")
    dest=root/("coru-fresh-"+split if fresh else ("coru-fields" if split=="test" else "coru-"+split+"-fields"))
    if paired_holdout:
        assert split=="train" and fresh
        dest=root/"coru-paired-holdout"
    dest.mkdir(exist_ok=True)
    seen=set()
    used_files=set()
    independent_train_partition=split=="train" and fresh
    previous_prints=set()
    previous_sets=["coru-fields"] if split!="test" else []
    if fresh:
        previous_sets=["coru-fields","coru-val-fields"] + (["coru-fresh-test"] if split=="val" else [])
    if independent_train_partition:
        previous_sets=["coru-fields","coru-val-fields","coru-fresh-test","coru-fresh-val"]
        if paired_holdout:
            previous_sets.append("coru-fresh-train")
    for name in previous_sets:
        previous=root/name
        for row in json.loads((previous/"manifest.json").read_bytes()):
            seen.add(row["key"])
            seen.add(digest(Image.open(previous/(row["key"]+".png")).tobytes()))
            used_files.add(row["file"])
    if independent_train_partition:
        for old_split in (("test","val","train") if paired_holdout else ("test","val")):
            with zipfile.ZipFile(root/f"coru-{old_split}.zip") as old_archive:
                for member in old_archive.namelist():
                    if Path(member).name in used_files:
                        im=Image.open(io.BytesIO(old_archive.read(member))).convert("L")
                        previous_prints.add(page_fingerprint(im))
    for path in root.glob("*.parquet"):
        for batch in pq.ParquetFile(path).iter_batches(columns=["image"],batch_size=8):
            for row in batch.to_pylist():
                im=Image.open(io.BytesIO(row["image"]["bytes"])).convert("L")
                seen.add(digest(im.tobytes()))
                if independent_train_partition:
                    previous_prints.add(page_fingerprint(im))
    with tarfile.open(root/"wildreceipt.tar") as tar:
        for member in tar:
            if member.name.lower().endswith((".jpg",".png",".jpeg")):
                im=Image.open(tar.extractfile(member)).convert("L")
                seen.add(digest(im.tobytes()))
                if independent_train_partition:
                    previous_prints.add(page_fingerprint(im))
    data=json.loads((root/f"coru-{split}.json").read_bytes())
    totals=defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"]==2:
            totals[a["image_id"]].append(a["bbox"])
    items=[]
    with zipfile.ZipFile(root/f"coru-{split}.zip") as z, PyTessBaseAPI(path=str(root),lang="eng",psm=PSM.SINGLE_LINE) as api:
        names={Path(n).name:n for n in z.namelist() if n.lower().endswith((".jpg",".jpeg",".png"))}
        for r in sorted(data["images"],key=lambda r:digest(r["file_name"].encode())):
            if r["file_name"] in used_files or r["file_name"] not in names or len(totals[r["id"]])!=1:
                continue
            page=Image.open(io.BytesIO(z.read(names[r["file_name"]]))).convert("L")
            if page.size!=(r["width"],r["height"]):
                continue
            key=digest(page.tobytes())
            if key in seen:
                continue
            seen.add(key)
            if independent_train_partition:
                fingerprint=page_fingerprint(page)
                if any((fingerprint^p).bit_count()<=5 for p in previous_prints):
                    continue
            x,y,w,h=totals[r["id"]][0]
            region=page.crop((int(x),int(y),int(x+w),int(y+h)))
            if min(region.size)<6:
                continue
            region.thumbnail((1200,160))
            found=word_read(api,region)
            if fresh and not found and region.height>=12:
                region=region.resize((region.width*2,region.height*2),Image.Resampling.LANCZOS)
                found=word_read(api,region)
            if len(found)!=1:
                continue
            value,rect=found[0]
            field=region.crop(rect)
            bbox=extra_regions(field,value.replace(",","."))
            if fresh and not bbox:
                from context_confirm import fitted_regions
                bbox=fitted_regions(field,value.replace(",","."))
            crop=digest(field.tobytes())
            if not bbox or crop in seen:
                continue
            seen.add(crop)
            if independent_train_partition:
                previous_prints.add(fingerprint)
            field.save(dest/(key+".png"))
            items.append(dict(key=key,file=r["file_name"],value=value,boxes=np.asarray(bbox).tolist()))
            if independent_train_partition and len(items)%100==0:
                print(f"Selected {len(items)} unique receipts",flush=True)
            if len(items)>=(520 if paired_holdout else (800 if independent_train_partition else 650)):
                break
    (dest/"manifest.json").write_text(json.dumps(items))
    print("Eligible originals:",len(items),flush=True)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "test","--fresh" in sys.argv)
