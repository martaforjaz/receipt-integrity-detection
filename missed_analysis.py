import csv
import json
import tarfile
import sys
import numpy as np
from pathlib import Path
from wild_threshold import iter_amounts
from transfer_digit import OUT, independent_generator, receipts, unseen_edit


def replay(archive, cord):
    seen=set()
    generator=independent_generator(list(receipts(cord,seen)))
    with tarfile.open(archive) as t:
        cal=list(iter_amounts(t,"train",seen))
        test=list(iter_amounts(t,"test",seen))
    with (OUT/"wild-threshold-test.csv").open() as f:
        records={r["page"]:r for r in csv.DictReader(f)}
    threshold=json.loads((OUT/"wild-threshold.json").read_text())["threshold"]
    groups=[[],[]]
    examples=[]
    for row,bb in test:
        edit,old,new=unseen_edit(row,bb,generator)
        idx=int(np.random.default_rng(int(row[0][:16],16)).integers(len(bb)))
        r=records[row[0]]
        assert (old,new)==(r["original_digit"],r["replacement_digit"])
        missed=float(r["score_edit"])<threshold
        b=bb[idx]
        patch=np.array(edit.crop(b),dtype=float)
        areas=[(s[2]-s[0])*(s[3]-s[1]) for s in bb]
        groups[int(missed)].append([patch.size,patch.std(),np.abs(np.diff(patch,axis=0)).mean(),areas[idx]/np.median(areas)])
        examples.append((row,bb,edit,idx,missed))
    summary={k:dict(n=len(g),median_area_px=v[0],median_contrast_sd=v[1],median_vertical_gradient=v[2],median_relative_area=v[3])
             for k,g in zip(("detected","missed"),groups) for v in [np.median(g,axis=0)]}
    assert summary["missed"]["n"]==84
    return generator,cal,examples,seen,summary


if __name__=="__main__":
    print(json.dumps(replay(*sys.argv[1:])[4],indent=2))
