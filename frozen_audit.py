"""Prospective single-digit audit, using the three existing detector artifacts as read-only inputs."""
import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from PIL import Image, ImageOps, ImageDraw
from scipy.stats import beta
from profile_transfer import OUT, profiles, features, representation, make_edit, extra_regions, receipts


def digest(data):
    return hashlib.sha256(data).hexdigest()


class DigitRows(nn.Module):
    """Class-conditional autoregressive likelihood over successive glyph rows."""
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(28,96,batch_first=True)
        self.head=nn.Linear(96,32)

    def forward(self,prev,c,y,h=None):
        x=torch.cat((prev,c.expand(-1,prev.size(1),-1),y),dim=2)
        z,h=self.gru(x,h)
        m,s=self.head(z).chunk(2,-1)
        return m.sigmoid(),.025+.25*s.sigmoid(),h


def generator(development):
    torch.manual_seed(320)
    torch.set_num_threads(2)
    tiles,labels=[],[]
    for row,bb in development:
        for d,b in zip(row[2].replace(".",""),bb,strict=True):
            a=np.asarray(row[3].crop(b).resize((16,24),Image.Resampling.LANCZOS),dtype=float)
            tiles.append((a.max()-a)/max(1,np.ptp(a)))
            labels.append(int(d))
    data=torch.tensor(np.array(tiles),dtype=torch.float32)
    classes=torch.eye(10)[labels].unsqueeze(1)
    phase=torch.linspace(0,np.pi,24)
    pos=torch.stack([phase.sin(),phase.cos()],1)[None,:,:]
    net=DigitRows()
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for _ in range(600):
        ix=torch.randint(len(data),(40,))
        batch=data[ix]
        prev=torch.cat([torch.zeros_like(batch[:,:1]),batch[:,:-1]],dim=1)
        m,s,_=net(prev,classes[ix],pos.expand(len(ix),-1,-1))
        loss=(s.log()+.5*((batch-m)/s).square()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    @torch.no_grad()
    def draw(d,seed):
        torch.manual_seed(seed)
        last=torch.zeros(1,1,16)
        h=None
        rows=[]
        for i in range(24):
            mu,sd,h=net(last,torch.eye(10)[d].view(1,1,10),pos[:,i:i+1],h)
            last=(mu+.75*sd*torch.randn_like(mu)).clamp(0,1)
            rows.append(last.flatten().numpy())
        return np.stack(rows)
    return draw


def run(archive_path,all_parquets):
    models=[OUT/n for n in ("transfer-digit.joblib","loop-rescue.joblib","profile-transfer.joblib")]
    hashes=[digest(p.read_bytes()) for p in models]
    base=joblib.load(models[0])[0]
    rescue=joblib.load(models[1])["rescue"]
    bundle=joblib.load(models[2])
    cutoff=bundle["cutoff"]
    assert cutoff==json.loads((OUT/"profile-transfer.json").read_text())["cutoff"]
    def score(f,bb):
        a=base.predict_proba(representation(f,bb))[:,1]
        b=rescue.predict_proba(features(f,bb))[:,1]
        c=bundle["profiles"].predict_proba(profiles(f,bb))[:,1]
        return float((.4*np.maximum(a,.45*a+.55*b)+.6*c).max())
    gen=generator(list(receipts(next(p for p in all_parquets if "train-00000-of-00004" in str(p)),set())))
    excluded=set()
    # Blacklist all CORD/SROIE scans, including development and unscored pages.
    for p in all_parquets:
        for batch in pq.ParquetFile(p).iter_batches(columns=["image"],batch_size=8):
            for r in batch.to_pylist():
                im=Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
                excluded.add(digest(im.tobytes()))
    with tarfile.open(archive_path) as ar:
        entries=[]
        for split in ("train","test"):
            for line in ar.extractfile(f"wildreceipt/{split}.txt"):
                row=json.loads(line)
                totals=[a for a in row["annotations"] if a["label"]==23]
                if not totals:
                    continue
                blob=ar.extractfile("wildreceipt/"+row["file_name"]).read()
                page=Image.open(io.BytesIO(blob)).convert("L")
                key=digest(page.tobytes())
                # All earlier WildReceipt readers required this exact amount format.
                if any(re.fullmatch(r"\$?[0-9]+[.,][0-9]{2}",a["text"]) for a in totals):
                    excluded.add(key)
                else:
                    entries.append((key,row["file_name"],totals))
        logs=[]
        preview=Image.new("L",(360,12*38),255)
        for key,name,totals in entries:
            if key in excluded:
                continue
            page=Image.open(io.BytesIO(ar.extractfile("wildreceipt/"+name).read())).convert("L")
            for a in totals:
                value=a["text"].strip()
                if not re.fullmatch(r"[^0-9]{0,5}[0-9][0-9.,: ]*[0-9][^0-9]{0,2}",value):
                    continue
                text=re.sub("[^0-9]",".",value.replace(" ",""))
                q=np.array(a["box"]).reshape(-1,2)
                rect=tuple(np.rint(np.r_[q.min(0),q.max(0)]).astype(int))
                field=page.crop(rect)
                if min(field.size)<4:
                    continue
                bb=extra_regions(field,text)
                cropkey=digest(field.tobytes())
                if len(bb)<3 or cropkey in excluded:
                    continue
                excluded.update([cropkey,key])
                edit,i,src,dst=make_edit((key,"",text,field),bb,gen,int(key[:8],16))
                if len(logs)<12:
                    y=len(logs)*38
                    for x,im in [(0,field),(145,edit)]:
                        preview.paste(ImageOps.contain(im,(140,36)),(x,y))
                    ImageDraw.Draw(preview).text((290,y+4),f"{src} > {dst}",fill=0)
                logs.append([key,src,dst,score(field,bb),score(edit,bb)])
                break
    assert hashes==[digest(p.read_bytes()) for p in models]
    assert logs
    n=len(logs)
    fp=sum(r[3]>=cutoff for r in logs)
    miss=sum(r[4]<cutoff for r in logs)
    upper=float(beta.ppf(.95,fp+1,n-fp)) if fp<n else 1.
    result=dict(test=n,missed=miss,detected=n-miss,false_alerts=fp,cutoff=cutoff,
                fpr_upper_95_one_sided=upper,model_sha256=dict(zip([p.name for p in models],hashes)))
    (OUT/"frozen-audit.json").write_text(json.dumps(result,indent=2))
    preview.save(OUT/"frozen-audit-preview.png")
    with (OUT/"frozen-audit.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["page","old_digit","intended_digit","score_clean","score_edit"])
        w.writerows(logs)
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive")
    p.add_argument("parquets",nargs="+")
    args=p.parse_args()
    run(args.archive,args.parquets)
