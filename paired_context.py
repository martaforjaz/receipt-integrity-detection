"""Compare payment reconciliation and matching printed digits as independent additions."""
import csv, io, json, os, re, threading, zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import beta
from tesserocr import PyTessBaseAPI, PSM
from coru_fields import word_read
from context_audit import extra_regions
from frozen_fontdiff_audit import detector,read,manifest,OUT,ROOT
from loop_rescue import make_edit
from paired_glyphnet import prepare

folder=ROOT/'coru-paired-holdout'
state=threading.local()
amount=r'(?<![\d,.])\d{1,7}[.,]\d{2}(?![\d,.])'
def money(s):return Decimal(s.replace(',','.'))
def expected_payment(lines):
    fields=defaultdict(set)
    for line in lines:
        line=line.lower().translate(str.maketrans('٠١٢٣٤٥٦٧٨٩٫','0123456789.'))
        vals=re.findall(amount,line)
        if len(vals)!=1:continue
        for k,pat in [('cash',r'\bcash\b|نقد[ايى]'),('change',r'\bchange\b|الباق[يى]|المتبق[يى]'),('paid',r'\bamount paid\b|المبلغ المدفوع'),('card',r'\bvisa\b|\bmastercard\b|\bcard payment\b|\bmada\b|فيزا|بطاقة مدى')]:
            if re.search(pat,line):fields[k].add(money(vals[0]))
    candidates=set()
    if len(fields['cash'])==len(fields['change'])==1:
        candidates.add(next(iter(fields['cash']))-next(iter(fields['change'])))
    if not fields['cash'] and not fields['change']:
        for k in ('paid','card'):
            if len(fields[k])==1:candidates.update(fields[k])
    if len(candidates)==1 and min(candidates)>0:return next(iter(candidates))

def shape(im):
    a=np.asarray(im.resize((16,24),Image.Resampling.BILINEAR),float)
    lo,hi=np.percentile(a,[5,95])
    return ((hi-a)/max(10,hi-lo)).clip(0,1)

def context(row):
    if not hasattr(state,'archive'):
        state.archive=zipfile.ZipFile(ROOT/'coru-train.zip')
        state.items=PyTessBaseAPI(path=str(ROOT),lang='eng',psm=PSM.SINGLE_LINE)
        state.pay=PyTessBaseAPI(path=str(ROOT),lang='ara+eng',psm=PSM.AUTO)
    page=Image.open(io.BytesIO(state.archive.read(files[row['file']]))).convert('L')
    annotations=ann[row['file']]
    total=next(box for kind,box in annotations if kind==2)
    masked=page.copy();ImageDraw.Draw(masked).rectangle(total,fill=255)
    refs=defaultdict(list)
    for kind,box in annotations:
        if kind!=4:continue
        crop=masked.crop(box)
        if min(crop.size)<5:continue
        crop.thumbnail((1400,128))
        for value,rect in word_read(state.items,crop):
            field=crop.crop(rect)
            if min(field.size)<4:continue
            boxes=extra_regions(field,value.replace(',','.'))
            for digit,b in zip(re.sub(r'\D','',value),boxes):
                refs[digit].append(shape(field.crop(b)))
    # Keep the whole receipt width, including tender labels on the opposite side.
    part=masked.crop((0,max(0,total[1]-int(.17*page.height)),page.width,page.height))
    part.thumbnail((1300,1700))
    state.pay.SetImage(part)
    payment=expected_payment(state.pay.GetUTF8Text().splitlines())
    return refs,payment

def anomaly(im,boxes,text,refs):
    if not re.fullmatch(r'\d+[.]\d{2}',text) or len(text)-1!=len(boxes):return None
    distances=[]
    for digit,box in zip(text.replace('.',''),boxes):
        if len(refs[digit])<2:continue
        v=shape(im.crop(box))
        errors=sorted(np.mean(abs(v-ref)) for ref in refs[digit])
        distances.append(float(np.mean(errors[:2])))
    return max(distances) if distances else None

def run():
    global ann,files
    archive=zipfile.ZipFile(ROOT/'coru-train.zip')
    files={Path(n).name:n for n in archive.namelist()}
    data=json.loads((ROOT/'coru-train.json').read_bytes())
    names={r['id']:r['file_name'] for r in data['images']}
    ann=defaultdict(list)
    for a in data['annotations']:
        x,y,w,h=a['bbox']
        ann[names[a['image_id']]].append((a['category_id'],tuple(map(int,(x,y,x+w,y+h)))))
    prior=ROOT/'coru-fresh-train'
    cal=manifest(prior)[:160]
    score,cut=detector()
    editor=prepare()
    with ThreadPoolExecutor(max_workers=5) as workers, PyTessBaseAPI(path=str(ROOT),lang='eng',psm=PSM.SINGLE_WORD) as api:
        api.SetVariable('tessedit_char_whitelist','0123456789.,')
        vals=[]
        for r,(refs,_) in zip(cal,workers.map(context,cal)):
            f=Image.open(prior/(r['key']+'.png'))
            vals.append(anomaly(f,r['boxes'],read(api,f),refs) or 0.)
        threshold=float(np.nextafter(sorted(vals,reverse=True)[1],np.inf))
        print('Calibration finished',threshold,flush=True)
        rows=manifest(folder)
        assert not {r['key'] for r in rows}.intersection(r['key'] for r in manifest(prior))
        logs=[]
        for r,(refs,payment) in zip(rows,workers.map(context,rows)):
            key=r['key']; bb=r['boxes']; f=Image.open(folder/(key+'.png'))
            val=r['value'].replace(',','.'); seed=int(key[:8],16)
            idx=int(np.random.default_rng(seed).integers(len(bb)))
            e,i,src,d=make_edit((key,'',val,f),bb,editor(f,bb[idx]),seed)
            assert i==idx
            pos=[k for k,c in enumerate(val) if c.isdigit()][i]
            target=val[:pos]+str(d)+val[pos+1:]
            record=dict(page=key,expected=target,payment_reference=payment)
            for tag,im in [('original',f),('edit',e)]:
                txt=read(api,im)
                base=score(im,bb)>=cut
                ar=payment is not None and re.fullmatch(r'\d+[.]\d{2}',txt) is not None
                sh=anomaly(im,bb,txt,refs)
                record.update({tag+'_read':txt,tag+'_base':base,tag+'_payment':base or (ar and money(txt)!=payment),
                               tag+'_shape':base or (sh is not None and sh>=threshold),tag+'_pay_available':ar,tag+'_shape_available':sh is not None})
            record['confirmed']=record['original_read']==val and record['edit_read']==target
            logs.append(record)
            if len(logs)%100==0:print('Evaluated',len(logs),flush=True)
    result=dict(n=len(logs),confirmed=sum(r['confirmed'] for r in logs),shape_threshold=threshold,base_threshold=cut)
    for name in ('base','payment','shape'):
        fp=sum(r['original_'+name] for r in logs)
        result[name]=dict(missed=sum(r['confirmed'] and not r['edit_'+name] for r in logs),fp=fp,upper95=float(beta.ppf(.95,fp+1,len(logs)-fp)))
    for name in ('pay','shape'):
        result[name+'_available_confirmed']=sum(r['confirmed'] and r['edit_'+name+'_available'] for r in logs)
    with (OUT/'paired-context.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=logs[0]);w.writeheader();w.writerows(logs)
    (OUT/'paired-context.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__': run()
