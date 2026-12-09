"""External paired evaluation on the SROIE test parquet (mp-02/sroie)."""
import argparse
import csv
import hashlib
import io
import json
import re

import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps

from detector import ROOT, SIZE, features, metrics, np, score


def printed(char, font):
    canvas = Image.new("L", (48, 48))
    ImageDraw.Draw(canvas).text((4, 2), char, fill=255, font=font)
    return canvas.crop(canvas.getbbox()).resize((16, 24), Image.Resampling.LANCZOS)


def learn_generator(fonts):
    """Conditional variational autoencoder trained on printed glyphs, independent of the detector."""
    torch.manual_seed(17)
    torch.set_num_threads(2)
    x = torch.tensor(np.stack([np.array(printed(str(d), f)) for d in range(10) for f in fonts])).float().flatten(1)/255
    labels = F.one_hot(torch.arange(10).repeat_interleave(len(fonts)), 10).float()
    enc = nn.Sequential(nn.Linear(394, 96), nn.ReLU(), nn.Linear(96, 8))
    dec = nn.Sequential(nn.Linear(14, 96), nn.ReLU(), nn.Linear(96, 384), nn.Sigmoid())
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=.004)
    for _ in range(550):
        mu, logvar = enc(torch.cat([x, labels], 1)).chunk(2, dim=1)
        z = mu + torch.randn_like(mu) * (logvar * .5).exp()
        pred = dec(torch.cat([z, labels], 1))
        loss = F.binary_cross_entropy(pred, x) + .002*(mu.square()+logvar.exp()-1-logvar).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dec.eval()


def replacement(value, size, original, decoder, font):
    lo, hi = np.percentile(np.asarray(original), [5, 95])
    strip = Image.new("L", (18*len(value), 24))
    for i, c in enumerate(value):
        if c.isdigit() and decoder is not None:
            label = F.one_hot(torch.tensor([int(c)]), 10).float()
            with torch.no_grad():
                tile = decoder(torch.cat([torch.randn(1, 4), label], 1)).reshape(24, 16)
            im = Image.fromarray(np.uint8(tile.numpy()*255))
        else:
            im = printed(c, font)
        if c in ".,":
            im = im.resize((4, 5))
        strip.paste(im, (18*i, 24-im.height))
    return ImageOps.colorize(strip.resize(size, Image.Resampling.LANCZOS), black=(int(hi),)*3,
                             white=(int(lo),)*3).convert("L")


def aligned_features(field):
    # Match the synthetic model's field location. Preserve aspect ratio in both arms.
    im = Image.new("L", SIZE, 250)
    scale = min(115/field.width, 22/field.height)
    field = field.resize(tuple(max(1,round(v*scale)) for v in field.size), Image.Resampling.LANCZOS)
    im.paste(field, (170, 102-field.height//2))
    return features(im)


def evaluate(path):
    fonts = [ImageFont.truetype(f, 29) for f in ("arial.ttf","arialbd.ttf","times.ttf","cour.ttf","calibri.ttf","tahoma.ttf")]
    decoder = learn_generator(fonts)
    model = np.load(ROOT/"artifacts/model.npz", allow_pickle=False)
    rows = pq.read_table(path).to_pylist()
    seen, records = set(), []
    preview = Image.new("L",(480, 8*36), 245)
    for index, row in enumerate(rows):
        totals = [(w, b) for w,b,t in zip(row["words"],row["bboxes"],row["ner_tags"]) if t == 3]
        if len(totals) != 1 or not re.fullmatch(r"[0-9]+[.][0-9]{2}", totals[0][0]):
            continue
        payload = row["image"]["bytes"]
        im = Image.open(io.BytesIO(payload)).convert("L")
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        old, box = totals[0]
        rect = tuple(round(b*im.size[i%2]/1000) for i,b in enumerate(box))
        field = im.crop(rect)
        if min(field.size)<2:
            continue
        new = old[:-1]+str((int(old[-1])+1)%10)
        scores = []
        for j,patch in enumerate([field, replacement(new, field.size, field, decoder, fonts[0]),
                                   replacement(new, field.size, field, None, fonts[0])]):
            # Materialize the counterfactual in the original scan before scoring.
            page = im.copy()
            page.paste(patch, rect[:2])
            scores.append(float(score(aligned_features(page.crop(rect)), model)))
            if len(records)<8:
                preview.paste(ImageOps.contain(patch,(145,32)),(j*160,len(records)*36))
        records.append([index,digest,old,new,*scores])
    dest = ROOT/"artifacts"
    with (dest/"real-scores.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_row","page_hash","original","replacement","clean","neural","typeset"])
        writer.writerows(records)
    clean, neural, control = np.array([r[-3:] for r in records]).T
    threshold = float(model["threshold"])
    report = dict(total_rows=len(rows), unique_eligible=len(records), threshold=threshold,
                  neural=metrics(clean,neural,threshold), typeset=metrics(clean,control,threshold))
    (dest/"real-results.json").write_text(json.dumps(report,indent=2))
    preview.save(dest/"real-crops.png")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("test_parquet")
    evaluate(parser.parse_args().test_parquet)
