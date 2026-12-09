"""External inference-only benchmark for boundary-texture.joblib.

Run coru_fields.py train --fresh first, then this script from Jobs. In addition
to the detector's usual dependencies, use the pinned FontDiffuser checkout
7b28ce9c3b357f4fb23296622f458cf169803539 in tmp/fontdiffuser and the three
ckpt/*.pth files from the authors' space yeungchenwa/FontDiffuser-Gradio at
7bd89f3932f30e0b0062b4ba852a4270a20fd0e4. --pilot uses historical pages only.

The primary confirmation criterion is an exact Tesseract transcription of both
the original total and the intended one-digit edit. Every original enters the
false-positive denominator. One in four receipts also gets a same-digit redraw
as a diagnostic control. No edits are retried. The score never uses the original
amount, target digit, OCR readback or clean/edited pair.

For the secondary readback, use --independent-ocr, followed by --summarize-ocr.
Use en_PP-OCRv4_rec_infer.onnx from xberg-io/paddleocr-onnx-models revision
6e99a2d1f1f386331fd2dc58b14214588bd973cc and ppocr/utils/en_dict.txt from
PaddlePaddle/PaddleOCR release/2.7. Local paths are in second_reader().
"""
import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.stats import beta
from tesserocr import PSM, PyTessBaseAPI

from boundary_texture import CANDIDATE, boundary_features
from context_audit import digest
from native_texture import MODEL, OUT, ROOT, baseline, revised

SOURCE = ROOT / "fontdiffuser"
COHORT = ROOT / "coru-fresh-train"
HISTORY = ("coru-fields", "coru-val-fields", "coru-fresh-test", "coru-fresh-val")
STEM = "frozen-fontdiff"
COMPONENTS = [OUT / name for name in ("transfer-digit.joblib", "loop-rescue.joblib", "profile-transfer.joblib")]
COMPONENTS += [MODEL, CANDIDATE]
FONT_PATH = Path("C:/Windows/Fonts/arial.ttf")
BATCH_SIZE = 8


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(folder):
    return json.loads((folder / "manifest.json").read_bytes())


def centered(glyph):
    target = Image.new("L", (96, 96), 255)
    factor = 72 / max(glyph.size)
    glyph = glyph.resize(tuple(max(1, round(n*factor)) for n in glyph.size), Image.Resampling.LANCZOS)
    target.paste(glyph, ((96-glyph.width)//2, (96-glyph.height)//2))
    return target


class FontGenerator:
    def __init__(self):
        sys.path.insert(0, str(SOURCE.resolve()))
        from configs.fontdiffuser import get_parser
        from src import (FontDiffuserDPMPipeline, FontDiffuserModelDPM, build_content_encoder,
                         build_ddpm_scheduler, build_style_encoder, build_unet)
        args = get_parser().parse_args([])
        args.style_image_size = args.content_image_size = (96, 96)
        networks = {}
        for name, build in [("unet", build_unet), ("content_encoder", build_content_encoder),
                            ("style_encoder", build_style_encoder)]:
            net = build(args)
            state = torch.load(SOURCE/"ckpt"/(name+".pth"), weights_only=True, map_location="cpu")
            net.load_state_dict(state, strict=True)
            networks[name] = net
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        net = FontDiffuserModelDPM(**networks).to(self.device).eval()
        self.pipe = FontDiffuserDPMPipeline(net, build_ddpm_scheduler(args), guidance_scale=7.5)
        self.templates = {}
        font = ImageFont.truetype(str(FONT_PATH), 80)
        for digit in "0123456789":
            im = Image.new("L", (128,128), 255)
            ImageDraw.Draw(im).text((8,4), digit, font=font, fill=0)
            self.templates[digit] = centered(im.crop(ImageOps.invert(im).getbbox()))

    @torch.inference_mode()
    def render(self, cases, control, seed):
        def batch(tiles):
            arr = np.stack([np.asarray(tile.convert("RGB")) for tile in tiles])
            return torch.from_numpy(arr).to(self.device).permute(0,3,1,2).float()/127.5-1

        labels = [case.before if control else case.after for case in cases]
        content = batch([self.templates[digit] for digit in labels])
        styles = []
        for case in cases:
            a = np.asarray(case.field.crop(case.box), float)
            low, high = np.percentile(a, [2,98])
            styles.append(centered(Image.fromarray(np.uint8(255*np.clip((a-low)/max(1,high-low),0,1)))))
        with torch.autocast(device_type=self.device, dtype=torch.bfloat16, enabled=self.device=="cuda"):
            return self.pipe.generate(
                content_images=content, style_images=batch(styles), batch_size=len(cases), order=2,
                num_inference_step=20, content_encoder_downsample_size=3,
                generator=torch.Generator().manual_seed(seed))


@dataclass
class Case:
    key: str
    file: str
    value: str
    expected: str
    before: str
    after: str
    field: Image.Image
    boxes: list
    box: tuple

    @classmethod
    def from_row(cls,folder,row):
        key, value, boxes = row["key"], row["value"].replace(",","."), row["boxes"]
        positions = [k for k,c in enumerate(value) if c.isdigit()]
        assert len(positions)==len(boxes)
        seed = int(digest(("fontdiffuser-holdout-v1/"+key).encode())[:16],16)
        rng = np.random.default_rng(seed)
        idx = int(rng.integers(len(boxes)))
        pos = positions[idx]
        after = str((int(value[pos])+int(rng.integers(1,10)))%10)
        expected = value[:pos]+after+value[pos+1:]
        field = Image.open(folder/(key+".png")).convert("L")
        return cls(key,row["file"],value,expected,value[pos],after,field,boxes,tuple(boxes[idx]))

    def with_glyph(self, generated):
        a = np.asarray(generated.convert("L"),float)
        lo,hi = np.percentile(a,[2,98])
        ys,xs = np.where(a<(lo+hi)/2)
        if not len(ys):
            raise ValueError(f"Empty generated glyph for {self.key}")
        ink = np.clip((hi-a)/max(1,hi-lo),0,1)
        black,white = np.percentile(np.asarray(self.field),[5,95])
        tile = Image.fromarray(np.uint8(white-(white-black)*ink))
        tile = tile.crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
        x,y,r,b = self.box
        tile = tile.resize((r-x,b-y),Image.Resampling.LANCZOS)
        result = self.field.copy()
        result.paste(tile,(x,y))
        diff = np.asarray(result)!=np.asarray(self.field)
        assert diff.any() and diff.sum()==diff[y:b,x:r].sum()
        return result


def read(api, im):
    pad = ImageOps.expand(im, 3, fill=int(np.percentile(np.asarray(im),90)))
    api.SetImage(pad.resize((pad.width*2,pad.height*2),Image.Resampling.LANCZOS))
    return api.GetUTF8Text().strip().replace(",",".")


def second_reader():
    """Run the public English PP-OCRv4 CTC recognizer on the tight total crop."""
    import cv2
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.log_severity_level=3
    options.intra_op_num_threads=2
    directory=ROOT/"coru-ocr"
    session=ort.InferenceSession(str(directory/"en-ppocrv4.onnx"),options,providers=["CPUExecutionProvider"])
    chars=[""]+(directory/"en-ppocrv4-dict.txt").read_text(encoding="utf-8").splitlines()+[" "]
    assert len(chars)==session.get_outputs()[0].shape[-1]
    def recognize(im):
        width=int(np.ceil(48*im.width/im.height))
        rgb=np.asarray(im.convert("RGB"))
        norm=cv2.resize(rgb,(width,48)).transpose(2,0,1).astype("float32")/127.5-1.
        arr=np.zeros((1,3,48,max(320,width)),dtype="float32")
        arr[0,:,:,:width]=norm
        output=session.run(None,{session.get_inputs()[0].name:arr})[0]
        tokens=output[0].argmax(-1)
        return "".join(chars[c] for i,c in enumerate(tokens) if c and (i==0 or c!=tokens[i-1])).strip().replace(",",".")
    return recognize


def crosscheck():
    """Independent readback; no model decisions enter this secondary check."""
    torch.set_num_threads(2)
    recognize=second_reader()
    editor=FontGenerator()
    rows=manifest(COHORT)
    logs=[]
    with PyTessBaseAPI(path=str(ROOT),lang="eng",psm=PSM.SINGLE_WORD) as api:
        api.SetVariable("tessedit_char_whitelist","0123456789.,")
        for k in range(0,len(rows),BATCH_SIZE):
            cases=[Case.from_row(COHORT,r) for r in rows[k:k+BATCH_SIZE]]
            generated=editor.render(cases,False,875200+k)
            for case,patch in zip(cases,generated,strict=True):
                edit=case.with_glyph(patch)
                logs.append(dict(page=case.key,source_readback=read(api,case.field),edit_readback=read(api,edit),
                                 paddle_original=recognize(case.field),paddle_edit=recognize(edit)))
            if len(logs)%160==0:
                print(f"Transcribed {len(logs)} pairs with the second reader",flush=True)
    with (OUT/(STEM+"-ocr.csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=logs[0].keys())
        w.writeheader()
        w.writerows(logs)


def summarize_crosscheck():
    result_path=OUT/(STEM+".json")
    result=json.loads(result_path.read_bytes())
    primary={r["page"]:r for r in csv.DictReader((OUT/(STEM+".csv")).open())}
    second=list(csv.DictReader((OUT/(STEM+"-ocr.csv")).open()))
    assert len({r["page"] for r in second})==len(second)==len(primary)
    agreements=[]
    paddle_confirmed=[]
    reproduced=0
    for other in second:
        p=primary[other["page"]]
        if (p["original_ocr"],p["edited_ocr"])!=(other["source_readback"],other["edit_readback"]):
            continue
        reproduced+=1
        if (p["original"],p["intended"])==(other["paddle_original"],other["paddle_edit"]):
            paddle_confirmed.append(p)
            if p["confirmed"]=="True":
                agreements.append(p)
    result["second_reader"]=dict(name="en_PP-OCRv4",reproduced=reproduced,
        model_sha256=sha(ROOT/"coru-ocr/en-ppocrv4.onnx"),
        dictionary_sha256=sha(ROOT/"coru-ocr/en-ppocrv4-dict.txt"),
        independently_confirmed=len(paddle_confirmed),
        missed_on_independently_confirmed=sum(float(r["edit_score"])<result["threshold"] for r in paddle_confirmed),
        confirmed_by_both=len(agreements),
        missed_on_both=sum(float(r["edit_score"])<result["threshold"] for r in agreements))
    result_path.write_text(json.dumps(result,indent=2))
    print(result["second_reader"])


def detector():
    old,_ = baseline()
    native = joblib.load(MODEL)
    boundary = joblib.load(CANDIDATE)
    cut = boundary["threshold"]
    assert cut == json.loads((OUT/"boundary-texture.json").read_bytes())["threshold"]
    w = boundary["previous_weight"]
    def score(im, boxes):
        a = revised(old(im,boxes),native["model"],im,boxes)
        b = boundary["model"].predict_proba(boundary_features(im,boxes))[:,1].max()
        return float(w*a+(1-w)*b)
    return score,cut


def check_previous_scores(score):
    old = {r["page"]:r for r in csv.DictReader((OUT/"boundary-texture.csv").open())}
    checked = 0
    for name in HISTORY[-2:]:
        folder=ROOT/name
        for r in manifest(folder):
            if checked<12 and r["key"] in old:
                f = Image.open(folder/(r["key"]+".png"))
                assert abs(score(f,r["boxes"])-float(old[r["key"]]["revised_clean"]))<1e-10
                checked += 1
    assert checked==12


def summarize(logs,cut):
    n=len(logs)
    confirmed=[r for r in logs if r["confirmed"]]
    m=len(confirmed)
    missed=sum(r["edit_score"]<cut for r in confirmed)
    fp=sum(r["original_score"]>=cut for r in logs)
    control=[r for r in logs if r["control_score"] is not None]
    same=[r for r in control if r["control_confirmed"]]
    return dict(
        originals=n,confirmed=m,missed=missed,detected=m-missed,false_positives=fp,
        false_positive_upper95=1. if fp==n else float(beta.ppf(.95,fp+1,n-fp)),
        missed_ci95=[0. if missed==0 else float(beta.ppf(.025,missed,m-missed+1)),
                     1. if missed==m else float(beta.ppf(.975,missed+1,m-missed))],
        all_attempts_below_cut=sum(r["edit_score"]<cut for r in logs),
        same_digit_attempts=len(control),same_digit_confirmed=len(same),
        same_digit_alerts=sum(r["control_score"]>=cut for r in same))


def run(pilot):
    folder=ROOT/"coru-fields" if pilot else COHORT
    rows=manifest(folder)[:48] if pilot else manifest(folder)
    net=FontGenerator()
    if not pilot:
        assert len(rows)==800
        historical=[r for name in HISTORY for r in manifest(ROOT/name)]
        keys={r["key"] for r in rows}
        assert len(keys)==len(rows) and not keys.intersection(r["key"] for r in historical)
        assert not {r["file"] for r in rows}.intersection(r["file"] for r in historical)
        hashes={p.name:sha(p) for p in COMPONENTS}
        score,cut=detector()
        check_previous_scores(score)
    logs=[]
    with PyTessBaseAPI(path=str(ROOT), lang="eng", psm=PSM.SINGLE_WORD) as api:
        api.SetVariable("tessedit_char_whitelist","0123456789.,")
        for start in range(0,len(rows),BATCH_SIZE):
            cases=[Case.from_row(folder,r) for r in rows[start:start+BATCH_SIZE]]
            seed=875200+start
            replacements=net.render(cases,False,seed)
            controls={} if pilot else dict(zip(range(0,len(cases),4),net.render(cases[::4],True,seed)))
            for j,(case,patch) in enumerate(zip(cases,replacements,strict=True)):
                edited=case.with_glyph(patch)
                clean_text,edited_text=read(api,case.field),read(api,edited)
                ok=clean_text==case.value and edited_text==case.expected
                if pilot:
                    logs.append(ok)
                    continue
                control_score=control_text=control_ok=None
                if j in controls:
                    same=case.with_glyph(controls[j])
                    control_text=read(api,same)
                    control_ok=clean_text==case.value and control_text==case.value
                    control_score=score(same,case.boxes)
                x,y,r,b=case.box
                source=np.asarray(case.field.crop(case.box),float)
                logs.append(dict(page=case.key,file=case.file,original=case.value,intended=case.expected,
                    from_digit=case.before,to_digit=case.after,original_ocr=clean_text,edited_ocr=edited_text,
                    confirmed=ok,original_score=score(case.field,case.boxes),edit_score=score(edited,case.boxes),
                    control_score=control_score,control_ocr=control_text,control_confirmed=control_ok,
                    width=r-x,height=b-y,contrast=float(np.ptp(source))))
            if (start+BATCH_SIZE)%80==0:
                print(f"Evaluated {len(logs)} unique receipts",flush=True)
    if pilot:
        print(f"Historical pilot: {sum(logs)}/{len(logs)} OCR-confirmed",flush=True)
        return
    assert hashes=={p.name:sha(p) for p in COMPONENTS}
    result=summarize(logs,cut)
    result.update(threshold=cut,model_sha256=hashes,manifest_sha256=sha(folder/"manifest.json"),
                  generator="FontDiffuser",generator_code_revision="7b28ce9c3b357f4fb23296622f458cf169803539",
                  generator_weight_revision="7bd89f3932f30e0b0062b4ba852a4270a20fd0e4",
                  generator_sha256={p.name:sha(p) for p in sorted((SOURCE/"ckpt").glob("*.pth"))},
                  source="abdoelsayed/CORU Receipt/train",source_revision="b032b74f26346da8c4c090d37079b51adbadcb6d",
                  batch_size=BATCH_SIZE,num_inference_steps=20,content_font_sha256=sha(FONT_PATH),
                  checksum_replayed_originals=12)
    with (OUT/(STEM+".csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=logs[0].keys())
        writer.writeheader()
        writer.writerows(logs)
    (OUT/(STEM+".json")).write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--pilot",action="store_true")
    modes.add_argument("--independent-ocr",action="store_true")
    modes.add_argument("--summarize-ocr",action="store_true")
    args=parser.parse_args()
    if args.independent_ocr:
        crosscheck()
    elif args.summarize_ocr:
        summarize_crosscheck()
    else:
        run(args.pilot)
