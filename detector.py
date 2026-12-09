"""Local experiment: screen the amount field of a fixed-layout receipt."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
BOX = (163, 84, 303, 120)
SIZE = (320, 160)


def amount(rng):
    value = rng.integers(10000, 99999)
    return f"{value // 100}.{value % 100:02}"


def glyph(digit, size, dx=0, dy=0):
    tile = Image.new("L", (18, 30), 255)
    ImageDraw.Draw(tile).text((1 + dx, 2 + dy), digit, font=ImageFont.load_default(size=size), fill=22)
    return np.asarray(tile, dtype=float)


def fit_generator(rng):
    # Learn one low-dimensional Gaussian glyph generator per digit.
    bank = {}
    for digit in "0123456789":
        samples = np.stack([glyph(digit, size, dx, dy).ravel()
                            for size in (19, 21, 23) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
        mean = samples.mean(axis=0)
        _, singular, axes = np.linalg.svd(samples - mean, full_matrices=False)
        bank[digit] = (mean, singular[:6] / np.sqrt(len(samples) - 1), axes[:6])
    return bank


def render(value, page, mode, bank, rng, size):
    im = Image.new("L", SIZE, 250)
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=16)
    for xy, label in [((14, 10), "SAMPLE RECEIPT"), ((14, 43), f"Reference {page:06}"),
                      ((14, 88), "Amount (EUR)"), ((14, 135), "Portfolio test fixture")]:
        draw.text(xy, label, font=font, fill=35)
    for i, digit in enumerate(value):
        tile = glyph(digit, size)
        if mode == "generated" and digit != ".":
            mean, scale, axes = bank[digit]
            tile = np.clip(mean + (rng.normal(size=len(scale)) * scale) @ axes, 0, 255).reshape(30, 18)
        elif mode == "font_edit" and digit != ".":
            tile = glyph(digit, size + 3)
        im.paste(Image.fromarray(np.uint8(tile * (250 / 255))), (170 + 18 * i, 85))
    return im


def capture(im, noise, quality, blur):
    arr = np.asarray(im.filter(ImageFilter.GaussianBlur(blur)), dtype=float)
    out = io.BytesIO()
    Image.fromarray(np.uint8(np.clip(arr + noise, 0, 255))).save(out, "JPEG", quality=int(quality))
    out.seek(0)
    return Image.open(out).convert("L")


def features(im):
    if im.size != SIZE:
        raise ValueError("Expected an aligned 320 x 160 receipt using the sample layout.")
    a = np.asarray(im.convert("L").crop(BOX), dtype=float) / 255
    edges = np.abs(np.diff(a, axis=1))
    return np.array([(a < t).mean() for t in (.2, .4, .6, .8, .9)] +
                    [(edges > t).mean() for t in (.04, .12, .25, .45)] +
                    [edges.mean(), np.abs(np.diff(a, axis=0)).mean()])


def score(x, model):
    z = (x - model["mean"]) / model["scale"]
    return 1 / (1 + np.exp(-np.clip(z @ model["weights"] + model["bias"], -40, 40)))


def fit(x, y):
    model = dict(mean=x.mean(0), scale=x.std(0).clip(.0001), weights=np.zeros(x.shape[1]), bias=0.)
    z = (x - model["mean"]) / model["scale"]
    for _ in range(900):
        residual = score(x, model) - y
        model["weights"] -= .12 * (z.T @ residual / len(y) + .01 * model["weights"])
        model["bias"] -= .12 * residual.mean()
    return model


def metrics(clean, edited, threshold):
    tp = int((edited >= threshold).sum())
    fp = int((clean >= threshold).sum())
    delta = edited[:, None] - clean
    return dict(clean=len(clean), edited=len(edited), true_alerts=tp, false_alerts=fp,
                sensitivity=tp / len(edited), false_positive_rate=fp / len(clean),
                auc=float((delta > 0).mean() + .5 * (delta == 0).mean()))


def benchmark(out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261209)
    bank = fit_generator(rng)
    records = []
    for page in range(400):
        first, second = amount(rng), amount(rng)
        while first == second:
            second = amount(rng)
        size = int(rng.choice([19, 21, 23]))
        noise = rng.normal(0, rng.uniform(0, 4), SIZE[::-1])
        quality, blur = rng.integers(55, 96), rng.uniform(0, .8)
        row = []
        for mode in ("clean", "generated", "font_edit"):
            im = render(first if mode == "clean" else second, page, mode, bank, rng, size)
            im = capture(im, noise, quality, blur)
            row.append(features(im))
            if page == 320:
                im.save(out / f"sample-{mode}.png")
        records.append(row)
    rows = np.array(records)
    train = rows[:240, :2]
    model = fit(train.reshape(-1, train.shape[-1]), np.tile([0, 1], len(train)))
    validation = score(rows[240:320, 0], model)
    threshold = float(np.nextafter(np.sort(validation)[-5], np.inf))
    test = score(rows[320:], model)
    baseline = rows[320:, :, 3]  # Fraction of pixels below 80% brightness.
    base_threshold = float(np.nextafter(np.sort(rows[240:320, 0, 3])[-5], np.inf))
    result = {name: {method: metrics(values[:, 0], values[:, idx], cutoff)
                     for method, values, cutoff in [("logistic", test, threshold),
                                                     ("ink_density", baseline, base_threshold)]}
              for idx, name in [(1, "pca_generated_digits"), (2, "unseen_font_edit")]}
    np.savez(out / "model.npz", **model, threshold=threshold)
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("benchmark").add_argument("--out", type=Path, default=ROOT / "artifacts")
    p = sub.add_parser("inspect")
    p.add_argument("image", type=Path)
    p.add_argument("--model", type=Path, default=ROOT / "artifacts/model.npz")
    args = parser.parse_args()
    if args.command == "benchmark":
        benchmark(args.out)
    else:
        with np.load(args.model, allow_pickle=False) as model, Image.open(args.image) as im:
            value = float(score(features(im), model))
            print(json.dumps(dict(score=round(value, 4), threshold=float(model["threshold"]),
                                  review=bool(value >= model["threshold"]))))
