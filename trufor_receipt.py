"""Frozen local TruFor scoring for an RGB context crop around a receipt total."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent


class ReceiptTruFor:
    def __init__(self, upstream, weights, device):
        source = Path(upstream).resolve() / "test_docker" / "src"
        sys.path.insert(0, str(source))
        from config import _C
        from models.cmx.builder_np_conf import myEncoderDecoder

        config = _C.clone()
        config.merge_from_file(str(source / "trufor.yaml"))
        self.model = myEncoderDecoder(cfg=config)
        numpy_metadata = [
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.dtype, type(np.dtype("float32")), type(np.dtype("float64")),
        ]
        with torch.serialization.safe_globals(numpy_metadata):
            state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["state_dict"])
        self.device = device
        self.model.to(device).eval()
        self.thresholds = json.loads((ROOT / "artifacts/trufor-thresholds.json").read_text())

    @torch.inference_mode()
    def heatmap(self, image):
        rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
        logits = self.model(rgb[None].to(self.device).float() / 256.)[0]
        return logits.softmax(1)[0, 1].cpu().numpy()

    def score(self, image, field, boxes):
        l, t, r, b = field
        if not (0 <= l < r <= image.width and 0 <= t < b <= image.height):
            raise ValueError("Total field is outside the context image")
        if not boxes or any(not (l <= x < X <= r and t <= y < Y <= b)
                            for x, y, X, Y in boxes):
            raise ValueError("Supply nonempty digit boxes inside the total field")

        heat = self.heatmap(image)
        levels = [np.quantile(heat[y:Y, x:X], .8) for x, y, X, Y in boxes]
        native = float(max(levels) - np.median(levels))
        narrow = [i for i, (x, y, X, Y) in enumerate(boxes) if X-x < 20 or Y-y < 32]
        zoom = 0.
        if narrow:
            left, top = max(0, l-48), max(0, t-48)
            crop = image.crop((left, top, min(image.width, r+48), min(image.height, b+48)))
            large = self.heatmap(crop.resize((2*crop.width, 2*crop.height), Image.Resampling.BICUBIC))
            levels = [np.quantile(large[2*(y-top):2*(Y-top), 2*(x-left):2*(X-left)], .8)
                      for x, y, X, Y in boxes]
            zoom = float(max(0, max(levels[i] for i in narrow) - np.median(levels)))
        native_alert = native >= self.thresholds["native"]
        return dict(native=native, zoom=zoom, native_alert=native_alert,
                    review=native_alert or zoom >= self.thresholds["zoom"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    geometry = json.loads(args.geometry.read_text())
    detector = ReceiptTruFor(args.upstream, args.weights, args.device)
    with Image.open(args.image) as image:
        print(json.dumps(detector.score(image, geometry["field"], geometry["digits"])))


if __name__ == "__main__":
    main()
