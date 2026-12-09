"""Compare frozen native and two-view decisions on paired receipt context images."""
import argparse
import json
from pathlib import Path

from PIL import Image

from trufor_receipt import ReceiptTruFor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    detector = ReceiptTruFor(args.upstream, args.weights, args.device)
    rows = json.loads(args.manifest.read_text())
    originals = confirmed = 0
    methods = {key: {"missed": 0, "false_positives": 0} for key in ("native_alert", "review")}
    for row in rows:
        if not isinstance(row["confirmed"], bool):
            raise ValueError("confirmed must be a JSON boolean")
        decisions = []
        for label in ("original", "edited"):
            with Image.open(args.manifest.parent / row[label]) as image:
                decisions.append(detector.score(image, row["field"], row["digits"]))
        originals += 1
        confirmed += row["confirmed"]
        for key, counts in methods.items():
            counts["false_positives"] += int(decisions[0][key])
            counts["missed"] += int(row["confirmed"] and not decisions[1][key])
    print(json.dumps(dict(originals=originals, confirmed=confirmed, methods=methods), indent=2))


if __name__ == "__main__":
    main()
