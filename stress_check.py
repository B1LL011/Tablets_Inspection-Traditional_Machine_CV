"""Create reproducible photometric/scale/rotation checks from labelled images.

Transformed development photographs are not independent unseen test images.
"""
import argparse
import copy
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from inspect_tablets import inspect, read_image, write_image, save_report
from evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("examples/sample_labels.json"))
    parser.add_argument("--output", type=Path, default=Path("examples/stress"))
    parser.add_argument("--results", type=Path, default=Path("results/stress"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, entry in enumerate(json.loads(args.labels.read_text(encoding="utf-8-sig"))["images"]):
        image = read_image(args.labels.parent/entry["file"])
        h, w = image.shape[:2]
        _, xx = np.mgrid[:h, :w]
        rng = np.random.default_rng(12+index)
        variants = {
            "dim": np.uint8(image*.65),
            "gradient": np.uint8(np.clip(image*(.75+.35*xx[..., None]/w), 0, 255)),
            "color_cast": np.uint8(np.clip(image*np.array([.9, 1., 1.06]), 0, 255)),
            "noise": np.uint8(np.clip(image.astype(float)+rng.normal(0, 3, image.shape), 0, 255)),
            "rotate90": cv.rotate(image, cv.ROTATE_90_CLOCKWISE),
            "half_size": cv.resize(image, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA),
            "large": cv.resize(image, None, fx=1.8, fy=1.8),
        }
        for name, variant in variants.items():
            objects = copy.deepcopy(entry["objects"])
            for obj in objects:
                x, y, bw, bh = obj["bbox_xywh"]
                if name == "rotate90":
                    obj["bbox_xywh"] = [h-y-bh, x, bh, bw]
                elif name in ("half_size", "large"):
                    ratio = .5 if name == "half_size" else 1.8
                    obj["bbox_xywh"] = [round(v*ratio) for v in (x, y, bw, bh)]
            filename = f"{index+1}_{Path(entry['file']).stem}_{name}.png"
            path = args.output/filename
            write_image(path, variant)
            entries.append({"file": filename, "objects": objects})
            report, annotated, debug = inspect(variant)
            save_report(args.results/Path(filename).stem, path, report, annotated, debug)
    labels = args.output/"labels.json"
    labels.write_text(json.dumps({"images": entries}, indent=2), encoding="utf-8")
    metrics = evaluate(labels)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results/"evaluation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("localization", "defect_micro")}, indent=2))


if __name__ == "__main__":
    main()
