"""Evaluate object localization and multi-label defects against manual boxes.

Label format: {"images": [{"file": "image.png", "objects": [
    {"bbox_xywh": [x, y, width, height], "defects": ["Crack"]}]}]}
Image filenames are relative to the label file. An empty defects list means
a labelled normal object. Label every visible object to measure false alarms.
"""
import argparse
import json
from pathlib import Path
from inspect_tablets import Config, DEFECT_COLORS, inspect, read_image, overlap


def box_iou(a, b):
    intersection = overlap(a, b)
    return intersection/max(1, a[2]*a[3]+b[2]*b[3]-intersection)


def scores(tp, fp, fn):
    # None means the denominator has no support, rather than perfect performance.
    precision = tp/(tp+fp) if tp+fp else None
    recall = tp/(tp+fn) if tp+fn else None
    f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def evaluate(label_path, cfg=None, min_iou=.5):
    label_path = Path(label_path)
    entries = json.loads(label_path.read_text(encoding="utf-8-sig"))["images"]
    counts = {label: [0, 0, 0] for label in DEFECT_COLORS}
    loc_tp = loc_fp = loc_fn = exact = normal_fp = normal_total = 0
    classified_matches = ignored_objects = 0
    details, ious = [], []
    for entry in entries:
        truth = entry["objects"]
        for gt in truth:
            if set(gt["defects"])-set(DEFECT_COLORS):
                raise ValueError(f"Unknown label in {entry['file']}: {gt['defects']}")
        result, _, _ = inspect(read_image(label_path.parent/entry["file"]), cfg)
        pred = result["objects"]
        # Greedy assignment in descending IoU, with one-to-one matching.
        pairs = sorted(((box_iou(g["bbox_xywh"], p["bbox_xywh"]), gi, pi)
                        for gi, g in enumerate(truth) for pi, p in enumerate(pred)), reverse=True)
        used_g, used_p, matches = set(), set(), []
        for iou, gi, pi in pairs:
            if iou >= min_iou and gi not in used_g and pi not in used_p:
                used_g.add(gi)
                used_p.add(pi)
                matches.append((gi, pi, iou))
        loc_tp += len(matches)
        loc_fp += len(pred)-len(matches)
        loc_fn += len(truth)-len(matches)
        errors = []
        for gi, pi, iou in matches:
            g, p = set(truth[gi]["defects"]), set(pred[pi]["defects"])
            ious.append(iou)
            if truth[gi].get("ignore_defects", False):
                ignored_objects += 1
                continue
            classified_matches += 1
            exact += g == p
            if not g:
                normal_total += 1
                normal_fp += bool(p)
            for label in DEFECT_COLORS:
                counts[label][0] += label in g & p
                counts[label][1] += label in p-g
                counts[label][2] += label in g-p
            if g != p:
                errors.append({"gt_index": gi, "pred_id": pred[pi]["id"], "expected": sorted(g), "predicted": sorted(p)})
        for gi, g in enumerate(truth):
            if gi not in used_g:
                if g.get("ignore_defects", False):
                    ignored_objects += 1
                    continue
                for label in g["defects"]:
                    counts[label][2] += 1
        for pi, p in enumerate(pred):
            if pi not in used_p:
                for label in p["defects"]:
                    counts[label][1] += 1
        details.append({"file": entry["file"], "located": len(pred), "expected_objects": len(truth),
                        "matched": len(matches), "missed_gt_indices": sorted(set(range(len(truth)))-used_g),
                        "unmatched_pred_ids": [pred[i]["id"] for i in set(range(len(pred)))-used_p],
                        "classification_errors": errors})
    totals = [sum(v[i] for v in counts.values()) for i in range(3)]
    return {"iou_threshold": min_iou, "localization": scores(loc_tp, loc_fp, loc_fn),
            "mean_matched_iou": sum(ious)/len(ious) if ious else None,
            "defect_micro": scores(*totals),
            "per_class": {k: scores(*v) for k, v in counts.items()},
            "matched_exact_label_accuracy": exact/classified_matches if classified_matches else None,
            "evaluated_classification_matches": classified_matches, "objects_with_ignored_defect_labels": ignored_objects,
            "normal_objects_flagged": normal_fp, "matched_normal_objects": normal_total,
            "images": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--iou", type=float, default=.5)
    args = parser.parse_args()
    if not 0 < args.iou <= 1:
        parser.error("--iou must be in (0,1]")
    cfg = Config(**json.loads(args.config.read_text(encoding="utf-8-sig"))) if args.config else Config()
    result = evaluate(args.labels, cfg, args.iou)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name in ("localization", "defect_micro"):
        print(name+": "+json.dumps(result[name]))
    for row in result["images"]:
        print(f"{row['file']}: {row['matched']}/{row['expected_objects']} matched, "
              f"{len(row['classification_errors'])} classification errors")
    print(f"Full evaluation: {args.output}")


if __name__ == "__main__":
    main()
