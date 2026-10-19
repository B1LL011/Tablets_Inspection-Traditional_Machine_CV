"""Generate independent, labelled procedural scenes; no detector output is used.

These are diagnostic fixtures, not a substitute for real held-out photographs.
"""
from pathlib import Path
import argparse
import json
import cv2 as cv
import numpy as np
from inspect_tablets import write_image


def scene(background=(192, 196, 200), exposure=1.0, gradient=.15, seed=4, textured=False):
    rng = np.random.default_rng(seed)
    h, w = 520, 940
    yy, xx = np.mgrid[0:h, 0:w]
    image = np.empty((h, w, 3), np.float32)
    image[:] = background
    if textured:
        fine = rng.normal(0, 22, (h, w)).astype(np.float32)
        fine = cv.GaussianBlur(fine, (0, 0), .65)
        coarse = cv.resize(rng.normal(0, 18, (h//9, w//9)).astype(np.float32), (w, h), interpolation=cv.INTER_CUBIC)
        image += (fine+coarse)[..., None]
    image += rng.normal(0, .8, image.shape)
    objects = []
    # Shape, defect, BGR surface color, orientation.
    specs = [("round", [], (225, 230, 235), 0),
             ("round", ["Broken / Chipped"], (65, 200, 235), 0),
             ("oval", ["Crack"], (225, 230, 235), 22),
             ("capsule", ["Stain / Discoloration"], (215, 210, 195), -25),
             ("round_score", [], (225, 230, 235), 0),
             ("capsule", [], (215, 210, 195), 18),
             ("oval", [], (75, 200, 230), -25),
             ("round", [], (180, 155, 225), 0)]
    for i, (shape, defects, color, angle) in enumerate(specs):
        cx, cy = 125+230*(i % 4), 135+245*(i // 4)
        mask = np.zeros((h, w), np.uint8)
        if shape.startswith("round"):
            cv.circle(mask, (cx, cy), 56, 255, -1)
        elif shape == "oval":
            cv.ellipse(mask, (cx, cy), (80, 43), angle, 0, 360, 255, -1)
        else:
            # Stadium silhouette: a central rectangle and semicircular ends.
            local = np.zeros((150, 210), np.uint8)
            cv.rectangle(local, (65, 35), (145, 115), 255, -1)
            cv.circle(local, (65, 75), 40, 255, -1)
            cv.circle(local, (145, 75), 40, 255, -1)
            M = cv.getRotationMatrix2D((105, 75), angle, 1)
            local = cv.warpAffine(local, M, (210, 150), flags=cv.INTER_NEAREST)
            mask[cy-75:cy+75, cx-105:cx+105] = local
        if "Broken / Chipped" in defects:
            cv.circle(mask, (cx+51, cy-20), 23, 0, -1)
        shadow = cv.warpAffine(mask, np.float32([[1, 0, -6], [0, 1, 9]]), (w, h))
        shadow = cv.GaussianBlur(shadow.astype(np.float32)/255, (0, 0), 6)
        image *= 1-shadow[..., None]*.23
        surface = np.empty_like(image)
        surface[:] = color
        shading = 1.02-.16*(yy-cy)/100-.08*(xx-cx)/100
        surface *= shading[..., None]
        surface += rng.normal(0, 1.3, surface.shape)
        if shape == "capsule":
            # Two colors and a seam that should not be classified as damage.
            theta = np.deg2rad(-angle)
            along = (xx-cx)*np.cos(theta)+(yy-cy)*np.sin(theta)
            surface[along < 0] = np.array([205, 112, 35])*shading[along < 0, None]
        surface = np.uint8(np.clip(surface, 0, 255))
        if shape == "round_score":
            cv.line(surface, (cx-48, cy), (cx+48, cy), (208, 213, 218), 1, cv.LINE_AA)
            cv.line(surface, (cx-48, cy-2), (cx+48, cy-2), (239, 244, 249), 1, cv.LINE_AA)
        if "Crack" in defects:
            pts = np.array([[cx-9, cy-32], [cx-4, cy-17], [cx-8, cy-8],
                            [cx+1, cy+3], [cx-3, cy+16], [cx+5, cy+29]], np.int32)
            cv.polylines(surface, [pts], False, (70, 75, 80), 2, cv.LINE_AA)
        if "Stain / Discoloration" in defects:
            stain = np.zeros_like(mask)
            cv.ellipse(stain, (cx+32, cy+10), (14, 10), -20, 0, 360, 255, -1)
            stain = cv.GaussianBlur(stain.astype(np.float32)/255, (0, 0), 1.3)
            surface = np.uint8(surface*(1-stain[..., None]*.8) +
                               np.array([70, 120, 170])*stain[..., None]*.8)
        image[mask > 0] = surface[mask > 0]
        bx, by, bw, bh = cv.boundingRect(mask)
        objects.append({"bbox_xywh": [bx, by, bw, bh], "defects": defects})
    illumination = exposure*(1+gradient*(xx/w-.5)+.08*(yy/h-.5))
    image = np.uint8(np.clip(image*illumination[..., None], 0, 255))
    return image, objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("examples/synthetic"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    entries = []
    variants = [("light", (192, 196, 200), 1., .15, False),
                ("dark_blue", (67, 52, 42), 1., .20, False),
                ("warm", (145, 175, 190), .9, .35, False),
                ("dim", (192, 196, 200), .65, .30, False),
                ("textured", (125, 135, 145), 1., .15, True)]
    for name, background, exposure, gradient, textured in variants:
        image, objects = scene(background, exposure, gradient, textured=textured)
        filename = name+".png"
        write_image(args.output/filename, image)
        entries.append({"file": filename, "objects": objects})
    (args.output/"labels.json").write_text(json.dumps({"images": entries}, indent=2), encoding="utf-8")
    print(f"Wrote {len(entries)} scenes and labels to {args.output}")


if __name__ == "__main__":
    main()
