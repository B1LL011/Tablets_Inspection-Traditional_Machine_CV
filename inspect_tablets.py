"""Traditional tablet inspection: NumPy + OpenCV; no learned vision model.

Run `python inspect_tablets.py examples/sample.png --debug`.
All geometric thresholds are fractions of object size unless named *_px.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, fields
import html
import json
import math
from pathlib import Path
import sys
import time

import cv2 as cv
import numpy as np
from tablet_segmentation import segment_textured, texture_score


@dataclass
class Config:
    segmentation_mode: str = "auto"
    background_texture_threshold: float = 2.0
    max_dimension: int = 1200
    min_analysis_dimension: int = 800
    min_area_fraction: float = 0.0012
    max_area_fraction: float = 0.25
    canny_low: float = 14.0
    canny_high: float = 40.0
    grabcut_iterations: int = 4
    chip_depth_ratio: float = 0.055
    chip_missing_fraction: float = 0.018
    elongated_chip_missing_fraction: float = 0.03
    ellipse_cut_depth_ratio: float = 0.08
    ellipse_cut_missing_fraction: float = 0.025
    crack_min_contrast: float = 17.0
    crack_min_span: float = 0.30
    crack_line_deviation: float = 0.02
    stain_chroma_threshold: float = 12.0
    stain_min_area_fraction: float = 0.004
    stain_max_area_fraction: float = 0.60
    interior_margin_ratio: float = 0.10
    stain_margin_ratio: float = 0.20
    textured_stain_margin_ratio: float = 0.10
    split_touching: bool = True

    def validate(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in ("split_touching", "segmentation_mode"):
                continue
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{f.name} must be a positive finite number")
        for name in ("max_dimension", "min_analysis_dimension", "grabcut_iterations"):
            if not isinstance(getattr(self, name), int):
                raise ValueError(f"{name} must be an integer")
        if not isinstance(self.split_touching, bool):
            raise ValueError("split_touching must be true or false")
        if self.segmentation_mode not in ("auto", "foreground", "legacy"):
            raise ValueError("segmentation_mode must be auto, foreground, or legacy")
        if self.max_dimension < 128 or self.grabcut_iterations > 30:
            raise ValueError("Use max_dimension >= 128 and grabcut_iterations <= 30")
        if self.min_analysis_dimension > self.max_dimension:
            raise ValueError("min_analysis_dimension must be <= max_dimension")
        if not 0 < self.min_area_fraction < self.max_area_fraction < 1:
            raise ValueError("Area fractions must satisfy 0 < min < max < 1")
        if not self.canny_low < self.canny_high <= 255:
            raise ValueError("Canny thresholds must satisfy low < high <= 255")
        if any(not 0 < margin < .4 for margin in (self.interior_margin_ratio, self.stain_margin_ratio, self.textured_stain_margin_ratio)):
            raise ValueError("Interior margin ratios must be between 0 and 0.4")
        for name in ("chip_depth_ratio", "chip_missing_fraction", "crack_min_span",
                     "stain_min_area_fraction", "ellipse_cut_depth_ratio", "ellipse_cut_missing_fraction",
                     "elongated_chip_missing_fraction", "crack_line_deviation", "stain_max_area_fraction"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be between 0 and 1")


DEFECT_COLORS = {"Broken / Chipped": (30, 70, 240), "Crack": (200, 50, 200),
                 "Stain / Discoloration": (0, 140, 245)}


def kernel(size):
    n = max(3, int(round(size)) | 1)
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (n, n))


def read_image(path):
    """Unicode-safe reading on Windows, including grayscale and transparent PNG."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv.imdecode(data, cv.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    if image.dtype != np.uint8:
        if image.dtype == np.uint16:
            image = (image / 257).astype(np.uint8)
        else:
            raise ValueError("Only 8-bit and 16-bit integer images are supported")
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        a = image[..., 3:4].astype(np.float32) / 255
        image = np.uint8(image[..., :3] * a + 255 * (1-a))
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Cannot encode {path}")
    data.tofile(str(path))


def contours(mask):
    return cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]


def filled(mask):
    result = np.zeros_like(mask)
    cv.drawContours(result, contours(mask), -1, 255, cv.FILLED)
    return result


def mad(values):
    if not len(values):
        return 0.0
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def design_matrix(height, width):
    y, x = np.mgrid[-1:1:complex(height), -1:1:complex(width)]
    return np.stack((np.ones_like(x), x, y, x*x, x*y, y*y), axis=-1).astype(np.float32)


def background_residual(image):
    """Robust smooth Lab background fit. Outlier pixels receive small weights.

    Requires a mostly smooth background occupying a substantial image area.
    Edge proposals provide a second segmentation cue when the fit is imperfect.
    """
    lab = cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    X = design_matrix(h, w)
    step = max(1, h*w // 45000)
    A, Y = X.reshape(-1, 6)[::step], lab.reshape(-1, 3)[::step]
    weights = np.ones(len(A), np.float32)
    for _ in range(8):
        B = np.linalg.lstsq(A*weights[:, None], Y*weights[:, None], rcond=None)[0]
        r = (Y-A@B)*np.array([0.5, 2, 2], np.float32)
        residual = np.linalg.norm(r, axis=1)
        scale = max(2., float(np.percentile(residual, 45)))
        weights = 1 / (1 + (residual/scale)**4)
    delta = lab-X@B
    score = np.linalg.norm(delta*np.array([0.5, 2, 2], np.float32), axis=2)
    chroma = np.linalg.norm(delta[..., 1:], axis=2)
    return delta, score, chroma


def overlap(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    xx, yy = min(a[0]+a[2], b[0]+b[2]), min(a[1]+a[3], b[1]+b[3])
    return max(0, xx-x)*max(0, yy-y)


def proposals(image, cfg):
    """Union of edge hulls and illumination-corrected color foreground."""
    h, w = image.shape[:2]
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    smooth = cv.GaussianBlur(gray, (3, 3), 0)
    # Scale edge thresholds with dynamic range for moderate exposure changes.
    p5, p95 = np.percentile(gray, [5, 95])
    gain = float(np.clip((p95-p5)/110, 0.45, 1.6))
    edges = cv.Canny(smooth, cfg.canny_low*gain, cfg.canny_high*gain)
    close_size = max(5, 0.008*min(h, w))
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel(close_size))
    

    delta, score, chroma = background_residual(image)
    # Dark neutral cast shadows are excluded from the color proposal mask.
    color = np.uint8(chroma > 15)*255
    color = cv.morphologyEx(color, cv.MORPH_CLOSE, kernel(close_size))
    color = cv.morphologyEx(color, cv.MORPH_OPEN, kernel(3))
    candidates = []
    for source, mask in (("edges", closed), ("color", color)):
        for c in contours(mask):
            hull = cv.convexHull(c)
            area = cv.contourArea(hull)
            x, y, bw, bh = cv.boundingRect(hull)
            if not cfg.min_area_fraction*h*w <= area <= cfg.max_area_fraction*h*w:
                continue
            if min(bw, bh) < 0.022*min(h, w) or max(bw, bh)/min(bw, bh) > 4.5:
                continue
            if source == "color" and cv.contourArea(c)/max(area, 1) < 0.60:
                continue  # Reject sprawling background/shadow clusters.
            candidates.append((hull, (x, y, bw, bh), area, source))
    # Fuse overlapping hulls from both cues. A colored capsule half or a broken
    # edge loop alone must not truncate the object before GrabCut can see it.
    candidates.sort(key=lambda item: item[2], reverse=True)
    keep = []
    for hull, box, area, source in candidates:
        j = 0
        while j < len(keep):
            old = keep[j]
            intersection, _ = cv.intersectConvexConvex(hull, old[0])
            gap = min(abs(cv.pointPolygonTest(old[0], tuple(map(float, point)), True))
                      for point in hull.reshape(-1, 2)) if intersection == 0 else 0
            near = gap < .04*min(math.sqrt(area), math.sqrt(old[2]))
            if intersection/min(area, old[2]) > .25 or near:
                union = cv.convexHull(np.concatenate([hull, old[0]]))
                if cv.contourArea(union) < 1.25*(area+old[2]):
                    hull, box, area, source = union, cv.boundingRect(union), cv.contourArea(union), "fused"
                    keep.pop(j)
                    j = 0
                    continue
            j += 1
        keep.append((hull, box, area, source))
    return keep, {"edges": edges, "closed_edges": closed, "color_foreground": color,
                  "background_residual": np.uint8(np.clip(score*5, 0, 255))}


def refine_object(image, hull, cfg):
    h, w = image.shape[:2]
    x, y, bw, bh = cv.boundingRect(hull)
    pad = max(10, int(.25*min(bw, bh)))
    x0, y0, x1, y1 = max(0, x-pad), max(0, y-pad), min(w, x+bw+pad), min(h, y+bh+pad)
    crop = image[y0:y1, x0:x1].copy()
    prior = np.zeros(crop.shape[:2], np.uint8)
    offset = np.array([[[x0, y0]]])
    cv.drawContours(prior, [hull-offset], -1, 255, -1)
    distance = cv.distanceTransform(prior, cv.DIST_L2, 5)
    expanded = cv.dilate(prior, kernel(.22*min(bw, bh)))
    gc = np.where(expanded > 0, cv.GC_PR_BGD, cv.GC_BGD).astype(np.uint8)
    gc[prior > 0] = cv.GC_PR_FGD
    gc[distance > .55*distance.max()] = cv.GC_FGD
    # Always keep background examples for edge-clipped proposals.
    gc[[0, -1], :] = cv.GC_BGD
    gc[:, [0, -1]] = cv.GC_BGD
    try:
        cv.grabCut(crop, gc, None, np.zeros((1, 65)), np.zeros((1, 65)),
                   cfg.grabcut_iterations, cv.GC_INIT_WITH_MASK)
        mask = np.uint8((gc == cv.GC_FGD) | (gc == cv.GC_PR_FGD))*255
    except cv.error:
        return None, "GrabCut failed; inspect segmentation manually"
    cc = contours(mask)
    if not cc:
        return None, "Empty segmentation"
    c = max(cc, key=cv.contourArea)
    mask[:] = 0
    cv.drawContours(mask, [c], -1, 255, -1)
    # Fill interior holes but retain boundary notches; tiny closure only.
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel(3))
    c = max(contours(mask), key=cv.contourArea) + offset
    return c, None


def split_if_touching(contour, image_shape, cfg):
    """Conservative distance-marker watershed for a strongly necked region.

    Does not attempt to recover truly overlapping/occluded tablet surfaces.
    """
    if not cfg.split_touching:
        return [contour], False
    x, y, w, h = cv.boundingRect(contour)
    mask = np.zeros((h+4, w+4), np.uint8)
    off = np.array([[[x-2, y-2]]])
    cv.drawContours(mask, [contour-off], -1, 255, -1)
    hull_area = cv.contourArea(cv.convexHull(contour))
    solidity = cv.contourArea(contour)/max(1, hull_area)
    if solidity > .94:
        return [contour], False
    dist = cv.distanceTransform(mask, cv.DIST_L2, 5)
    # Only disjoint thick cores justify splitting; a capsule has one core.
    core = np.uint8(dist > .67*dist.max())
    n, labels, stats, _ = cv.connectedComponentsWithStats(core)
    seeds = [i for i in range(1, n) if stats[i, cv.CC_STAT_AREA] > .02*np.count_nonzero(mask)]
    if not 2 <= len(seeds) <= 4:
        return [contour], False
    markers = np.zeros(mask.shape, np.int32)
    markers[mask == 0] = 1
    for i, s in enumerate(seeds, 2):
        markers[labels == s] = i
    elevation = np.uint8(np.clip(255*(1-dist/max(1, dist.max())), 0, 255))
    cv.watershed(cv.cvtColor(elevation, cv.COLOR_GRAY2BGR), markers)
    parts = []
    for i in range(2, len(seeds)+2):
        cs = contours(np.uint8((markers == i) & (mask > 0))*255)
        if cs:
            c = max(cs, key=cv.contourArea)
            if cv.contourArea(c) > .18*cv.contourArea(contour):
                parts.append(c+off)
    return (parts, True) if len(parts) >= 2 else ([contour], False)


def ellipse_cut(mask, short, cfg):
    """RANSAC ellipse support detects a straight cut that is still convex.

    Fit the surviving contour, not a stored image template. Require strong
    ellipse support and little material outside it to reject capsule shapes.
    """
    cc = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
    points = max(cc, key=cv.contourArea).reshape(-1, 2).astype(np.float32)
    points = np.ascontiguousarray(points[::max(1, len(points)//200)])
    if len(points) < 12:
        return False, np.zeros_like(mask), 0., 0.
    rng = np.random.default_rng(11)
    best, best_inliers = None, np.zeros(len(points), bool)
    long = max(cv.minAreaRect(points)[1])
    if long/max(1, short) > 1.9:
        return False, np.zeros_like(mask), 0., 0.

    def residual(model):
        (cx, cy), (a, b), angle = model
        theta = np.deg2rad(angle)
        p = points-np.array([cx, cy])
        u = p[:, 0]*np.cos(theta)+p[:, 1]*np.sin(theta)
        v = -p[:, 0]*np.sin(theta)+p[:, 1]*np.cos(theta)
        return (np.sqrt((2*u/max(1, a))**2+(2*v/max(1, b))**2)-1)*min(a, b)/2

    for trial in range(65):
        subset = points if trial == 0 else points[rng.choice(len(points), 8, replace=False)]
        try:
            model = cv.fitEllipse(subset)
        except cv.error:
            continue
        axes = sorted(model[1])
        if not (.75*short < axes[0] < 1.5*short and .75*long < axes[1] < 1.5*long):
            continue
        inliers = np.abs(residual(model)) < max(1.2, .022*short)
        if np.count_nonzero(inliers) > np.count_nonzero(best_inliers):
            best, best_inliers = model, inliers
    support = float(np.mean(best_inliers))
    if best is None or support < .72:
        return False, np.zeros_like(mask), 0., support
    for _ in range(2):
        if np.count_nonzero(best_inliers) < 8:
            break
        best = cv.fitEllipse(points[best_inliers])
        best_inliers = np.abs(residual(best)) < max(1.2, .022*short)
    expected = np.zeros_like(mask)
    cv.ellipse(expected, best, 255, -1)
    missing = np.uint8((expected > 0) & (mask == 0))*255
    expected_area = max(1, np.count_nonzero(expected))
    outside_fraction = np.count_nonzero((mask > 0) & (expected == 0))/expected_area
    missing_fraction = np.count_nonzero(missing)/expected_area
    r = residual(best)
    inward_depth = max(0., -float(np.percentile(r, 3)))/max(1, short)
    hit = (missing_fraction > cfg.ellipse_cut_missing_fraction
           and inward_depth > cfg.ellipse_cut_depth_ratio and outside_fraction < .035)
    return hit, missing, missing_fraction, support


def chip_features(mask, contour, short, cfg, two_tone_lab=None, zone_map=None, occlusion_mask=None):
    area = cv.contourArea(contour)
    hull = cv.convexHull(contour)
    hull_area = cv.contourArea(hull)
    missing = max(0., 1-area/max(1, hull_area))
    perimeter_ratio = cv.arcLength(contour, True)/max(1., cv.arcLength(hull, True))
    depth, notch, seam_notches, occluded_notches = 0., None, 0, 0
    seam_fraction = None
    if zone_map is not None:
        weight = cv.GaussianBlur((mask > 0).astype(np.float32), (0, 0), max(1., .15*short))
        numerator = cv.GaussianBlur(((zone_map == 1) & (mask > 0)).astype(np.float32), (0, 0), max(1., .15*short))
        seam_fraction = numerator/np.maximum(.001, weight)
    idx = cv.convexHull(contour, returnPoints=False)
    if idx is not None and len(idx) > 3 and len(contour) > 3:
        defects = cv.convexityDefects(contour, idx)
        if defects is not None:
            for s, e, f, d in defects.reshape(-1, 4):
                # A nontrivial chord rejects one-pixel boundary noise.
                chord = np.linalg.norm(contour[s, 0]-contour[e, 0])
                if occlusion_mask is not None and d/256 > .04*short:
                    triangle = np.zeros_like(mask)
                    cv.fillConvexPoly(triangle, contour[[s, e, f], 0], 255)
                    absent = (triangle > 0) & (mask == 0)
                    localized_ragged_notch = (.035 < missing < .10 and .10 < d/256/max(1, short) < .18
                                              and perimeter_ratio > 1.08 and zone_map is None)
                    if np.any(absent) and np.mean(occlusion_mask[absent]) > .25 and not localized_ragged_notch:
                        occluded_notches += 1
                        continue
                if seam_fraction is not None and d/256 > .04*short:
                    p = contour[f, 0]
                    if .08 < seam_fraction[p[1], p[0]] < .92:
                        if d/256 > cfg.chip_depth_ratio*short:
                            seam_notches += 1
                        continue
                if two_tone_lab is not None and d/256 > .04*short:
                    center = np.mean(contour[:, 0], axis=0)
                    ps = np.rint(.95*contour[s, 0]+.05*center).astype(int)
                    pe = np.rint(.95*contour[e, 0]+.05*center).astype(int)
                    color_gap = np.linalg.norm(two_tone_lab[ps[1], ps[0], 1:]-two_tone_lab[pe[1], pe[0], 1:])
                    if color_gap > 18:
                        if d/256 > cfg.chip_depth_ratio*short:
                            seam_notches += 1
                        continue
                if chord > .10*short and d/256 > depth:
                    depth, notch = d/256, contour[f, 0]
    region = np.zeros_like(mask)
    cv.drawContours(region, [hull], -1, 255, -1)
    region[mask > 0] = 0
    aspect = max(cv.minAreaRect(contour)[1])/max(1, short)
    missing_threshold = cfg.elongated_chip_missing_fraction if aspect > 1.9 else cfg.chip_missing_fraction
    hit = depth/max(1, short) > cfg.chip_depth_ratio and missing > missing_threshold
    cut, ellipse_region, ellipse_missing, ellipse_support = ellipse_cut(mask, short, cfg)
    if cut and occlusion_mask is not None and np.any(ellipse_region):
        if np.mean(occlusion_mask[ellipse_region > 0]) > .25:
            cut = False
            occluded_notches += 1
    if cut:
        region = cv.bitwise_or(region, ellipse_region)
    return hit or cut, region if hit or cut else np.zeros_like(mask), {
        "solidity": round(area/max(1, hull_area), 4),
        "hull_missing_fraction": round(missing, 4),
        "notch_depth_ratio": round(depth/max(1, short), 4),
        "ellipse_missing_fraction": round(ellipse_missing, 4),
        "ellipse_support": round(ellipse_support, 4),
        "ambiguous_seam_notches": seam_notches,
        "occluded_notches": occluded_notches,
        "perimeter_convexity_ratio": round(perimeter_ratio, 4),
    }


def color_zones(lab, interior, shape_aspect=None):
    """Split only substantial, well-separated chromatic regions (capsule halves)."""
    pixels = lab[interior > 0, 1:].astype(np.float32)
    zones = np.zeros(interior.shape, np.uint8)
    if len(pixels) < 30:
        return zones, 1
    if shape_aspect is not None and shape_aspect < 1.6:
        return zones, 1
    cs = contours(interior)
    if not cs:
        return zones, 1
    axes = sorted(cv.minAreaRect(max(cs, key=cv.contourArea))[1])
    if axes[1]/max(1., axes[0]) < 1.55:
        return zones, 1
    # Deterministic sampling and OpenCV RNG; no training data or saved model.
    sample = pixels[::max(1, len(pixels)//5000)]
    cv.setRNGSeed(7)
    _, labels, centers = cv.kmeans(sample, 2, None,
        (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 40, .15), 3, cv.KMEANS_PP_CENTERS)
    fractions = np.bincount(labels.reshape(-1), minlength=2)/len(sample)
    if min(fractions) < .20 or np.linalg.norm(centers[0]-centers[1]) < 14:
        return zones, 1
    nearest = np.argmin(np.linalg.norm(lab[..., None, 1:]-centers, axis=-1), axis=-1)
    yy, xx = np.where(interior > 0)
    coordinates = np.column_stack((xx, yy)).astype(float)
    assignments = nearest[yy, xx]
    means = [np.mean(coordinates[assignments == z], axis=0) for z in (0, 1)]
    direction = means[1]-means[0]
    projection = (coordinates-(means[0]+means[1])/2)@direction
    agreement = np.mean((projection > 0) == assignments)
    if agreement < .80 or np.linalg.norm(direction) < .55*axes[0]:
        return zones, 1
    zones[:] = nearest.astype(np.uint8)
    return zones, 2


def _line_deviation(xx, yy):
    """Deviation of a component's median centerline from a straight groove."""
    xy = np.column_stack((xx, yy)).astype(float)
    _, _, vectors = np.linalg.svd(xy-np.mean(xy, axis=0), full_matrices=False)
    coordinates = (xy-np.mean(xy, axis=0))@vectors.T
    low, high = np.percentile(coordinates[:, 0], [1, 99])
    step = max(2., (high-low)/18)
    samples = []
    for start in np.arange(low, high, step):
        values = coordinates[(coordinates[:, 0] >= start) & (coordinates[:, 0] < start+step), 1]
        if len(values):
            samples.append((start+step/2, float(np.median(values))))
    if len(samples) < 4:
        return 0.
    samples = np.array(samples)
    fit = np.polyfit(samples[:, 0], samples[:, 1], 1)
    residual = samples[:, 1]-np.polyval(fit, samples[:, 0])
    return float(np.percentile(np.abs(residual), 90)/max(1., high-low))


def crack_features(crop, mask, interior, zones, n_zones, short, cfg):
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    smooth = cv.GaussianBlur(gray, (3, 3), .6)
    bh = cv.morphologyEx(smooth, cv.MORPH_BLACKHAT, kernel(.075*short))
    valid = interior.copy()
    highlights = cv.morphologyEx(smooth, cv.MORPH_TOPHAT, kernel(.14*short))
    glare_margin = cv.dilate(np.uint8(highlights > 22)*255, kernel(.05*short))
    valid[glare_margin > 0] = 0
    if n_zones > 1:
        boundary = cv.morphologyEx(zones, cv.MORPH_GRADIENT, kernel(.07*short))
        valid[boundary > 0] = 0
    vals = bh[valid > 0]
    threshold = max(cfg.crack_min_contrast, float(np.median(vals))+4*mad(vals)) if len(vals) else 255
    raw = np.uint8((bh >= threshold) & (valid > 0))*255
    connected = cv.morphologyEx(raw, cv.MORPH_CLOSE, kernel(.06*short))
    output = np.zeros_like(mask)
    line_exclusion = np.zeros_like(mask)
    best_span, best_contrast, best_deviation, suppressed = 0., 0., 0., 0
    lab = cv.cvtColor(crop, cv.COLOR_BGR2LAB).astype(float)
    grooves = _central_grooves(crop, interior, short)
    for c in contours(connected):
        part = np.zeros_like(mask)
        cv.drawContours(part, [c], -1, 255, -1)
        yy, xx = np.where((part > 0) & (raw > 0))
        if len(xx) < 6:
            continue
        rect = cv.minAreaRect(np.column_stack([xx, yy]).astype(np.float32))
        length, width = max(rect[1])+1, min(rect[1])+1
        span = length/max(1, short)
        thinness = len(xx)/max(1, length*length)
        contrast = float(np.percentile(bh[yy, xx], 70))
        if span >= cfg.crack_min_span and length/width >= 1.7 and thinness < .15:
            line_exclusion[part > 0] = 255
            deviation = _line_deviation(xx, yy)
            ring = (cv.dilate(part, kernel(.12*short)) > 0) & (part == 0) & (valid > 0)
            chroma_gap = 0.
            neutral = False
            if np.any(ring):
                surrounding = np.median(lab[ring, 1:], axis=0)
                chroma_gap = float(np.linalg.norm(np.median(lab[yy, xx, 1:], axis=0)-surrounding))
                neutral = np.linalg.norm(surrounding-128) < 12
            # A straight, regular, achromatic score groove alone is insufficient
            # evidence. Neutral tablets can also show a brown fracture line.
            fracture_evidence = (deviation >= cfg.crack_line_deviation and contrast >= max(25., cfg.crack_min_contrast*1.4)) or (neutral and chroma_gap > 4 and contrast > 25)
            if not neutral and deviation < .035 and np.mean(grooves[yy, xx] > 0) > .5:
                fracture_evidence = False
            if fracture_evidence:
                output[(part > 0) & (raw > 0)] = 255
                best_span = max(best_span, span)
                best_contrast = max(best_contrast, contrast)
                best_deviation = max(best_deviation, deviation)
            else:
                suppressed += 1
    return bool(np.any(output)), output, {
        "crack_span_ratio": round(best_span, 4), "crack_contrast": round(best_contrast, 2),
        "crack_threshold": round(threshold, 2),
        "crack_centerline_deviation": round(best_deviation, 4), "score_like_lines": suppressed,
    }, bh, line_exclusion


def _central_grooves(crop, interior, short):
    """Paired straight edges near the center identify manufactured grooves."""
    gray = cv.GaussianBlur(cv.cvtColor(crop, cv.COLOR_BGR2GRAY), (3, 3), .6)
    edges = cv.Canny(gray, 20, 50)
    edges[interior == 0] = 0
    lines = cv.HoughLinesP(edges, 1, np.pi/180, max(8, round(.18*short)),
                          minLineLength=max(8, .4*short), maxLineGap=max(2, .1*short))
    result = np.zeros_like(interior)
    if lines is None:
        return result
    yy, xx = np.where(interior > 0)
    if not len(xx):
        return result
    center = np.array([np.mean(xx), np.mean(yy)])
    segments = lines.reshape(-1, 4)[:40]
    for i, first in enumerate(segments):
        p, q = first[:2].astype(float), first[2:].astype(float)
        direction = q-p
        length = np.linalg.norm(direction)
        direction /= max(1., length)
        normal = np.array([-direction[1], direction[0]])
        if abs(np.dot(center-p, normal)) > .16*short:
            continue
        for second in segments[i+1:]:
            a, b = second[:2].astype(float), second[2:].astype(float)
            other = b-a
            other /= max(1., np.linalg.norm(other))
            separation = abs(np.dot(a-p, normal))
            if abs(np.dot(direction, other)) > .99 and 1.5 <= separation <= .12*short:
                thickness = max(3, round(.07*short))
                cv.line(result, tuple(first[:2]), tuple(first[2:]), 255, thickness)
                cv.line(result, tuple(second[:2]), tuple(second[2:]), 255, thickness)
    return result


def stain_features(crop, interior, zones, n_zones, short, crack_mask, cfg, allow_dark_only=True):
    lab = cv.cvtColor(crop, cv.COLOR_BGR2LAB).astype(np.float32)
    # Low-pass filtering suppresses pigment grain and compression noise.
    lab = cv.GaussianBlur(lab, (3, 3), .8)
    X = design_matrix(*interior.shape)
    output = np.zeros(interior.shape, np.uint8)
    response = np.zeros(interior.shape, np.float32)
    area = max(1, np.count_nonzero(interior))
    inner_points = lab[interior > 0]
    inner_contours = contours(interior)
    round_surface = False
    if inner_contours:
        axes = sorted(cv.minAreaRect(max(inner_contours, key=cv.contourArea))[1])
        round_surface = axes[1]/max(1., axes[0]) < 1.6
    neutral_reference = round_surface and len(inner_points) > 0 and np.mean(np.linalg.norm(inner_points[:, 1:]-128, axis=1) < 12) > .20
    line_exclusion = crack_mask if neutral_reference else cv.bitwise_or(crack_mask, _central_grooves(crop, interior, short))
    max_fraction, max_delta = 0., 0.
    for z in range(n_zones):
        valid = np.uint8((interior > 0) & (zones == z))*255
        if n_zones > 1:
            valid = cv.erode(valid, kernel(.06*short))
        yy, xx = np.where(valid > 0)
        if len(xx) < 40:
            continue
        A, Y = X[yy, xx], lab[yy, xx]
        weights = np.ones(len(xx), np.float32)
        for _ in range(7):
            B = np.linalg.lstsq(A*weights[:, None], Y*weights[:, None], rcond=None)[0]
            residual = Y-A@B
            r = np.linalg.norm(residual[:, 1:], axis=1)
            scale = max(1.2, float(np.percentile(r, 50)))
            weights = 1/(1+(r/(2*scale))**4)
        delta = lab-X@B
        chromatic = np.linalg.norm(delta[..., 1:], axis=2)
        # A smooth polynomial can absorb a broad stain. Add a zone-wide hue
        # reference: illumination mainly changes chroma magnitude, whereas a
        # stain often changes its direction. Neutral material uses raw ab drift.
        inliers = Y[weights > .5, 1:]
        base_ab = np.median(inliers if len(inliers) else Y[:, 1:], axis=0)
        neutral_points = Y[np.linalg.norm(Y[:, 1:]-128, axis=1) < 12, 1:]
        if neutral_reference and len(neutral_points):
            base_ab = np.median(neutral_points, axis=0)
        base_vector = base_ab-128
        magnitude = np.linalg.norm(base_vector)
        if magnitude < 12:
            hue_residual = np.linalg.norm(lab[..., 1:]-base_ab, axis=2)
        else:
            hue_residual = np.abs((lab[..., 1]-128)*base_vector[1]-(lab[..., 2]-128)*base_vector[0])/magnitude
        chromatic = np.maximum(chromatic, hue_residual)
        # Chroma-independent dark blemishes also count if they are blobs.
        response = np.maximum(response, np.where(valid > 0, chromatic, 0))
        cvals = chromatic[valid > 0]
        reference_values = cvals[cvals <= np.percentile(cvals, 60)]
        threshold = max(cfg.stain_chroma_threshold, float(np.percentile(cvals, 30))+4*mad(reference_values))
        if neutral_reference and len(neutral_points):
            reference_values = np.linalg.norm(neutral_points-base_ab, axis=1)
            threshold = max(cfg.stain_chroma_threshold, float(np.median(reference_values))+4*mad(reference_values))
        # Specular highlights brighten and desaturate the coating. Their large
        # positive luminance residual must not be called discoloration.
        candidate = ((chromatic > threshold) & (delta[..., 0] < 10)) | ((delta[..., 0] < -23) & allow_dark_only)
        raw = np.uint8(candidate & (valid > 0))*255
        raw[cv.dilate(line_exclusion, kernel(.12*short)) > 0] = 0
        raw = cv.morphologyEx(raw, cv.MORPH_OPEN, kernel(3))
        raw = cv.morphologyEx(raw, cv.MORPH_CLOSE, kernel(3))
        valid_distance = cv.distanceTransform(valid, cv.DIST_L2, 5)
        for c in contours(raw):
            part = np.zeros_like(raw)
            cv.drawContours(part, [c], -1, 255, -1)
            count = np.count_nonzero(part)
            fraction = count/area
            rect = cv.minAreaRect(c)
            length, width = max(rect[1])+1, min(rect[1])+1
            interior_support = np.mean(valid_distance[part > 0] > max(2., .03*short))
            if (cfg.stain_min_area_fraction <= fraction <= cfg.stain_max_area_fraction and interior_support > .65
                    and length/width < 4 and count >= max(6, .0008*short*short)):
                output[part > 0] = 255
                max_fraction = max(max_fraction, fraction)
                max_delta = max(max_delta, float(np.percentile(chromatic[part > 0], 75)))
    return bool(np.any(output)), output, {
        "stain_area_fraction": round(max_fraction, 4),
        "stain_chroma_delta": round(max_delta, 2), "color_zones": n_zones,
    }, response


def inspect(image, cfg=None):
    """Return JSON-serializable measurements, original-size annotation and debug arrays."""
    cfg = cfg or Config()
    cfg.validate()
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("inspect() requires an HxWx3 uint8 BGR image")
    if min(image.shape[:2]) < 32:
        raise ValueError("Image is too small (minimum side: 32 pixels)")
    start = time.perf_counter()
    cv.setRNGSeed(7)
    original_h, original_w = image.shape[:2]
    longest = max(original_h, original_w)
    scale = min(cfg.max_dimension/longest, max(1., min(2., cfg.min_analysis_dimension/longest)))
    working = cv.resize(image, None, fx=scale, fy=scale,
                        interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_CUBIC) if scale != 1 else image.copy()
    h, w = working.shape[:2]
    exposure_gain = float(np.clip(245/max(1, np.percentile(working, 99)), .7, 2.5))
    segmentation_image = np.uint8(np.clip(working.astype(np.float32)*exposure_gain, 0, 255))
    segmentation_image = cv.bilateralFilter(segmentation_image, 5, 18, 3)
    texture, _ = texture_score(segmentation_image)
    use_foreground = cfg.segmentation_mode == "foreground" or (cfg.segmentation_mode == "auto" and texture >= cfg.background_texture_threshold)
    warnings = []
    if use_foreground:
        found, debug, segmentation_info = segment_textured(working, cfg, refine_object, split_if_touching)
        segmentation_info["method"] = "foreground"
        if segmentation_info.get("crowded_scene"):
            warnings.append("Overlapping objects detected. Watershed regions are provisional; hidden surfaces and inferred boundaries require review")
    else:
        candidates, debug = proposals(segmentation_image, cfg)
        segmentation_info = {"method": "legacy", "background_texture": texture, "crowded_scene": False}
        found = []
        for hull, _, _, source in candidates:
            contour, warning = refine_object(segmentation_image, hull, cfg)
            if contour is None:
                if warning:
                    warnings.append(warning)
                continue
            if cv.contourArea(contour) < cfg.min_area_fraction*h*w:
                continue
            pieces, split = split_if_touching(contour, working.shape, cfg)
            for c in pieces:
                box = cv.boundingRect(c)
                if any(overlap(box, cv.boundingRect(old[0]))/min(box[2]*box[3], cv.boundingRect(old[0])[2]*cv.boundingRect(old[0])[3]) > .72 for old in found):
                    continue
                found.append((c, split, source))
    # Stable reading order independent of contour enumeration.
    found.sort(key=lambda item: (int(cv.boundingRect(item[0])[1]/max(1, h*.16)), cv.boundingRect(item[0])[0]))
    instance_labels = np.zeros((h, w), np.int32)
    instance_preview = np.zeros_like(working)
    palette = np.random.default_rng(7).integers(40, 240, size=(max(1, len(found)), 3))
    for index, (c, _, _) in enumerate(found, 1):
        cv.drawContours(instance_labels, [c], -1, index, -1)
        cv.drawContours(instance_preview, [c], -1, tuple(map(int, palette[index-1])), -1)
    segmentation = np.zeros((h, w), np.uint8)
    defect_map = np.zeros((h, w, 3), np.uint8)
    blackhat_map = np.zeros((h, w), np.uint8)
    stain_map = np.zeros((h, w), np.uint8)
    objects = []
    annotation = image.copy()
    for object_id, (c, split, source) in enumerate(found, 1):
        x, y, bw, bh = cv.boundingRect(c)
        short, long = sorted(cv.minAreaRect(c)[1])
        pad = max(4, round(.25*short))
        x0, y0, x1, y1 = max(0, x-pad), max(0, y-pad), min(w, x+bw+pad), min(h, y+bh+pad)
        local = c-np.array([[[x0, y0]]])
        crop = working[y0:y1, x0:x1]
        mask = np.zeros(crop.shape[:2], np.uint8)
        cv.drawContours(mask, [local], -1, 255, -1)
        distance = cv.distanceTransform(mask, cv.DIST_L2, 5)
        interior = np.uint8(distance > max(2., cfg.interior_margin_ratio*short))*255
        lab = cv.cvtColor(crop, cv.COLOR_BGR2LAB).astype(np.float32)
        zones, nz = color_zones(lab, interior, long/max(1., short))
        other_objects = None
        if source == "occluded":
            other_objects = (instance_labels[y0:y1, x0:x1] > 0) & (instance_labels[y0:y1, x0:x1] != object_id)
            other_objects |= (debug["foreground_cleaned"][y0:y1, x0:x1] > 0) & (mask == 0)
        chipped, chip_mask, shape = chip_features(mask, local, short, cfg, lab if nz > 1 else None,
                                                zones if nz > 1 else None, other_objects)
        cracked, crack_mask, crack, blackhat, line_exclusion = crack_features(crop, mask, interior, zones, nz, short, cfg)
        stain_margin = cfg.textured_stain_margin_ratio if use_foreground else cfg.stain_margin_ratio
        stain_interior = np.uint8(distance > max(3., stain_margin*short))*255
        stained, stain_mask, stain, sr = stain_features(crop, stain_interior, zones, nz, short, line_exclusion, cfg,
                                                      allow_dark_only=source != "occluded")
        labels = [label for label, hit in (("Broken / Chipped", chipped), ("Crack", cracked),
                                          ("Stain / Discoloration", stained)) if hit]
        review = []
        if source == "unresolved":
            labels = []
            chip_mask[:] = crack_mask[:] = stain_mask[:] = 0
            review.append("Unresolved foreground group: separate the objects and inspect again")
        elif source == "occluded":
            review.append("Overlapping objects: visible surface only; watershed boundary requires review")
        if x <= 1 or y <= 1 or x+bw >= w-1 or y+bh >= h-1:
            review.append("Object intersects image border; inspection is incomplete")
        if split and source not in ("occluded", "unresolved"):
            review.append("Touching region split by watershed; inspect the split boundary")
        if shape["ambiguous_seam_notches"]:
            review.append("Outline irregularity crosses a color seam; verify segmentation or physical damage")
        if short/scale < 35:
            review.append("Low resolution: small defects may be missed")
        if shape["solidity"] < .84 and not split:
            review.append("Irregular/possibly merged outline; inspect segmentation")
        region = defect_map[y0:y1, x0:x1]
        for label, dm in (("Broken / Chipped", chip_mask), ("Crack", crack_mask), ("Stain / Discoloration", stain_mask)):
            region[dm > 0] = DEFECT_COLORS[label]
        cv.drawContours(segmentation, [c], -1, 255, -1)
        blackhat_map[y0:y1, x0:x1] = np.maximum(blackhat_map[y0:y1, x0:x1], blackhat)
        stain_map[y0:y1, x0:x1] = np.maximum(stain_map[y0:y1, x0:x1], np.uint8(np.clip(sr*12, 0, 255)))
        orig_c = np.rint(c/scale).astype(np.int32)
        ox, oy = int(round(x/scale)), int(round(y/scale))
        ow, oh = min(original_w-ox, int(math.ceil(bw/scale))), min(original_h-oy, int(math.ceil(bh/scale)))
        features = {"area_px": round(cv.contourArea(c)/scale**2, 1),
                    "aspect_ratio": round(long/max(1., short), 3),
                    "circularity": round(4*math.pi*cv.contourArea(c)/max(1., cv.arcLength(c, True)**2), 4),
                    **shape, **crack, **stain}
        status = "defective" if labels else ("review" if review else "no_defect_detected")
        objects.append({"id": object_id, "bbox_xywh": [ox, oy, ow, oh],
                        "contour_xy": orig_c[:, 0].tolist(), "status": status,
                        "defects": labels, "review_reasons": review, "features": features,
                        "segmentation_source": source, "inspection_complete": not bool(review)})
        color = DEFECT_COLORS[labels[0]] if labels else ((0, 170, 230) if review else (60, 155, 45))
        thickness = max(2, round(max(original_h, original_w)/650))
        cv.drawContours(annotation, [orig_c], -1, color, thickness)
        if labels or review:
            cv.rectangle(annotation, (ox, oy), (ox+ow-1, oy+oh-1), color, thickness)
        text_label = f"{object_id}: " + (" + ".join({"Broken / Chipped": "Chipped", "Crack": "Crack", "Stain / Discoloration": "Stain"}[a] for a in labels) if labels else ("Review" if review else "OK"))
        font_scale = max(.4, max(original_h, original_w)/1900)
        (tw, th), base = cv.getTextSize(text_label, cv.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        tx, ty = max(0, min(ox, original_w-tw-5)), max(th+5, oy-5)
        cv.rectangle(annotation, (tx, ty-th-4), (tx+tw+4, ty+base), (255, 255, 255), -1)
        cv.putText(annotation, text_label, (tx+2, ty-1), cv.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv.LINE_AA)
    if not objects:
        warnings.append("No objects located; check segmentation, object scale and background")
    # Very low contrast is an explicit review condition, not an inspection pass.
    if np.percentile(working, 95)-np.percentile(working, 5) < 12:
        warnings.append("Very low image contrast; defect inspection may be unreliable")
    report = {"image_size": [original_w, original_h], "processing_scale": scale,
              "algorithm_version": "2.0", "segmentation": segmentation_info,
              "opencv_version": cv.__version__, "numpy_version": np.__version__,
              "object_count": len(objects), "defective_count": sum(bool(o["defects"]) for o in objects),
              "review_count": sum(bool(o["review_reasons"]) for o in objects),
              "warnings": sorted(set(warnings)), "objects": objects, "config": asdict(cfg),
              "elapsed_seconds": round(time.perf_counter()-start, 3)}
    debug.update(segmentation=segmentation, defect_regions=defect_map,
                 crack_blackhat=blackhat_map, stain_response=stain_map, instance_regions=instance_preview)
    return report, annotation, debug


def save_report(destination, source, report, annotation, debug=None):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    report = {"source": str(source), **report}
    (destination/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_image(destination/"annotated.png", annotation)
    with (destination/"objects.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "status", "defects", "x", "y", "width", "height", "review_reasons", "features_json"])
        for o in report["objects"]:
            writer.writerow([o["id"], o["status"], "; ".join(o["defects"]), *o["bbox_xywh"],
                             "; ".join(o["review_reasons"]), json.dumps(o["features"])])
    if debug:
        for name, arr in debug.items():
            write_image(destination/"debug"/(name+".png"), arr)
    rows = "".join(f"<tr><td>{o['id']}</td><td>{html.escape(o['status'])}</td>"
                   f"<td>{html.escape(', '.join(o['defects']) or 'None detected')}</td>"
                   f"<td>{html.escape(str(o['bbox_xywh']))}</td>"
                   f"<td>{html.escape('; '.join(o['review_reasons']))}</td></tr>" for o in report["objects"])
    gallery = ""
    if debug:
        gallery = '<details><summary>Processing stages and diagnostic masks</summary><div class="stages">'
        for name in debug:
            gallery += f'<figure><a href="debug/{html.escape(name)}.png"><img src="debug/{html.escape(name)}.png" alt="{html.escape(name)}"></a><figcaption>{html.escape(name.replace("_", " "))}</figcaption></figure>'
        gallery += '</div></details>'
    crowded = report.get("segmentation", {}).get("crowded_scene", False)
    count_label = "provisional regions" if crowded else "objects"
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Tablet inspection</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px;color:#19252f}}
img{{max-width:100%}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #ddd}}.note{{color:#805614}}.stages{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px}}figure{{margin:12px 0}}figcaption{{font-size:14px;color:#425260}}summary{{cursor:pointer;font-weight:600;padding:16px 0}}</style>
<h1>Tablet surface inspection</h1><p>{html.escape(Path(source).name)} — {report['object_count']} {count_label},
{report['defective_count']} suspected defective, {report['review_count']} requiring review.</p>
<p class="note">{html.escape('; '.join(report['warnings']))}</p><img src="annotated.png" alt="Inspection results">
<table><tr><th>ID</th><th>Status</th><th>Defects</th><th>Bounding box [x,y,w,h]</th><th>Review</th></tr>{rows}</table>
{gallery}
<p>Rule-based coursework prototype. A result of “no defect detected” is not a guarantee of quality.</p>
<p><a href="report.json">Full measurements (JSON)</a> · <a href="objects.csv">CSV</a></p></html>"""
    (destination/"report.html").write_text(body, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", help="Image or folder. Omit to select an image in a file dialog.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, help="JSON file overriding default thresholds")
    parser.add_argument("--segmentation", choices=("auto", "foreground", "legacy"), help="Override automatic background handling")
    parser.add_argument("--write-config", type=Path, help="Save default config and exit")
    parser.add_argument("--debug", action="store_true", help="Save segmentation and response maps")
    parser.add_argument("--show", action="store_true", help="Display results; any key advances, Q/Esc stops")
    args = parser.parse_args(argv)
    if args.write_config:
        args.write_config.parent.mkdir(parents=True, exist_ok=True)
        args.write_config.write_text(json.dumps(asdict(Config()), indent=2), encoding="utf-8")
        return 0
    try:
        overrides = json.loads(args.config.read_text(encoding="utf-8-sig")) if args.config else {}
        if args.segmentation:
            overrides["segmentation_mode"] = args.segmentation
        cfg = Config(**overrides)
        cfg.validate()
    except (OSError, ValueError, TypeError) as exc:
        parser.error(f"Invalid config: {exc}")
    if not args.input:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            args.input = filedialog.askopenfilename(title="Select a tablet image",
                filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("All files", "*.*")])
            root.destroy()
        except Exception as exc:
            parser.error(f"File dialog unavailable ({exc}); supply an image path")
        if not args.input:
            return 0
    source = Path(args.input)
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    paths = sorted(p for p in source.iterdir() if p.suffix.lower() in suffixes) if source.is_dir() else [source]
    if not paths:
        parser.error("No supported images found")
    failures = 0
    for path in paths:
        try:
            image = read_image(path)
            report, annotated, debug = inspect(image, cfg)
            # Extension prevents same-stem jpg/png files overwriting one another.
            dest = args.output/path.name.replace(".", "_")
            save_report(dest, path, report, annotated, debug)
            print(f"{path.name}: {report['object_count']} objects; {report['defective_count']} defective; "
                  f"{report['review_count']} review; {report['elapsed_seconds']:.2f}s -> {dest/'report.html'}")
            for obj in report["objects"]:
                if obj["defects"]:
                    print(f"  #{obj['id']} {', '.join(obj['defects'])} at {obj['bbox_xywh']}")
            for warning in report["warnings"]:
                print(f"  WARNING: {warning}")
            if args.show:
                preview = annotated
                ratio = min(1., 1500/preview.shape[1], 850/preview.shape[0])
                preview = cv.resize(preview, None, fx=ratio, fy=ratio)
                cv.imshow("Tablet inspection - any key: next; Q/Esc: exit", preview)
                key = cv.waitKey(0) & 255
                if key in (27, ord("q")):
                    break
        except (OSError, ValueError, cv.error) as exc:
            print(f"ERROR {path}: {exc}", file=sys.stderr)
            failures += 1
    if args.show:
        cv.destroyAllWindows()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
