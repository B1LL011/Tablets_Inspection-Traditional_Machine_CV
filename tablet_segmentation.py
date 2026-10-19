"""Foreground and instance segmentation on textured work surfaces.

The masks use brightness relative to the image border and Lab chroma distance.
For crowded scenes, geometric circle proposals and per-image color regions
provide watershed markers. No pretrained model or sample coordinates are used.
"""
from itertools import combinations

import cv2 as cv
import numpy as np


def kernel(size):
    n = max(3, int(round(size)) | 1)
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (n, n))


def contours(mask):
    return cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]


def texture_score(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    n = max(8, round(min(gray.shape)*.035))
    border = np.zeros(gray.shape, bool)
    border[:n] = border[-n:] = True
    border[:, :n] = border[:, -n:] = True
    residual = np.abs(gray-cv.GaussianBlur(gray, (0, 0), 1.6))
    return float(np.median(residual[border])), border


def foreground_masks(image):
    """Use independent brightness and chroma cues, then clean their union."""
    h, w = image.shape[:2]
    texture, border = texture_score(image)
    smooth = cv.bilateralFilter(image, 9, 55, 7)
    smooth = cv.GaussianBlur(smooth, (0, 0), max(1., .002*min(h, w)))
    lab = cv.cvtColor(smooth, cv.COLOR_BGR2LAB).astype(np.float32)
    gray = cv.cvtColor(smooth, cv.COLOR_BGR2GRAY)
    otsu, otsu_mask = cv.threshold(gray, 0, 255, cv.THRESH_OTSU)
    b = gray[border].astype(float)
    center = float(np.median(b))
    spread = 1.4826*np.median(np.abs(b-center))
    luminance = max(otsu, min(float(np.percentile(b, 95))+8, center+3.2*spread))
    bg_ab = np.median(lab[border, 1:], axis=0)
    chroma = np.linalg.norm(lab[..., 1:]-bg_ab, axis=2)
    cb = chroma[border]
    chroma_limit = max(15., float(np.median(cb))+4*1.4826*float(np.median(np.abs(cb-np.median(cb)))))
    raw = np.uint8((gray > luminance) | (chroma > chroma_limit))*255
    mask = cv.morphologyEx(raw, cv.MORPH_CLOSE, kernel(.006*min(h, w)))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel(.008*min(h, w)))
    clahe = cv.createCLAHE(2.0, (8, 8)).apply(cv.cvtColor(image, cv.COLOR_BGR2GRAY))
    debug = {"clahe": clahe, "otsu": otsu_mask, "foreground_raw": raw, "foreground_cleaned": mask}
    info = {"background_texture": texture, "brightness_threshold": float(luminance),
            "chroma_threshold": chroma_limit}
    return mask, debug, info


def texture_features(image):
    """Three graph-cut features: lightness, saturation and local texture.

    A granite pixel and a dark capsule pixel can share a color. Their texture
    differs, so the third feature reduces graph-cut leakage into the granite.
    """
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    residual = gray-cv.GaussianBlur(gray, (0, 0), 1.2)
    texture = np.sqrt(cv.GaussianBlur(residual*residual, (0, 0), 2.5))
    lightness = cv.cvtColor(image, cv.COLOR_BGR2LAB)[..., 0]
    saturation = cv.cvtColor(image, cv.COLOR_BGR2HSV)[..., 1]
    return np.stack([lightness, saturation, np.uint8(np.clip(texture*14, 0, 255))], axis=2)


def _circle_support(lab, foreground, x, y, radius):
    h, w = foreground.shape
    angles = np.linspace(0, 2*np.pi, 180, endpoint=False)
    cs, sn = np.cos(angles), np.sin(angles)
    response = []
    for shift in np.linspace(-.12*radius, .12*radius, 9):
        xi = np.clip(np.rint(x+(radius+shift-4)*cs).astype(int), 0, w-1)
        yi = np.clip(np.rint(y+(radius+shift-4)*sn).astype(int), 0, h-1)
        xo = np.clip(np.rint(x+(radius+shift+4)*cs).astype(int), 0, w-1)
        yo = np.clip(np.rint(y+(radius+shift+4)*sn).astype(int), 0, h-1)
        response.append(np.linalg.norm(lab[yi, xi]-lab[yo, xo], axis=1))
    support = float(np.mean(np.max(response, axis=0) > 20))
    disk = np.zeros(foreground.shape, np.uint8)
    cv.circle(disk, (round(x), round(y)), max(1, round(radius*.85)), 255, -1)
    occupancy = float(np.mean(foreground[disk > 0] > 0))
    return support, occupancy


def _round_markers(image, foreground, radius):
    gray = cv.GaussianBlur(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (5, 5), 1.5)
    lab = cv.cvtColor(cv.GaussianBlur(image, (0, 0), 2.5), cv.COLOR_BGR2LAB).astype(np.float32)
    pool = []
    for method, threshold in ((cv.HOUGH_GRADIENT, 40), (cv.HOUGH_GRADIENT, 50),
                              (cv.HOUGH_GRADIENT_ALT, .9)):
        circles = cv.HoughCircles(gray, method, 1.2, max(12, 1.3*radius),
            param1=80 if method == cv.HOUGH_GRADIENT else 200, param2=threshold,
            minRadius=max(8, round(.70*radius)), maxRadius=max(9, round(1.27*radius)))
        if circles is None:
            continue
        for x, y, r in circles.reshape(-1, 3):
            support, occupancy = _circle_support(lab, foreground, x, y, r)
            if support > .8 and occupancy > .85:
                pool.append((support, round(float(x)), round(float(y)), round(float(r))))
    chosen = []
    for item in sorted(pool, reverse=True):
        if all(np.hypot(item[1]-old[1], item[2]-old[2]) > .8*(item[3]+old[3]) for old in chosen):
            chosen.append(item)
    return chosen


def _surface_color(lab, foreground, xx, yy, x, y, radius):
    rho = np.hypot(xx-x, yy-y)
    points = lab[(rho > radius*.65) & (rho < radius*.95) & (foreground > 0)]
    if not len(points):
        return lab[np.clip(y, 0, lab.shape[0]-1), np.clip(x, 0, lab.shape[1]-1)]
    # A dense chroma mode is less affected by an overlying object than a mean.
    codes = (points[:, 1]//8*32+points[:, 2]//8).astype(int)
    mode = np.argmax(np.bincount(codes, minlength=1024))
    return np.median(points[codes == mode], axis=0)


def crowded_instances(image, foreground, nominal_radius, cfg):
    """Provisional watershed instances; overlapping surfaces always need review."""
    h, w = foreground.shape
    foreground = foreground.copy()
    cv.drawContours(foreground, contours(foreground), -1, 255, -1)
    lab = cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.float32)
    yygrid, xxgrid = np.mgrid[:h, :w]
    circles = _round_markers(image, foreground, nominal_radius)
    remaining = foreground.copy()
    markers = np.zeros((h, w), np.int32)
    markers[foreground == 0] = 1
    targets = []
    for index, (_, x, y, radius) in enumerate(circles, 2):
        target = _surface_color(lab, foreground, xxgrid, yygrid, x, y, radius)
        targets.append(target)
        color = np.linalg.norm(lab[..., 1:]-target[1:], axis=2) < 18
        disk = np.zeros((h, w), np.uint8)
        cv.circle(disk, (x, y), max(1, int(radius*.98)), 255, -1)
        remaining[(disk > 0) & color] = 0
        seed = np.zeros((h, w), np.uint8)
        cv.circle(seed, (x, y), max(2, int(radius*.25)), 255, -1)
        good = (seed > 0) & color & (foreground > 0)
        if np.any(good):
            markers[good] = index
        else:
            good = (disk > 0) & color & (foreground > 0)
            yx = np.argwhere(good)
            if len(yx):
                point = yx[np.argmin((yx[:, 0]-y)**2+(yx[:, 1]-x)**2)]
                markers[point[0], point[1]] = index
    typical = float(np.median([np.pi*r*r for _, x, y, r in circles])) if circles else np.pi*nominal_radius**2
    hsv = cv.cvtColor(cv.GaussianBlur(image, (0, 0), 2), cv.COLOR_BGR2HSV)
    chromatic = np.linalg.norm(lab[..., 1:]-128, axis=2) > 19
    selected = (remaining > 0) & chromatic
    regions = []
    if np.count_nonzero(selected) >= 100:
        pixels = lab[selected, 1:]
        sample = np.ascontiguousarray(pixels[::max(1, len(pixels)//6000)])
        cv.setRNGSeed(7)
        _, _, centers = cv.kmeans(sample, min(6, len(sample)), None,
            (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 50, .2), 4, cv.KMEANS_PP_CENTERS)
        nearest = np.argmin(np.stack([np.sum((lab[..., 1:]-c)**2, axis=2) for c in centers], axis=2), axis=2)
        groups = list(range(len(centers)))
        hues = []
        for i in range(len(centers)):
            values = hsv[..., 0][(nearest == i) & selected].astype(float)*np.pi/90
            hues.append(float(np.arctan2(np.mean(np.sin(values)), np.mean(np.cos(values)))*90/np.pi) % 180 if len(values) else 0.)
        for a, b in combinations(range(len(centers)), 2):
            difference = abs(hues[a]-hues[b])
            if min(difference, 180-difference) < 5:
                old, new = groups[b], groups[a]
                groups = [new if z == old else z for z in groups]
        for group in sorted(set(groups)):
            good = np.isin(nearest, [i for i, g in enumerate(groups) if g == group]) & selected
            good = cv.morphologyEx(np.uint8(good)*255, cv.MORPH_OPEN, kernel(.11*nominal_radius))
            for c in contours(good):
                part = np.zeros((h, w), np.uint8)
                cv.drawContours(part, [c], -1, 255, -1)
                part[good == 0] = 0
                area = np.count_nonzero(part)
                if area < .28*typical:
                    continue
                y, x = np.where(part > 0)
                if any(np.mean((x-xc)**2+(y-yc)**2 < r*r) > .82 for _, xc, yc, r in circles):
                    continue
                regions.append([part, area, float(np.mean(x)), float(np.mean(y)), "color"])
    extensions = []
    for region in regions:
        part, area, x, y, _ = region
        mean_ab = np.median(lab[part > 0, 1:], axis=0)
        for index, ((_, xc, yc, radius), target) in enumerate(zip(circles, targets), 2):
            if np.linalg.norm(mean_ab-target[1:]) < 18 and np.hypot(x-xc, y-yc) < 1.7*radius:
                extensions.append((index, part))
                region[4] = "extension"
                break
    white = np.uint8((remaining > 0) & (~chromatic))*255
    white = cv.morphologyEx(white, cv.MORPH_OPEN, kernel(.11*nominal_radius))
    for c in contours(white):
        part = np.zeros((h, w), np.uint8)
        cv.drawContours(part, [c], -1, 255, -1)
        part[white == 0] = 0
        area = np.count_nonzero(part)
        if area < .25*typical:
            continue
        yp, xp = np.where(part > 0)
        x, y = float(np.mean(xp)), float(np.mean(yp))
        if any(np.mean((xp-xc)**2+(yp-yc)**2 < r*r) > .82 for _, xc, yc, r in circles):
            continue
        pair, best = None, float("inf")
        for j, (_, a, xc, yc, kind) in enumerate(regions):
            distance = np.hypot(x-xc, y-yc)
            if kind != "extension" and a < typical*.9 and distance < 1.6*np.sqrt(max(area, a)) and distance < best:
                best, pair = distance, j
        if pair is None:
            regions.append([part, area, x, y, "white"])
        else:
            regions[pair][0] = cv.bitwise_or(regions[pair][0], part)
    next_label = len(circles)+2
    for region, area, x, y, kind in regions:
        if kind == "extension":
            continue
        distance = cv.distanceTransform(region, cv.DIST_L2, 5)
        markers[distance > .5*distance.max()] = next_label
        next_label += 1
    for index, region in extensions:
        distance = cv.distanceTransform(region, cv.DIST_L2, 5)
        markers[distance > .5*distance.max()] = index
    if next_label == 2:
        # No usable color/circle markers: preserve the group for manual review.
        cc = contours(foreground)
        return [(c, True, "unresolved") for c in cc if cv.contourArea(c) > cfg.min_area_fraction*h*w], {"marker_count": 0}
    cv.watershed(cv.bilateralFilter(image, 9, 50, 7), markers)
    found = []
    for index in range(2, next_label):
        cs = contours(np.uint8((markers == index) & (foreground > 0))*255)
        if not cs:
            continue
        c = max(cs, key=cv.contourArea)
        if cv.contourArea(c) >= cfg.min_area_fraction*h*w:
            found.append((c, True, "occluded"))
    return found, {"marker_count": next_label-2, "round_marker_count": len(circles)}


def segment_textured(image, cfg, refiner, splitter):
    mask, debug, info = foreground_masks(image)
    h, w = mask.shape
    candidates = [c for c in contours(mask) if cv.contourArea(c) >= cfg.min_area_fraction*h*w]
    giant = [c for c in candidates if cv.contourArea(c) > cfg.max_area_fraction*h*w]
    if giant:
        separate = [c for c in candidates if cv.contourArea(c) <= cfg.max_area_fraction*h*w]
        sizes = [min(cv.minAreaRect(c)[1])/2 for c in separate if cv.contourArea(c)/max(1, cv.contourArea(cv.convexHull(c))) > .9]
        radius = float(np.median(sizes)) if sizes else .09*min(h, w)
        found, markers = crowded_instances(image, mask, radius, cfg)
        info.update(markers)
        info["crowded_scene"] = True
        return found, debug, info
    features = texture_features(image)
    found = []
    for c in candidates:
        hull = cv.convexHull(c)
        area = cv.contourArea(hull)
        if area > cfg.max_area_fraction*h*w:
            continue
        if cv.contourArea(c)/max(1, area) < .6:
            continue
        refined, warning = refiner(features, hull, cfg)
        if refined is None or cv.contourArea(refined) < cfg.min_area_fraction*h*w:
            continue
        pieces, split = splitter(refined, image.shape, cfg)
        found.extend((part, split, "threshold") for part in pieces)
    info["crowded_scene"] = False
    return found, debug, info
