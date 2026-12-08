#!/usr/bin/env python3
"""
CAD vs Real part presence checker
Author: Dhruv Kumar(23bce10117)

Given
  * a photo of the physical assembly (real image)
  * a render of the CAD model from the same view (CAD image)
  * a stencil mask rendered from the CAD model (pixel value -> part)
  * a JSON file mapping stencil values to part names
decide, for every part in the JSON, whether it is PRESENT or ABSENT in the
real image (or NOT_VISIBLE when the CAD view itself does not show the part),
and write highlighted CAD / real images plus a JSON report.

No training data is needed. Each part is checked with up to three cues:

  1. Outline support - the CAD mask tells us exactly where the outline of the
     part should be. A part that exists produces image edges that run along
     that outline, an empty surface does not. We measure the fraction of the
     outline that is backed by a real-image edge with matching orientation,
     allowing a small shift to absorb CAD-to-photo misalignment.
     Low score -> absent, high score -> present.
  2. Comparison with other copies - for a score in between (for example an
     empty bolt hole still gives some edges) the part is compared with the
     copies of the same part that were clearly found (5 washers, 4 bolts ...).
     If it does not look like them it is marked absent.
  3. Background test - a part that sticks out past the assembly's silhouette
     must not look like the scene background next to it.

Usage
-----
python part_checker.py --cad data/FG_00.png --mask data/Mask_00_00.bmp \
    --parts data/0000.json --real data/BG_00.png data/BG_00_TestImage.png \
    --out outputs
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Tunables (all relative to image / part size, none tied to a specific part)
# --------------------------------------------------------------------------
MIN_VISIBLE_FRAC = 1.2e-4   # part must cover >= this fraction of the image to be checkable
EDGE_SIGMA_FRAC = 1.0e-3    # gaussian sigma for gradients, as a fraction of image width
SEARCH_FRAC = 7.0e-3        # +/- shift searched for each part, fraction of image width
EDGE_ABSENT = 0.45          # outline support below this -> ABSENT, nothing is there
EDGE_CLEAR = 0.70           # outline support above this -> PRESENT, outline is clearly there
SIBLING_THRESHOLD = 0.80    # in between: must look this similar to the clearly present copies
SIBLING_AREA_RATIO = 2.5    # siblings must have comparable visible area
BG_BORDER_FRAC = 0.25       # cue 3 applies when this share of a part's surround is background
BG_THRESHOLD = 0.87         # similarity to the surrounding background above this -> ABSENT

PRESENT, ABSENT, NOT_VISIBLE = "PRESENT", "ABSENT", "NOT_VISIBLE"
COLORS = {PRESENT: (60, 200, 60), ABSENT: (40, 40, 235), NOT_VISIBLE: (160, 160, 160)}  # BGR


@dataclass
class Part:
    stencil: int
    name: str
    family: str
    area: int = 0                      # visible pixels of the main blob in the CAD view
    status: str = NOT_VISIBLE
    edge_score: float | None = None
    sibling_score: float | None = None
    background_score: float | None = None
    confidence: float | None = None
    reason: str = ""
    bbox: list[int] | None = None      # x, y, w, h in real-image pixels
    region: np.ndarray | None = field(default=None, repr=False)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_parts(json_path: Path) -> list[Part]:
    data = json.loads(json_path.read_text())
    entries = next(iter(data.values())) if isinstance(data, dict) else data
    parts = []
    for e in entries:
        name = e["Name"]
        # "large_washer_3" -> "large_washer", "hex nut ..._BRep_1.019" -> "hex nut ..._BRep_1"
        family = re.sub(r"[._ -]\d+$", "", name)
        parts.append(Part(int(e["StencilValue"]), name, family))
    return parts


def load_stencil(mask_path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Return a single-channel stencil image; picks the channel that carries the ids."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(mask_path)
    if mask.ndim == 3:
        ch = int(np.argmax([len(np.unique(mask[..., c][::8, ::8]))
                            for c in range(min(3, mask.shape[2]))]))
        mask = mask[..., ch]
    if mask.shape[:2] != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask


def main_blob(stencil: np.ndarray, value: int) -> tuple[np.ndarray | None, int]:
    """Largest connected blob of a stencil value (drops anti-aliasing speckle)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((stencil == value).astype(np.uint8), 8)
    if n < 2:
        return None, 0
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == i).astype(np.uint8), int(stats[i, cv2.CC_STAT_AREA])


# --------------------------------------------------------------------------
# Cue 1: outline support
# --------------------------------------------------------------------------
def outline_points(region: np.ndarray, max_points: int = 1500):
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=len)[:, 0, :].astype(np.float32)
    k = max(3, len(c) // 80)
    tangent = np.roll(c, -k, 0) - np.roll(c, k, 0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-6
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
    step = max(1, len(c) // max_points)
    return c[::step], normal[::step]


def outline_support(region, gx, gy, mag, tau, search, step):
    """Best fraction of the CAD outline backed by a real edge of matching orientation."""
    pts, nrm = outline_points(region)
    h, w = mag.shape
    best = (-1.0, 0, 0)
    for dy in range(-search, search + 1, step):
        for dx in range(-search, search + 1, step):
            x = np.clip((pts[:, 0] + dx).astype(np.int32), 0, w - 1)
            y = np.clip((pts[:, 1] + dy).astype(np.int32), 0, h - 1)
            m = mag[y, x]
            strength = np.minimum(m / tau, 1.0)
            aligned = np.abs(gx[y, x] * nrm[:, 0] + gy[y, x] * nrm[:, 1]) / (m + 1e-6)
            s = float((strength * aligned).mean())
            if s > best[0]:
                best = (s, dx, dy)
    return best


# --------------------------------------------------------------------------
# Cue 2: sibling consistency
# --------------------------------------------------------------------------
def appearance_hist(lab: np.ndarray, region: np.ndarray, erode: bool = True) -> list[np.ndarray]:
    k = int(0.08 * np.sqrt(region.sum())) | 1
    inner = cv2.erode(region, np.ones((k, k), np.uint8)) if erode else region
    px = lab[(inner if inner.any() else region) > 0].astype(np.float32)
    hists = [
        np.histogram(px[:, 0], 16, (0, 256))[0],   # lightness
        np.histogram(px[:, 1], 16, (96, 160))[0],  # green-red
        np.histogram(px[:, 2], 16, (96, 160))[0],  # blue-yellow
    ]
    return [h / max(h.sum(), 1) for h in hists]


def sibling_similarity(hists: dict[int, list[np.ndarray]], me: int, siblings: list[int]) -> float:
    sims = []
    for ch in range(3):
        med = np.median([hists[s][ch] for s in siblings], axis=0)
        med = med / max(med.sum(), 1e-9)
        sims.append(float(np.sqrt(hists[me][ch] * med).sum()))  # Bhattacharyya coefficient
    return float(np.mean(sims))


# --------------------------------------------------------------------------
# Cue 3: "it is just background"
# --------------------------------------------------------------------------
def background_similarity(lab, region, stencil, hist_me):
    """For a part that sticks out past the object's silhouette: how much does the photo
    inside the part look like the scene background right next to it? (None if n/a)"""
    w = int(np.sqrt(region.sum())) | 1
    ring = cv2.dilate(region, np.ones((w, w), np.uint8)) - region
    bg = (ring > 0) & (stencil == 0)
    if bg.sum() < BG_BORDER_FRAC * ring.sum():
        return None
    hist_bg = appearance_hist(lab, bg.astype(np.uint8), erode=False)
    return float(min(np.sqrt(a * b).sum() for a, b in zip(hist_me, hist_bg)))


# --------------------------------------------------------------------------
# Main check
# --------------------------------------------------------------------------
def check_parts(real_bgr: np.ndarray, stencil: np.ndarray, parts: list[Part]) -> list[Part]:
    h, w = stencil.shape
    min_area = MIN_VISIBLE_FRAC * h * w
    sigma = max(1.0, EDGE_SIGMA_FRAC * w)
    search = int(round(SEARCH_FRAC * w))
    step = max(1, search // 7)

    gray = cv2.GaussianBlur(cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32),
                            (0, 0), sigma)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    # "strong edge" reference: 90th percentile of gradient magnitude on the object itself
    # (the stencil footprint), so a busy or plain background does not change the scale.
    tau = float(np.percentile(mag[stencil > 0], 90)) + 1e-6
    lab = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2LAB)

    out = [Part(p.stencil, p.name, p.family) for p in parts]
    visible: list[Part] = []
    for p in out:
        region, area = main_blob(stencil, p.stencil)
        p.area = area
        if region is None or area < min_area:
            p.reason = ("not rendered in this CAD view" if area == 0
                        else "hidden/occluded in this CAD view (only a few stray pixels)")
            continue
        p.region = region
        p.bbox = list(cv2.boundingRect(region))
        visible.append(p)

    hists = {p.stencil: appearance_hist(lab, p.region) for p in visible}

    # pass 1: outline support and background test for every visible part
    for p in visible:
        p.edge_score, _, _ = outline_support(p.region, gx, gy, mag, tau, search, step)
        p.background_score = background_similarity(lab, p.region, stencil, hists[p.stencil])

    is_background = lambda q: q.background_score is not None and q.background_score > BG_THRESHOLD

    # pass 2: decide
    for p in visible:
        # anchors = other copies of this part whose outline is clearly there. They show what
        # this part really looks like in this photo, under this lighting.
        anchors = [q.stencil for q in visible
                   if q is not p and q.family == p.family and q.edge_score >= EDGE_CLEAR
                   and not is_background(q)
                   and 1 / SIBLING_AREA_RATIO <= q.area / p.area <= SIBLING_AREA_RATIO]
        if anchors:
            p.sibling_score = sibling_similarity(hists, p.stencil, anchors)
        e = p.edge_score
        if is_background(p):
            p.status = ABSENT
            p.reason = "the photo shows scene background where this part should stick out"
            margin = (p.background_score - BG_THRESHOLD) / (1 - BG_THRESHOLD)
        elif e < EDGE_ABSENT:
            p.status = ABSENT
            p.reason = "no image edges along the expected outline (surface is blank there)"
            margin = (EDGE_ABSENT - e) / EDGE_ABSENT
        elif e >= EDGE_CLEAR:
            p.status = PRESENT
            p.reason = "outline of the part is clearly visible in the photo"
            margin = (e - EDGE_CLEAR) / (1 - EDGE_CLEAR)
        elif p.sibling_score is None:
            p.status = PRESENT
            p.reason = ("outline is only partly visible and there is no similar part to "
                        "compare with (weak evidence)")
            margin = 0.0
        elif p.sibling_score >= SIBLING_THRESHOLD:
            p.status = PRESENT
            p.reason = "outline is partly visible and it looks like the other copies of this part"
            margin = (p.sibling_score - SIBLING_THRESHOLD) / (1 - SIBLING_THRESHOLD)
        else:
            p.status = ABSENT
            p.reason = "something is there, but it does not look like the other copies of this part"
            margin = (SIBLING_THRESHOLD - p.sibling_score) / SIBLING_THRESHOLD
        p.confidence = round(0.5 + 0.5 * min(1.0, max(0.0, margin)), 2)
        p.edge_score = round(float(e), 3)
        if p.sibling_score is not None:
            p.sibling_score = round(p.sibling_score, 3)
        if p.background_score is not None:
            p.background_score = round(p.background_score, 3)
    return out


# --------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------
def highlight(image: np.ndarray, parts: list[Part], statuses: tuple[str, ...]) -> np.ndarray:
    vis = image.copy()
    h, w = vis.shape[:2]
    thick = max(2, w // 600)
    # big parts first so small ones are drawn on top; the largest part gets outline only
    todo = sorted([p for p in parts if p.region is not None and p.status in statuses],
                  key=lambda p: -p.area)
    for i, p in enumerate(todo):
        color = COLORS[p.status]
        contours, _ = cv2.findContours(p.region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not (i == 0 and p.area > 0.05 * h * w):
            overlay = vis.copy()
            cv2.drawContours(overlay, contours, -1, color, cv2.FILLED)
            vis = cv2.addWeighted(overlay, 0.40, vis, 0.60, 0)
        cv2.drawContours(vis, contours, -1, color, thick)
    scale = w / 2200
    for p in todo:
        x, y, bw, bh = p.bbox
        text = str(p.stencil)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        if p.area > 0.05 * h * w:
            org = (x + 3 * thick, y + bh - 3 * thick)
        else:
            # label sits just above the top-left corner of the part so that a washer and the
            # bolt head on top of it do not print their ids over each other
            org = (x, max(th + 2, y - 2 * thick))
        cv2.putText(vis, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick * 3,
                    cv2.LINE_AA)
        cv2.putText(vis, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick,
                    cv2.LINE_AA)
    return vis


def titled(img: np.ndarray, title: str, width: int) -> np.ndarray:
    img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])),
                     interpolation=cv2.INTER_AREA)
    bar = np.full((54, width, 3), 32, np.uint8)
    cv2.putText(bar, title, (16, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2,
                cv2.LINE_AA)
    return np.vstack([bar, img])


def legend(parts: list[Part], height: int, width: int = 760) -> np.ndarray:
    pane = np.full((height, width, 3), 250, np.uint8)
    y = 40
    counts = {s: sum(p.status == s for p in parts) for s in (PRESENT, ABSENT, NOT_VISIBLE)}
    cv2.putText(pane, f"Parts: {len(parts)}  present {counts[PRESENT]}  absent {counts[ABSENT]}  "
                      f"not visible {counts[NOT_VISIBLE]}", (16, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (20, 20, 20), 2, cv2.LINE_AA)
    y += 16
    order = {ABSENT: 0, PRESENT: 1, NOT_VISIBLE: 2}
    rows = sorted(parts, key=lambda p: (order[p.status], p.stencil))
    line = min(30, (height - y - 10) // max(1, len(rows)))
    fs = 0.5 if line >= 26 else 0.42
    for p in rows:
        y += line
        cv2.rectangle(pane, (16, y - 14), (32, y + 2), COLORS[p.status], cv2.FILLED)
        scores = ""
        if p.edge_score is not None:
            scores = f"  edge {p.edge_score:.2f}"
            if p.sibling_score is not None:
                scores += f"  sib {p.sibling_score:.2f}"
            if p.background_score is not None:
                scores += f"  bg {p.background_score:.2f}"
        name = p.name if len(p.name) <= 34 else p.name[:14] + ".." + p.name[-18:]
        cv2.putText(pane, f"{p.stencil:>2} {name}", (42, y), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(pane, f"{p.status}{scores}", (410, y), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (20, 20, 20), 1, cv2.LINE_AA)
    return pane


def render_panel(cad, real, parts, pane_w=1100):
    cad_p = titled(highlight(cad, parts, (PRESENT,)), "CAD - parts found in the real image", pane_w)
    real_p = titled(highlight(real, parts, (PRESENT,)), "REAL - parts present (green)", pane_w)
    cad_a = titled(highlight(cad, parts, (ABSENT,)), "CAD - parts missing from the real image",
                   pane_w)
    real_a = titled(highlight(real, parts, (ABSENT,)),
                    "REAL - where the absent parts should be (red)", pane_w)
    grid = np.vstack([np.hstack([cad_p, real_p]), np.hstack([cad_a, real_a])])
    return np.hstack([grid, legend(parts, grid.shape[0])])


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def run(cad_path: Path, mask_path: Path, parts_path: Path, real_paths: list[Path], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    cad = cv2.imread(str(cad_path), cv2.IMREAD_COLOR)
    if cad is None:
        raise FileNotFoundError(cad_path)
    stencil = load_stencil(mask_path, cad.shape[:2])
    parts = load_parts(parts_path)

    for real_path in real_paths:
        real = cv2.imread(str(real_path), cv2.IMREAD_COLOR)
        if real is None:
            raise FileNotFoundError(real_path)
        if real.shape[:2] != cad.shape[:2]:
            real = cv2.resize(real, (cad.shape[1], cad.shape[0]), interpolation=cv2.INTER_AREA)
        result = check_parts(real, stencil, parts)

        stem = real_path.stem
        cv2.imwrite(str(out_dir / f"{stem}_result.jpg"), render_panel(cad, real, result),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        report = {
            "real_image": real_path.name, "cad_image": cad_path.name, "mask": mask_path.name,
            "summary": {s.lower(): [p.name for p in result if p.status == s]
                        for s in (PRESENT, ABSENT, NOT_VISIBLE)},
            "parts": [{k: v for k, v in asdict(p).items() if k not in ("region", "family")}
                      for p in result],
        }
        (out_dir / f"{stem}_report.json").write_text(json.dumps(report, indent=2))

        print(f"\n=== {real_path.name} ===")
        print(f"{'id':>3} {'part':<44} {'status':<12} {'edge':>5} {'sib':>5} {'bg':>5} {'conf':>5}")
        for p in result:
            f = lambda v: "  -  " if v is None else f"{v:5.2f}"
            print(f"{p.stencil:>3} {p.name:<44} {p.status:<12} {f(p.edge_score)} "
                  f"{f(p.sibling_score)} {f(p.background_score)} {f(p.confidence)}")
        absent = [p.name for p in result if p.status == ABSENT]
        print("ABSENT:", ", ".join(absent) if absent else "none - every visible part was found")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cad", required=True, type=Path, help="CAD render")
    ap.add_argument("--mask", required=True, type=Path,
                    help="stencil mask rendered from the CAD model")
    ap.add_argument("--parts", required=True, type=Path,
                    help="JSON mapping part names to stencil values")
    ap.add_argument("--real", required=True, type=Path, nargs="+",
                    help="one or more real photos to check")
    ap.add_argument("--out", default=Path("outputs"), type=Path)
    a = ap.parse_args()
    run(a.cad, a.mask, a.parts, a.real, a.out)
