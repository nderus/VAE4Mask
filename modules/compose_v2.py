"""Configurable synthetic-mask composition — rework of gen.py's generate_synthetic_masks.

Options:
  - numerosity:   n_cells (fixed, or sample from a distribution upstream)
  - centering:    place one COMPLETE cell at the patch centre (Matek-style); records its bbox so
                  the downstream classifier can evaluate ONLY the centred cell
  - overlap:      'none' (current behaviour) | 'allow' (permit up to max_overlap of a new cell's
                  area to land on existing cells) — real smears have touching/overlapping cells

Cell shapes come from any trained VAE (e.g. aml_vae for AML-specific morphology).
Returns (patch uint8 {0,255}, center_bbox|None).
"""
import os
import sys
import numpy as np

VAE4MASK = os.path.dirname(os.path.abspath(__file__))
if VAE4MASK not in sys.path:
    sys.path.insert(0, VAE4MASK)
import gen  # crop_object


def _sample_cells(vae_model, n, min_px=10):
    samples = vae_model.sample(n, binary=True).cpu().numpy()
    cells = []
    for s in samples:
        if s.sum() < min_px:
            continue
        cells.append(gen.crop_object(s[0]).astype(np.uint8))
    return cells


def _place(patch, m, y, x):
    """Paste cell m at top-left (y,x), allowing border overflow. Returns the clipped sub-region
    coords so the caller can do overlap checks."""
    size = patch.shape[0]
    ch, cw = m.shape
    y1, x1 = max(y, 0), max(x, 0)
    y2, x2 = min(y + ch, size), min(x + cw, size)
    my1, mx1 = max(0, -y), max(0, -x)
    my2, mx2 = my1 + (y2 - y1), mx1 + (x2 - x1)
    return (y1, y2, x1, x2), m[my1:my2, mx1:mx2]


def compose_patch(vae_model, n_cells, size=256, centered=False, overlap="none",
                  max_overlap=0.25, rng=None, max_tries=100):
    rng = rng or np.random.default_rng()
    patch = np.zeros((size, size), dtype=np.uint8)
    cells = _sample_cells(vae_model, max(1, n_cells))
    if not cells:
        return patch, None
    center_bbox = None
    rest = cells

    if centered:
        # pick the largest cell that fits the frame, place it centred & complete
        fit = [c for c in cells if c.shape[0] < size and c.shape[1] < size]
        c0 = max(fit, key=lambda c: c.shape[0] * c.shape[1]) if fit else cells[0]
        ch, cw = c0.shape
        y, x = size // 2 - ch // 2, size // 2 - cw // 2
        (y1, y2, x1, x2), sub = _place(patch, c0, y, x)
        patch[y1:y2, x1:x2] = np.maximum(patch[y1:y2, x1:x2], sub)
        center_bbox = (x1, y1, x2 - x1, y2 - y1)   # x,y,w,h
        rest = [c for c in cells if c is not c0]

    for m in rest:
        ch, cw = m.shape
        for _ in range(max_tries):
            y = rng.integers(-ch + 1, size - 1)
            x = rng.integers(-cw + 1, size - 1)
            (y1, y2, x1, x2), sub = _place(patch, m, y, x)
            if sub.size == 0:
                continue
            occ = patch[y1:y2, x1:x2]
            if overlap == "none":
                if occ[sub > 0].any():
                    continue
            elif overlap == "allow":
                frac = (occ[sub > 0] > 0).mean() if (sub > 0).any() else 1.0
                if frac > max_overlap:
                    continue
                # don't let a non-centred cell cover the centred one's core
                if centered and _covers_center(y1, y2, x1, x2, center_bbox):
                    continue
            patch[y1:y2, x1:x2] = np.maximum(patch[y1:y2, x1:x2], sub)
            break
    return (patch * 255).astype(np.uint8), center_bbox


def _covers_center(y1, y2, x1, x2, cb):
    if cb is None:
        return False
    cx, cy = cb[0] + cb[2] / 2, cb[1] + cb[3] / 2
    return y1 <= cy <= y2 and x1 <= cx <= x2


def central_component_bbox(binmask):
    """For a composed/painted patch (no stored bbox), return the bbox of the connected component
    nearest the centre — used to crop ONLY the centred cell at evaluation time."""
    import cv2
    n, lab, stats, cent = cv2.connectedComponentsWithStats((binmask > 0).astype(np.uint8), 8)
    if n <= 1:
        return None
    H, W = binmask.shape
    best, bd = None, 1e18
    for i in range(1, n):
        d = (cent[i][0] - W / 2) ** 2 + (cent[i][1] - H / 2) ** 2
        if d < bd:
            bd, best = d, i
    x, y, w, h, _ = stats[best]
    return (int(x), int(y), int(w), int(h))
