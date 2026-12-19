"""Reading a picture instead of drawing one: its colours and brightness, and where text would sit quietly on it."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .layout import CompositionError, _open_image


def analyze_image(path: Path,
                  region: tuple[int, int, int, int] | None = None) -> dict[str, Any]:
    """Measure brightness, color and edge-density of an image region.

    Lets a calling agent pick a contrasting text colour deterministically
    instead of "looking at the background" with a VLM and guessing.

    Returns:
        region           — actual region used (clipped to image bounds)
        size             — [w, h] of the analysed area
        brightness       — Rec. 709 luminance mean, 0.0..1.0
        brightness_std   — luminance standard deviation, 0.0..1.0
                           (>0.20 ≈ busy/uneven area)
        edge_density     — mean gradient magnitude, 0.0..1.0
                           (>0.10 ≈ many edges / fine detail)
        dominant_color   — most-frequent quantised colour as #rrggbb
        palette          — top-5 colours [["#rrggbb", fraction], ...]
        recommendation   — "light_text" | "dark_text"
                          | "midtone_uncertain_use_backdrop"
    """
    import numpy as np  # lazy — analyze is the only path that needs it

    img = _open_image(path, "image").convert("RGB")
    iw, ih = img.size

    if region is not None:
        rx, ry, rw, rh = region
        rx = max(0, min(int(rx), iw))
        ry = max(0, min(int(ry), ih))
        rw = max(1, min(int(rw), iw - rx))
        rh = max(1, min(int(rh), ih - ry))
        img = img.crop((rx, ry, rx + rw, ry + rh))
        actual_region = [rx, ry, rw, rh]
    else:
        actual_region = [0, 0, iw, ih]

    arr = np.asarray(img, dtype=np.float32)  # HxWx3
    if arr.size == 0:
        return {
            "region": actual_region, "size": list(img.size),
            "brightness": 0.0, "brightness_std": 0.0, "edge_density": 0.0,
            "dominant_color": "#000000", "palette": [],
            "recommendation": "midtone_uncertain_use_backdrop",
        }

    # Rec. 709 luminance, 0..1
    lum = (arr[:, :, 0] * 0.2126
           + arr[:, :, 1] * 0.7152
           + arr[:, :, 2] * 0.0722) / 255.0
    brightness = float(lum.mean())
    brightness_std = float(lum.std())

    # Edge density: |Δx| + |Δy| of luminance, mean (kept simple, ~Sobel-ish)
    if lum.shape[0] > 1 and lum.shape[1] > 1:
        gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
        gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
        edge_density = float(np.sqrt(gx * gx + gy * gy).mean())
    else:
        edge_density = 0.0

    # Dominant colour: quantise to 32-step bins per channel, count buckets.
    q = (arr.astype(np.uint16) // 32 * 32).astype(np.uint8)
    flat = q.reshape(-1, 3)
    # np.unique over rows
    unique, counts = np.unique(flat, axis=0, return_counts=True)
    order = np.argsort(counts)[::-1]
    total = int(counts.sum()) or 1
    palette: list[list[Any]] = []
    for idx in order[:5]:
        r, g, b = int(unique[idx][0]), int(unique[idx][1]), int(unique[idx][2])
        palette.append([f"#{r:02x}{g:02x}{b:02x}", round(float(counts[idx]) / total, 3)])
    dominant = palette[0][0] if palette else "#000000"

    if brightness < 0.40:
        recommendation = "light_text"
    elif brightness > 0.60:
        recommendation = "dark_text"
    else:
        recommendation = "midtone_uncertain_use_backdrop"

    # Homogeneity: 1.0 = perfectly uniform, 0.0 = maximally busy.
    # Derived from luminance std (smoothness) AND edge density (sharp detail)
    # so a clean gradient (high std, low edges) still scores reasonably well,
    # but a textured/noisy area (high std AND high edges) gets penalised.
    # Caps each component at typical worst-case (0.30 for std, 0.20 for edges)
    # so the score uses the full 0..1 range.
    std_norm = min(brightness_std / 0.30, 1.0)
    edge_norm = min(edge_density / 0.20, 1.0)
    busy = max(std_norm, edge_norm)  # worst of the two dominates
    homogeneity = round(1.0 - busy, 3)

    # Per-cell brightness (4x4 grid) — surfaces local dark/light patches
    # that the global mean hides. brightness_range > ~0.30 means a single
    # text colour will be unreadable in some sub-area regardless of the
    # aggregate recommendation; caller should add stroke/pill/gradient.
    lh, lw = lum.shape
    if lh >= 4 and lw >= 4:
        cell_h, cell_w = lh // 4, lw // 4
        cell_means: list[float] = []
        for cy in range(4):
            y0 = cy * cell_h
            y1 = lh if cy == 3 else (cy + 1) * cell_h
            for cx in range(4):
                x0 = cx * cell_w
                x1 = lw if cx == 3 else (cx + 1) * cell_w
                cell_means.append(float(lum[y0:y1, x0:x1].mean()))
        brightness_min = min(cell_means)
        brightness_max = max(cell_means)
    else:
        brightness_min = brightness
        brightness_max = brightness
    brightness_range = brightness_max - brightness_min

    # Sharpen recommendation when the area is mixed: if some cells need
    # light text and others need dark text, no flat colour works alone.
    if brightness_range > 0.30 and brightness_min < 0.40 and brightness_max > 0.60:
        recommendation = "mixed_use_stroke_or_pill"

    return {
        "region": actual_region,
        "size": [img.size[0], img.size[1]],
        "brightness": round(brightness, 3),
        "brightness_std": round(brightness_std, 3),
        "brightness_min": round(brightness_min, 3),
        "brightness_max": round(brightness_max, 3),
        "brightness_range": round(brightness_range, 3),
        "edge_density": round(edge_density, 3),
        "homogeneity": homogeneity,
        "dominant_color": dominant,
        "palette": palette,
        "recommendation": recommendation,
    }


def find_text_region(path: Path,
                     region_size: tuple[int, int],
                     prefer: str = "any",
                     max_candidates: int = 3) -> dict[str, Any]:
    """Find the most homogeneous rectangle of `region_size` to place text.

    Sliding-window search: scans the image with a coarse stride, computes
    homogeneity at each window, returns the top-N candidates sorted by
    homogeneity score. Each candidate includes its position, score, and
    a text-colour recommendation.

    `prefer`:
      - "any"          — search the whole image
      - "top_third"    — restrict to top 1/3 of the image
      - "bottom_third" — restrict to bottom 1/3 of the image
      - "top_half"     — restrict to top 1/2
      - "bottom_half"  — restrict to bottom 1/2
    """
    import numpy as np  # lazy

    img = _open_image(path, "image").convert("RGB")
    iw, ih = img.size
    rw, rh = region_size
    if rw <= 0 or rh <= 0 or rw > iw or rh > ih:
        raise CompositionError(
            f"region_size {region_size} must fit inside image {iw}x{ih}"
        )

    # Search bounds based on prefer
    y_min, y_max = 0, ih - rh
    if prefer == "top_third":
        y_max = max(0, ih // 3 - rh)
    elif prefer == "bottom_third":
        y_min = (ih * 2) // 3
        y_max = ih - rh
    elif prefer == "top_half":
        y_max = max(0, ih // 2 - rh)
    elif prefer == "bottom_half":
        y_min = ih // 2
        y_max = ih - rh
    elif prefer != "any":
        raise CompositionError(
            f"prefer must be one of any|top_third|bottom_third|top_half|bottom_half, got {prefer!r}"
        )
    y_min = min(y_min, max(0, ih - rh))
    y_max = max(y_max, y_min)

    # Coarse grid — ~16 candidates wide × ~16 tall maximum to keep cost down
    x_max = iw - rw
    stride_x = max(1, x_max // 16) if x_max > 0 else 1
    stride_y = max(1, (y_max - y_min) // 16) if (y_max - y_min) > 0 else 1

    # Precompute luminance once for fast region eval
    arr = np.asarray(img, dtype=np.float32)
    lum = (arr[:, :, 0] * 0.2126
           + arr[:, :, 1] * 0.7152
           + arr[:, :, 2] * 0.0722) / 255.0
    # Edge map once
    if lum.shape[0] > 1 and lum.shape[1] > 1:
        gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
        gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
        edges = np.sqrt(gx * gx + gy * gy)
    else:
        edges = np.zeros_like(lum)

    candidates: list[tuple[float, int, int, float, float, float, float, float]] = []
    for y in range(y_min, y_max + 1, stride_y):
        for x in range(0, x_max + 1, stride_x):
            crop_lum = lum[y:y + rh, x:x + rw]
            crop_edges = edges[y:y + rh, x:x + rw]
            br = float(crop_lum.mean())
            std = float(crop_lum.std())
            ed = float(crop_edges.mean())
            std_norm = min(std / 0.30, 1.0)
            edge_norm = min(ed / 0.20, 1.0)
            homogeneity = 1.0 - max(std_norm, edge_norm)
            # Per-cell brightness range (4x4) on the crop — flags mixed
            # dark/light areas a flat text colour can't survive.
            ch, cw = crop_lum.shape
            if ch >= 4 and cw >= 4:
                cy_step, cx_step = ch // 4, cw // 4
                cell_vals = [
                    float(crop_lum[
                        cy * cy_step: (ch if cy == 3 else (cy + 1) * cy_step),
                        cx * cx_step: (cw if cx == 3 else (cx + 1) * cx_step),
                    ].mean())
                    for cy in range(4) for cx in range(4)
                ]
                br_min = min(cell_vals)
                br_max = max(cell_vals)
            else:
                br_min = br_max = br
            candidates.append((homogeneity, x, y, br, std, ed, br_min, br_max))

    if not candidates:
        raise CompositionError("no candidate positions could be scanned")

    candidates.sort(reverse=True, key=lambda t: t[0])
    top: list[dict[str, Any]] = []
    for homogeneity, x, y, br, std, ed, br_min, br_max in candidates[:max_candidates]:
        br_range = br_max - br_min
        if br_range > 0.30 and br_min < 0.40 and br_max > 0.60:
            rec = "mixed_use_stroke_or_pill"
        elif br < 0.40:
            rec = "light_text"
        elif br > 0.60:
            rec = "dark_text"
        else:
            rec = "midtone_uncertain_use_backdrop"
        top.append({
            "region": [x, y, rw, rh],
            "homogeneity": round(homogeneity, 3),
            "brightness": round(br, 3),
            "brightness_std": round(std, 3),
            "brightness_min": round(br_min, 3),
            "brightness_max": round(br_max, 3),
            "brightness_range": round(br_range, 3),
            "edge_density": round(ed, 3),
            "recommendation": rec,
        })

    return {
        "image_size": [iw, ih],
        "search_size": [rw, rh],
        "prefer": prefer,
        "scanned": len(candidates),
        "best": top[0],
        "candidates": top,
    }
