"""Rect, gradient and vignette layers, and how a layer is blended onto the canvas."""
from __future__ import annotations

import math
from typing import Any

from PIL import Image, ImageChops, ImageDraw

from .layout import CompositionError, _coerce_num, _parse_color, _resolve_rect


def _render_rect_layer(layer: dict, canvas_size: tuple[int, int]) -> tuple[Image.Image, tuple[int, int]]:
    x, y, w, h = _resolve_rect(layer.get("rect"), layer.get("position"), layer.get("size"), canvas_size)
    if w <= 0 or h <= 0:
        raise CompositionError(f"rect must have positive size: ({w}, {h})")
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    fill = _parse_color(layer.get("fill", "#00000000")) if layer.get("fill") else None
    radius = int(_coerce_num(layer.get("radius"), 0))
    border = layer.get("border")
    if not isinstance(border, dict):
        border = {}
    border_w = int(_coerce_num(border.get("width"), 0))
    border_color = _parse_color(border.get("color", "#000000")) if border_w else None
    if radius > 0:
        draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius,
                               fill=fill, outline=border_color, width=border_w)
    else:
        draw.rectangle((0, 0, w - 1, h - 1),
                       fill=fill, outline=border_color, width=border_w)
    return img, (x, y)


def _render_gradient_layer(layer: dict, canvas_size: tuple[int, int]) -> tuple[Image.Image, tuple[int, int]]:
    x, y, w, h = _resolve_rect(layer.get("rect"), layer.get("position"), layer.get("size"), canvas_size)
    if w <= 0 or h <= 0:
        raise CompositionError(f"gradient must have positive size: ({w}, {h})")

    # Backward-friendly: accept "from"/"to" too
    colors = layer.get("colors")
    if colors is None:
        if "from" in layer and "to" in layer:
            colors = [layer["from"], layer["to"]]
        else:
            raise CompositionError("gradient: provide 'colors' (list) or 'from'+'to'")
    if not isinstance(colors, list) or len(colors) < 2:
        raise CompositionError("gradient.colors needs at least 2 colors")
    parsed = [_parse_color(c) for c in colors]
    n = len(parsed)
    stops = layer.get("stops")
    if stops is None:
        stops = [i / (n - 1) for i in range(n)]
    if len(stops) != n:
        raise CompositionError("gradient.stops length must match colors length")

    direction = layer.get("direction", "bottom")
    angle_deg = _direction_to_angle(direction)
    rad = math.radians(angle_deg)
    dx, dy = math.cos(rad), math.sin(rad)

    # Project each pixel along (dx, dy); normalize to [0, 1]
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    pixels = img.load()
    assert pixels is not None  # `Image.new("RGBA", ...).load()` always returns a buffer

    # Compute projection range over the rect corners
    corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    projections = [px * dx + py * dy for px, py in corners]
    p_min, p_max = min(projections), max(projections)
    span = (p_max - p_min) or 1.0

    for py in range(h):
        for px in range(w):
            t = (px * dx + py * dy - p_min) / span
            pixels[px, py] = _interpolate_gradient(parsed, stops, t)
    return img, (x, y)


def _direction_to_angle(direction: Any) -> float:
    """Direction → angle in degrees (0° = +x / right, 90° = +y / down)."""
    if isinstance(direction, (int, float)):
        return float(direction)
    mapping = {
        "right": 0, "bottom_right": 45, "bottom": 90, "bottom_left": 135,
        "left": 180, "top_left": 225, "top": 270, "top_right": 315,
    }
    if direction in mapping:
        return float(mapping[direction])
    raise CompositionError(f"unknown gradient direction: {direction!r}")


def _interpolate_gradient(colors: list[tuple[int, int, int, int]],
                          stops: list[float], t: float) -> tuple[int, int, int, int]:
    if t <= stops[0]:
        return colors[0]
    if t >= stops[-1]:
        return colors[-1]
    for i in range(len(stops) - 1):
        s0, s1 = stops[i], stops[i + 1]
        if s0 <= t <= s1:
            local = (t - s0) / (s1 - s0) if s1 > s0 else 0.0
            c0, c1 = colors[i], colors[i + 1]
            return (
                int(c0[0] + (c1[0] - c0[0]) * local),
                int(c0[1] + (c1[1] - c0[1]) * local),
                int(c0[2] + (c1[2] - c0[2]) * local),
                int(c0[3] + (c1[3] - c0[3]) * local),
            )
    return colors[-1]


def _render_vignette_layer(layer: dict, canvas_size: tuple[int, int]) -> tuple[Image.Image, tuple[int, int]]:
    strength = float(_coerce_num(layer.get("strength"), 0.3))
    color = _parse_color(layer.get("color", "#000000"))
    cw, ch = canvas_size
    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    pixels = img.load()
    assert pixels is not None  # `Image.new("RGBA", ...).load()` always returns a buffer
    cx, cy = cw / 2, ch / 2
    max_d = math.hypot(cx, cy)
    for y in range(ch):
        for x in range(cw):
            d = math.hypot(x - cx, y - cy) / max_d  # 0 center → 1 corner
            a = max(0.0, min(1.0, (d - 0.4) / 0.6)) * strength
            pixels[x, y] = (color[0], color[1], color[2], int(255 * a))
    return img, (0, 0)


def _apply_blend(base: Image.Image, layer: Image.Image, pos: tuple[int, int],
                 mode: str) -> Image.Image:
    """Apply blend modes (multiply/screen/overlay) for the layer onto base.

    Falls back to simple alpha composite for the non-overlapping region.
    """
    # Build a full-canvas layer with the small layer pasted at pos
    full = Image.new("RGBA", base.size, (0, 0, 0, 0))
    full.alpha_composite(layer, dest=pos)
    base_rgb = base.convert("RGB")
    layer_rgb = full.convert("RGB")
    if mode == "multiply":
        blended = ImageChops.multiply(base_rgb, layer_rgb)
    elif mode == "screen":
        blended = ImageChops.screen(base_rgb, layer_rgb)
    elif mode == "overlay":
        # Pillow doesn't ship overlay → implement: a<0.5 -> 2ab, else 1-2(1-a)(1-b)
        blended = _overlay(base_rgb, layer_rgb)
    else:
        return base
    # Use layer alpha as the blend mask so non-covered base stays as-is
    mask = full.split()[3]
    out_rgb = Image.composite(blended, base_rgb, mask)
    out = out_rgb.convert("RGBA")
    # Preserve base alpha
    out.putalpha(ImageChops.lighter(base.split()[3], mask))
    return out


def _overlay(a: Image.Image, b: Image.Image) -> Image.Image:
    """Per-channel overlay: multiply where base<128, screen otherwise."""
    mult = ImageChops.multiply(a, b)
    scr = ImageChops.screen(a, b)
    bands = []
    for base_band, mult_band, scr_band in zip(a.split(), mult.split(), scr.split()):
        mask = base_band.point(lambda v: 255 if v >= 128 else 0)
        bands.append(Image.composite(scr_band, mult_band, mask))
    return Image.merge("RGB", bands)
