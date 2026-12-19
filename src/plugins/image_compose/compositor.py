"""Layered image composition built on Pillow: compose() draws a spec's layers in order.

Layer types: image, text, rect, gradient, svg, vignette, canvas.
SVG support is optional (lazy import of svglib + reportlab; drawing needs
reportlab's cairo backend from requirements/optional.txt).

This module holds the entry point, the per-layer dispatch and the overlap and
overflow warnings. The rest sits beside it:

    layout        the error, the pixel cap, sizes, colours, positions
    typefaces     bundled and system fonts
    image_layer   image layers and the background cutout
    text_layer    text layers
    shape_layers  rect, gradient and vignette layers, blending
    svg_layer     svg layers and the backend check
    canvas_layer  canvas layers (canvas.render_canvas does the drawing)
    analysis      analyze_image and find_text_region
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PIL import Image

from .canvas_layer import _render_canvas_layer
from .image_layer import _render_image_layer
from .layout import (
    DEFAULT_SIZE,
    CompositionError,
    _coerce_num,
    _guess_format,
    _new_canvas,
    _parse_size,
)
from .shape_layers import (
    _apply_blend,
    _render_gradient_layer,
    _render_rect_layer,
    _render_vignette_layer,
)
from .svg_layer import _render_svg_layer
from .text_layer import _render_text_layer

logger = logging.getLogger(__name__)

LAYER_TYPES = {"image", "text", "rect", "gradient", "svg", "vignette", "canvas"}
BLEND_MODES = {"normal", "multiply", "screen", "overlay"}


# ── Top-level entry point ─────────────────────────────────────────────────

def compose(spec: dict, output_path: Path, fonts_dir: Path,
            font_aliases: dict[str, str], project_root: Path,
            layers_dir: Path | None = None,
            overlap_check_enabled: bool = True,
            overlap_min_gap_px: int = 30,
            canvas_opts: dict | None = None) -> dict:
    """Render `spec` to `output_path`. Returns a small metadata dict.

    If `layers_dir` is given, each layer is additionally saved there as a
    standalone transparent PNG (`layer_{NN}_{type}.png`) — useful for
    re-editing or for series covers that reuse individual layers.

    `canvas_opts`: browser, browser_args and timeout for canvas layers
    (canvas.render_canvas); omitted, the browser is looked for.
    """
    if not isinstance(spec, dict):
        raise CompositionError("spec must be an object")

    size = _parse_size(spec.get("size") or DEFAULT_SIZE)
    bg = spec.get("background", "transparent")
    canvas = _new_canvas(size, bg)

    warnings: list[str] = []
    layers = spec.get("layers") or []
    if not isinstance(layers, list):
        raise CompositionError("layers must be an array")

    # Each entry: (placed_layer_image, top_left_pos, cleaned_type)
    layer_exports: list[tuple[Image.Image, tuple[int, int], str]] | None = (
        [] if layers_dir is not None else None
    )
    # Placed BBoxes (idx, type, x, y, w, h) — used for inter-layer overlap
    # detection after the render loop. We track ALL layers and filter at
    # check-time so the check can target text/svg pairs without recomputing.
    placed_bboxes: list[tuple[int, str, int, int, int, int]] = []

    rendered = 0
    for idx, layer in enumerate(layers):
        ltype = (layer or {}).get("type", "?") if isinstance(layer, dict) else "?"
        try:
            canvas = _render_layer(
                canvas, layer, size, fonts_dir, font_aliases, project_root,
                warnings, layer_index=idx, layer_exports=layer_exports,
                placed_bboxes=placed_bboxes, canvas_opts=canvas_opts,
            )
            rendered += 1
        except CompositionError as e:
            raise CompositionError(f"layer {idx} ({ltype}): {e}") from e
        except Exception as e:
            raise CompositionError(f"layer {idx} ({ltype}): {e}") from e

    if overlap_check_enabled:
        _check_layer_overlaps(placed_bboxes, warnings, overlap_min_gap_px)

    fmt = (spec.get("format") or _guess_format(output_path) or "png").lower()
    if fmt not in {"png", "webp", "jpeg", "jpg"}:
        raise CompositionError(f"unsupported format: {fmt}")
    if fmt == "jpg":
        fmt = "jpeg"

    if fmt == "jpeg" and canvas.mode == "RGBA":
        flat = Image.new("RGB", canvas.size, (255, 255, 255))
        flat.paste(canvas, mask=canvas.split()[3])
        canvas = flat

    save_kwargs: dict[str, Any] = {}
    quality = int(spec.get("quality", 95))
    if fmt == "webp":
        save_kwargs.update(quality=quality, method=6)
    elif fmt == "jpeg":
        save_kwargs.update(quality=quality, optimize=True)
    elif fmt == "png":
        save_kwargs["optimize"] = True

    canvas.save(output_path, format=fmt.upper(), **save_kwargs)

    # Per-layer PNG export
    saved_layers: list[str] = []
    if layers_dir is not None and layer_exports:
        layers_dir.mkdir(parents=True, exist_ok=True)
        # Clear stale layer_*.png from earlier (re-)composition runs so the
        # directory always reflects exactly this composition — otherwise a
        # dropped layer (e.g. a gradient removed on re-compose) leaves an
        # orphan file behind and misrepresents the final cover.
        for stale in layers_dir.glob("layer_*.png"):
            try:
                stale.unlink()
            except OSError:
                pass
        for i, (limg, lpos, ltype) in enumerate(layer_exports):
            standalone = Image.new("RGBA", size, (0, 0, 0, 0))
            standalone.alpha_composite(limg, dest=lpos)
            lpath = layers_dir / f"layer_{i:02d}_{ltype}.png"
            standalone.save(lpath, format="PNG", optimize=True)
            saved_layers.append(str(lpath))

    return {
        "size": list(size),
        "format": fmt,
        "bytes": output_path.stat().st_size,
        "layers_rendered": rendered,
        "warnings": warnings,
        "layer_files": saved_layers,
    }


# ── Layer dispatcher ──────────────────────────────────────────────────────

# Layer types that legitimately fill or exceed the canvas — we don't warn for
# these even if they extend beyond the canvas (it's their job).
_FULL_CANVAS_TYPES = frozenset({"vignette"})


# Layer types that are eligible for the inter-layer overlap check.
# We care about text and SVG specifically because cover_artist's 30-px-gap
# rule targets these (they are the foreground decorations a reader needs to
# parse separately). Image / gradient / vignette / rect are background-style
# and intentionally overlap text+SVG.
_OVERLAP_CHECKED_TYPES = {"text", "svg"}


def _check_layer_overlaps(placed_bboxes: list[tuple[int, str, int, int, int, int]],
                          warnings: list[str],
                          min_gap_px: int = 30) -> None:
    """Warn about text/SVG layer pairs that overlap or sit closer than `min_gap_px`.

    Distinguishes three failure modes per pair:
      - hard overlap: both X and Y ranges intersect → the layers physically
        cover each other in the composite
      - vertically stacked too close: Y-overlap, X-gap < min_gap_px
      - horizontally placed too close: X-overlap, Y-gap < min_gap_px

    Diagonally separated pairs (both gaps positive) never warn — corner
    proximity is normal for adjacent layout zones.
    """
    relevant = [b for b in placed_bboxes if b[1] in _OVERLAP_CHECKED_TYPES]
    for i in range(len(relevant)):
        a_idx, a_type, ax, ay, aw, ah = relevant[i]
        for j in range(i + 1, len(relevant)):
            b_idx, b_type, bx, by, bw, bh = relevant[j]
            # Negative gap = ranges overlap; positive = clearance between BBoxes.
            gap_x = max(ax, bx) - min(ax + aw, bx + bw)
            gap_y = max(ay, by) - min(ay + ah, by + bh)
            if gap_x < 0 and gap_y < 0:
                # Hard overlap — intersection has positive area.
                overlap_w, overlap_h = -gap_x, -gap_y
                warnings.append(
                    f"layers {a_idx} ({a_type}) and {b_idx} ({b_type}) overlap by "
                    f"{overlap_w}x{overlap_h}px. BBoxes: ({ax},{ay},{aw}x{ah}) vs "
                    f"({bx},{by},{bw}x{bh}). Required gap: {min_gap_px}px."
                )
            elif gap_x < 0 and 0 <= gap_y < min_gap_px:
                warnings.append(
                    f"layers {a_idx} ({a_type}) and {b_idx} ({b_type}) stacked too "
                    f"close vertically: gap {gap_y}px (required: {min_gap_px}px). "
                    f"BBoxes: ({ax},{ay},{aw}x{ah}) vs ({bx},{by},{bw}x{bh})."
                )
            elif gap_y < 0 and 0 <= gap_x < min_gap_px:
                warnings.append(
                    f"layers {a_idx} ({a_type}) and {b_idx} ({b_type}) placed too "
                    f"close horizontally: gap {gap_x}px (required: {min_gap_px}px). "
                    f"BBoxes: ({ax},{ay},{aw}x{ah}) vs ({bx},{by},{bw}x{bh})."
                )


def _check_canvas_overflow(layer_index: int, layer_type: str,
                            pos: tuple[int, int], layer_size: tuple[int, int],
                            canvas_size: tuple[int, int],
                            warnings: list[str]) -> None:
    """Append a warning if the layer's bounding box leaves the canvas.

    Skipped for full-canvas layers (vignette) and for `image` layers using
    `fit=cover/contain/stretch` to canvas size (those are intended full-bleed).
    """
    if layer_type in _FULL_CANVAS_TYPES:
        return
    x, y = pos
    w, h = layer_size
    cw, ch = canvas_size
    over: list[str] = []
    if x < 0:
        over.append(f"left by {-x}px")
    if y < 0:
        over.append(f"top by {-y}px")
    if x + w > cw:
        over.append(f"right by {x + w - cw}px")
    if y + h > ch:
        over.append(f"bottom by {y + h - ch}px")
    if over:
        warnings.append(
            f"layer {layer_index} ({layer_type}) extends beyond canvas: "
            + ", ".join(over)
            + f". Layer size {w}x{h} at top-left ({x},{y}); canvas {cw}x{ch}."
        )


def _render_layer(base: Image.Image, layer: Any, canvas_size: tuple[int, int],
                  fonts_dir: Path, font_aliases: dict[str, str],
                  project_root: Path, warnings: list[str],
                  layer_index: int = 0,
                  layer_exports: list | None = None,
                  placed_bboxes: list | None = None,
                  canvas_opts: dict | None = None) -> Image.Image:
    if not isinstance(layer, dict):
        raise CompositionError("layer must be an object")
    t = layer.get("type")
    # Tolerate LLM sloppiness: a type like "text,uppercase:true" or "text "
    # gets reduced to its leading bare word.
    if isinstance(t, str) and t not in LAYER_TYPES:
        cleaned = t.split(",")[0].split()[0].strip().lower() if t.strip() else t
        if cleaned in LAYER_TYPES and cleaned != t:
            warnings.append(
                f"layer {layer_index}: type {t!r} had trailing junk — used {cleaned!r}. "
                f"Layer attributes belong as separate keys, not inside 'type'."
            )
            t = cleaned
    if t not in LAYER_TYPES:
        raise CompositionError(
            f"unknown layer type {t!r}. Allowed: {sorted(LAYER_TYPES)}. "
            f"Each layer is an object like {{\"type\": \"text\", \"text\": \"...\"}} — "
            f"put attributes as separate keys, never inside 'type'."
        )

    if t == "image":
        layer_img, pos = _render_image_layer(layer, canvas_size, project_root)
    elif t == "text":
        layer_img, pos = _render_text_layer(layer, canvas_size, fonts_dir, font_aliases, warnings)
    elif t == "rect":
        layer_img, pos = _render_rect_layer(layer, canvas_size)
    elif t == "gradient":
        layer_img, pos = _render_gradient_layer(layer, canvas_size)
    elif t == "svg":
        layer_img, pos = _render_svg_layer(layer, canvas_size)
    elif t == "vignette":
        layer_img, pos = _render_vignette_layer(layer, canvas_size)
    elif t == "canvas":
        layer_img, pos = _render_canvas_layer(layer, canvas_size, project_root, fonts_dir,
                                              font_aliases, canvas_opts or {})
    else:  # pragma: no cover - guarded above
        raise CompositionError(f"unknown layer type: {t}")

    # Rotation (around the layer's own center)
    rotation = float(layer.get("rotation", 0))
    if rotation:
        before_w, before_h = layer_img.size
        layer_img = layer_img.rotate(-rotation, resample=Image.Resampling.BICUBIC, expand=True)
        after_w, after_h = layer_img.size
        pos = (pos[0] - (after_w - before_w) // 2, pos[1] - (after_h - before_h) // 2)

    # Canvas-overflow check — file is still rendered, but we surface the issue
    # so the calling agent can re-compose with adjusted size/position.
    _check_canvas_overflow(layer_index, t, pos, layer_img.size, canvas_size, warnings)

    # Opacity
    opacity = float(_coerce_num(layer.get("opacity"), 1.0))
    if not 0.0 <= opacity <= 1.0:
        raise CompositionError(f"opacity out of [0,1]: {opacity}")
    if opacity < 1.0:
        alpha = layer_img.split()[3].point(lambda v: int(v * opacity))
        layer_img.putalpha(alpha)

    # Capture the finished layer (post rotation+opacity) for per-layer export.
    if layer_exports is not None:
        layer_exports.append((layer_img.copy(), pos, t))

    # Record placed BBox for inter-layer overlap detection (after the loop).
    if placed_bboxes is not None:
        placed_bboxes.append((layer_index, t, pos[0], pos[1],
                              layer_img.size[0], layer_img.size[1]))

    # Blend
    blend = layer.get("blend_mode", "normal")
    if blend not in BLEND_MODES:
        raise CompositionError(f"unknown blend_mode: {blend}")
    if blend == "normal":
        base.alpha_composite(layer_img, dest=pos)
    else:
        base = _apply_blend(base, layer_img, pos, blend)
    return base
