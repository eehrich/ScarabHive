"""The spec's own vocabulary: the error, the pixel cap, sizes, colours, numbers and where a layer sits on the canvas."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PIL import Image

from agent_system.utils.path_sandbox import remote_outside

DEFAULT_SIZE = (1024, 1536)  # 2:3 portrait book cover


# Largest picture any step may hold: the canvas cap, applied to every
# decoded source and every layer the spec sizes. Pillow's own bomb guard
# only warns up to twice its 89 Mpx default, and a layer's size is not
# decoded at all -- rect [0,0,100000,100000] would allocate 40 GB.
MAX_PIXELS = 8192 * 8192


ANCHORS = {
    "top_left": (0.0, 0.0), "top_center": (0.5, 0.0), "top_right": (1.0, 0.0),
    "center_left": (0.0, 0.5), "center": (0.5, 0.5), "center_right": (1.0, 0.5),
    "bottom_left": (0.0, 1.0), "bottom_center": (0.5, 1.0), "bottom_right": (1.0, 1.0),
}


class CompositionError(Exception):
    """Raised on any user-facing composition error (bad spec, missing asset, ...)."""


def check_local(value: str, what: str, roots: tuple[Path, ...] | list[Path] = ()) -> None:
    """Refuse a host or device path (\\\\host\\share, //host/share) on its text,
    before anything touches it: resolving or opening one makes Windows sign in
    to that host with the user's credentials."""
    if remote_outside(str(value), Path.cwd(), roots):
        raise CompositionError(f"{what} {value} is a network or device path")


def _check_pixels(w: int, h: int, what: str) -> None:
    if w * h > MAX_PIXELS:
        raise CompositionError(f"{what} {w}x{h} is too large (max {MAX_PIXELS} pixels)")


def _open_image(fp: Any, what: str) -> Image.Image:
    """Image.open reads only the header; refuse an oversized picture before
    it is decoded."""
    img = Image.open(fp)
    _check_pixels(img.size[0], img.size[1], what)
    return img


def _parse_size(size: Any) -> tuple[int, int]:
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise CompositionError(f"size must be [width, height], got {size!r}")
    w, h = size
    if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0):
        raise CompositionError(f"size must be two positive ints, got {size!r}")
    if w > 8192 or h > 8192:
        raise CompositionError(f"size too large (max 8192): {size!r}")
    return (w, h)


def _new_canvas(size: tuple[int, int], background: Any) -> Image.Image:
    if background in (None, "transparent"):
        return Image.new("RGBA", size, (0, 0, 0, 0))
    return Image.new("RGBA", size, _parse_color(background))


_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")


def _parse_color(c: Any) -> tuple[int, int, int, int]:
    """Accept '#rgb', '#rgba', '#rrggbb', '#rrggbbaa', or [r,g,b(,a)]."""
    if isinstance(c, (list, tuple)):
        if len(c) == 3:
            r, g, b = c
            return (int(r), int(g), int(b), 255)
        if len(c) == 4:
            r, g, b, a = c
            return (int(r), int(g), int(b), int(a))
        raise CompositionError(f"color array must have 3 or 4 components: {c!r}")
    if not isinstance(c, str):
        raise CompositionError(f"color must be hex string or rgb(a) array: {c!r}")
    m = _HEX_RE.match(c.strip())
    if not m:
        raise CompositionError(f"invalid hex color: {c!r}")
    h = m.group(1)
    if len(h) in (3, 4):
        # Expand shorthand: #rgb → #rrggbb
        h = "".join(ch * 2 for ch in h)
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    a = int(h[6:8], 16) if len(h) == 8 else 255
    return (r, g, b, a)


def _guess_format(path: Path) -> str | None:
    suf = path.suffix.lower().lstrip(".")
    return suf if suf in {"png", "webp", "jpeg", "jpg"} else None


def _coerce_num(val: Any, default: float,
                warnings: list[str] | None = None, what: str = "") -> float:
    """Coerce a layer-supplied value to a number; fall back to default for junk.

    LLM specs frequently put numbers in odd shapes ("32", "32px", lists).
    """
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, str):
        m = re.match(r"^\s*(-?\d+(?:\.\d+)?)", val)
        if m:
            return float(m.group(1))
    if warnings is not None:
        warnings.append(f"{what}: expected a number, got {val!r} — using {default}")
    return default


def _resolve_position(pos: Any, layer_size: tuple[int, int],
                      canvas_size: tuple[int, int]) -> tuple[int, int]:
    """Return top-left (x, y) pixel coordinate for placing layer_size into canvas.

    Lenient about caller sloppiness: a bare anchor string ("bottom_center")
    is accepted as {"anchor": ...}; a bare [x, y] list works as pixels.
    """
    cw, ch = canvas_size
    lw, lh = layer_size
    if pos is None:
        return (0, 0)
    # Bare anchor string → treat as {"anchor": <str>}
    if isinstance(pos, str):
        if pos in ANCHORS:
            pos = {"anchor": pos}
        else:
            raise CompositionError(
                f"position string '{pos}' is not a valid anchor. "
                f"Use [x, y] pixels, or {{\"anchor\": <a>}} with <a> one of "
                f"{sorted(ANCHORS)}"
            )
    if isinstance(pos, (list, tuple)) and len(pos) == 2:
        return (int(pos[0]), int(pos[1]))
    if isinstance(pos, dict):
        anchor = pos.get("anchor", "top_left")
        if anchor not in ANCHORS:
            raise CompositionError(
                f"unknown anchor '{anchor}'. Use one of {sorted(ANCHORS)}"
            )
        ax, ay = ANCHORS[anchor]
        if "offset_pct" in pos and isinstance(pos["offset_pct"], (list, tuple)):
            dx_pct, dy_pct = pos["offset_pct"]
            dx, dy = int(cw * float(dx_pct) / 100.0), int(ch * float(dy_pct) / 100.0)
        else:
            off = pos.get("offset", (0, 0))
            if not isinstance(off, (list, tuple)) or len(off) != 2:
                off = (0, 0)
            dx, dy = int(off[0]), int(off[1])
        # Anchor on canvas
        cx, cy = int(cw * ax), int(ch * ay)
        # Place layer so its corresponding anchor lands on (cx+dx, cy+dy)
        x = cx + dx - int(lw * ax)
        y = cy + dy - int(lh * ay)
        return (x, y)
    raise CompositionError(
        f"invalid position {pos!r}. Use [x, y] pixels, a bare anchor name, "
        f"or {{\"anchor\": <a>, \"offset\": [dx, dy]}}"
    )


def _resolve_size_field(size: Any, canvas_size: tuple[int, int],
                        default: tuple[int, int] | None = None) -> tuple[int, int] | None:
    """Resolve a 'size' field that may be [w,h], {width_pct/height_pct}, or None."""
    if size is None:
        return default
    cw, ch = canvas_size
    if isinstance(size, (list, tuple)) and len(size) == 2:
        return _positive_size(int(size[0]), int(size[1]), size)
    if isinstance(size, dict):
        w = size.get("width")
        h = size.get("height")
        if "width_pct" in size:
            w = int(cw * float(size["width_pct"]) / 100.0)
        if "height_pct" in size:
            h = int(ch * float(size["height_pct"]) / 100.0)
        if w is None and h is None:
            return default
        # If only one dimension given and default provided, preserve aspect
        if default and (w is None or h is None):
            dw, dh = default
            aspect = dw / dh if dh else 1.0
            if w is None and h is not None:
                w = int(h * aspect)
            elif h is None and w is not None:
                h = int(w / aspect) if aspect else w
        # No default to take the other side from (image, svg): a missing side
        # was 0 -- an image layer came out empty, an svg one ignored the size.
        if w is None or h is None:
            raise CompositionError(f"size needs both width and height, got {size!r}")
        return _positive_size(int(w), int(h), size)
    raise CompositionError(f"invalid size: {size!r}")


def _positive_size(w: int, h: int, given: Any) -> tuple[int, int]:
    """A layer size of at least 1x1: a side of 0 drew an empty layer silently."""
    if w < 1 or h < 1:
        raise CompositionError(f"size must be at least 1x1, got {given!r}")
    return (w, h)


def _resolve_rect(rect: Any, position: Any, size: Any,
                  canvas_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Return (x, y, w, h). 'rect' wins; else combine position+size; else full canvas."""
    if rect is not None:
        if not (isinstance(rect, (list, tuple)) and len(rect) == 4):
            raise CompositionError(f"rect must be [x, y, w, h], got {rect!r}")
        x, y, w, h = (int(v) for v in rect)
    else:
        sz = _resolve_size_field(size, canvas_size, default=canvas_size)
        (x, y), (w, h) = _resolve_position(position, sz or canvas_size, canvas_size), sz or canvas_size
    _check_pixels(int(w), int(h), "layer")
    return (x, y, int(w), int(h))
