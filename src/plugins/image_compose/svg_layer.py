"""SVG layers: whether the backend is there, cleaning the markup, and drawing it."""
from __future__ import annotations

import base64
import importlib.util
import io
import os
import re
import sys
import sysconfig
from typing import Any

from PIL import Image

from .layout import (
    CompositionError,
    _check_pixels,
    _open_image,
    _resolve_position,
    _resolve_size_field,
)

#: What an svg layer answers on a host without reportlab's cairo backend. It
#: names the fix for the operator: the model cannot install anything, but it
#: can pass this on and draw with the other layer types meanwhile. The system
#: package commands are install.sh's own (a test holds them equal).
SVG_BACKEND_MISSING = (
    "SVG layers need reportlab's cairo backend (rlPyCairo), which is not installed "
    "on this server. To add it: install cairo, pkg-config, a C compiler and Python's "
    "headers (macOS: brew install cairo pkg-config; Debian/Ubuntu: sudo apt-get update "
    "&& sudo apt-get install -y {apt_packages}; Windows needs none of them), then pip "
    "install -r requirements/optional.txt in the server's virtual environment, or run "
    "install.sh (Windows: install.ps1) again. Every other layer type works without it."
)


def apt_packages() -> str:
    """What install.sh installs with apt-get for pycairo: the headers package
    only where this Python (the venv's) lacks Python.h -- a pyenv or uv Python
    has its headers and no pythonX.Y-dev package, and a name apt does not know
    fails the whole install."""
    packages = "build-essential libcairo2-dev pkg-config"
    if not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")):
        packages += " python%d.%d-dev" % sys.version_info[:2]
    return packages


def svg_backend_problem() -> str | None:
    """Why an svg layer cannot be drawn on this host, or None.

    reportlab rasterises through the backend its ``rl_config.renderPMBackend``
    names -- rlPyCairo by default since 4.0, the only one since 5.0. It comes
    with the ``reportlab[pycairo]`` extra, which is optional (plugin.toml: it
    builds from source outside Windows). reportlab itself notices only when it
    draws, and says "cannot import desired renderPM backend" with a mailing
    list to ask; this asks the same question first and answers with the fix.
    reportlab 4 falls back to its old backend, _rl_renderPM, where that is
    installed (read in its renderPM._getPMBackend; not drawn here -- the
    package has no wheel for this Mac's Python); 5 does not.
    """
    try:
        import reportlab  # type: ignore
        from reportlab import rl_config  # type: ignore
    except ImportError as e:
        return ("SVG rendering requires 'svglib' and 'reportlab' "
                f"(pip install svglib reportlab). Import failed: {e}")
    if "cairo" not in str(getattr(rl_config, "renderPMBackend", "rlPyCairo")).lower():
        return None  # another backend reportlab 4 still knows; it reports its own errors
    try:
        import rlPyCairo  # type: ignore  # noqa: F401 -- reportlab imports it by this name
    except ImportError as e:
        if str(getattr(reportlab, "Version", "5")).split(".")[0] == "4":
            try:
                import _rl_renderPM  # type: ignore  # noqa: F401 -- reportlab 4's fallback
                return None
            except ImportError:
                pass
        message = SVG_BACKEND_MISSING.format(apt_packages=apt_packages())
        return f"{message} (import rlPyCairo: {e})"
    return None


def _render_svg_layer(layer: dict, canvas_size: tuple[int, int]) -> tuple[Image.Image, tuple[int, int]]:
    svg_str = layer.get("svg")
    if not svg_str or not isinstance(svg_str, str):
        raise CompositionError("svg layer: 'svg' (raw SVG string) is required")
    target = _resolve_size_field(layer.get("size"), canvas_size, default=None)
    img = _render_svg_to_image(svg_str, target)
    pos = _resolve_position(layer.get("position"), img.size, canvas_size)
    return img, pos


_SVG_RASTER_RE = re.compile(r"^data:image/(jpe?g|png);base64")  # svglib's own pattern


def _check_svg_rasters(root: Any) -> None:
    """svglib decodes an embedded data: PNG/JPEG at full size (Pillow's own
    guard only). Read each one's header first, parsed and decoded the way
    svglib does, and refuse one over MAX_PIXELS. A payload that does not
    open here does not open in svglib either."""
    for node in root.iter():
        for value in node.attrib.values():
            match = _SVG_RASTER_RE.match(value)
            if not match:
                continue
            try:
                raw = base64.decodebytes(value[match.span(0)[1] + 1:].encode("ascii"))
                _open_image(io.BytesIO(raw), "svg embedded image")
            except CompositionError:
                raise
            except Exception:
                continue


#: Path data tokens as the SVG grammar defines them (SVG 2, 9.3.9).
_PATH_CMD_RE = re.compile(r"\s*([MmZzLlHhVvCcSsQqTtAa])")


_PATH_NUM = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"


_PATH_ARITY = {"m": 2, "z": 0, "l": 2, "h": 1, "v": 1, "c": 6, "s": 4, "q": 4, "t": 2, "a": 7}


def _path_data_until_error(d: str) -> str:
    """`d` up to its last complete segment -- SVG's own rule for an error in
    path data (render up to it, SVG 2, 9.5.4). svglib has none: it hands an
    incomplete segment ("C 20 0 40 0 50 10 60 20" -- a 6-number C plus 2) to
    reportlab as is, and the whole render fails ("Path.curveTo() missing 4
    required positional arguments"). Data that does not start with a moveto
    draws nothing, as in a browser."""
    pos = good = 0
    cmd = ""
    while True:
        m = _PATH_CMD_RE.match(d, pos)
        if m:
            if not cmd and m.group(1) not in "Mm":
                return ""
            cmd, pos = m.group(1), m.end()
        elif not cmd or cmd in "Zz":  # nothing to repeat after Z
            return d[:good]
        for i in range(_PATH_ARITY[cmd.lower()]):
            sep = r"\s*" if m and i == 0 else r"[\s,]*"  # no comma after a command letter
            arg = re.compile(sep + ("[01]" if cmd in "Aa" and i in (3, 4) else _PATH_NUM)).match(d, pos)
            if not arg:
                return d[:good]
            pos = arg.end()
        good = pos


def _cut_svg_path_errors(root: Any) -> None:
    """Every path's data up to its first error; a sign "+" becomes a space,
    which svglib's arc parser does not know ("A5 5 +30 ..." -> float(''))."""
    for node in root.iter("{*}path"):
        d = node.get("d")
        if d:
            node.set("d", re.sub(r"(?<![eE])\+", " ", _path_data_until_error(d)))


def _svg_font_map() -> Any:
    """svglib turns an unknown font-family into a file name and opens it
    (TTFont("<family>.ttf")); a family like //host/share/f would reach that
    host. Path-like names get the default font instead."""
    from svglib.fonts import DEFAULT_FONT_NAME, FontMap  # type: ignore

    class _NoPathFontMap(FontMap):
        def find_font(self, font_name: str, weight: str = "normal",
                      style: str = "normal") -> tuple[str, bool]:
            if any(c in font_name for c in "/\\:"):
                return DEFAULT_FONT_NAME, False
            return super().find_font(font_name, weight, style)

    return _NoPathFontMap()


def _render_svg_to_image(svg_str: str, target_size: tuple[int, int] | None) -> Image.Image:
    """Render SVG via svglib + reportlab (pure-Python, no native deps)."""
    try:
        from svglib.svglib import SvgRenderer, load_svg_file  # type: ignore
        from reportlab.graphics import renderPM  # type: ignore
    except ImportError as e:
        # Both installed and still no import: reportlab 4.0.0 fails here
        # without a backend (measured: "Could not create text2PathDescription
        # ..." from svglib's import), later versions only when they draw.
        installed = all(importlib.util.find_spec(m) for m in ("svglib", "reportlab"))
        raise CompositionError((installed and svg_backend_problem()) or (
            "SVG rendering requires 'svglib' and 'reportlab' (pip install svglib reportlab). "
            f"Import failed: {e}"
        ))
    # svg2rlg's two steps, parsed once: the tree is checked and its path
    # data cut at the first error before svglib converts it. svglib accepts
    # a file-like object at runtime even though its type stubs only mention
    # str/PathLike.
    source = io.StringIO(svg_str)
    root = load_svg_file(source)  # type: ignore[arg-type]
    if root is None:
        raise CompositionError("SVG could not be parsed (invalid SVG)")
    _check_svg_rasters(root)
    _cut_svg_path_errors(root)
    drawing = SvgRenderer(source, font_map=_svg_font_map()).render(root)  # type: ignore[arg-type]
    # svglib 2 converts SVG pixels to points (svglib.svglib.PX_TO_PT, 1 px = 0.75 pt); renderPM draws a point
    # as a pixel (72 dpi), so a 60x20 SVG came out 45x15. Back to one unit per pixel, as svglib 1 drew it.
    import svglib.svglib as _svglib  # type: ignore
    px_per_pt = 1.0 / getattr(_svglib, "PX_TO_PT", 1.0)
    if px_per_pt != 1.0:
        drawing.width, drawing.height = drawing.width * px_per_pt, drawing.height * px_per_pt
        drawing.scale(px_per_pt, px_per_pt)
    if target_size:
        tw, th = target_size
        sx = tw / drawing.width if drawing.width else 1.0
        sy = th / drawing.height if drawing.height else 1.0
        # Fit (preserve aspect) — pick smaller scale, then center later via position
        scale = min(sx, sy) if (sx > 0 and sy > 0) else max(sx, sy, 1.0)
        drawing.width = int(drawing.width * scale)
        drawing.height = int(drawing.height * scale)
        drawing.scale(scale, scale)
    # renderPM rasterises at the drawing's own size -- an SVG may declare any.
    _check_pixels(int(drawing.width), int(drawing.height), "svg")

    # renderPM cannot render onto a transparent background — it always bakes in
    # a solid bg colour. Render the SAME drawing twice (on black and on white)
    # and reconstruct true alpha + un-premultiplied colour from the difference.
    # This correctly keeps WHITE svg content (a naive "make white transparent"
    # mask would erase white strokes/fills entirely).
    import numpy as np

    # Asked here, right before reportlab would fail on it: parsing and the size
    # checks above work without the backend and keep answering on such a host.
    problem = svg_backend_problem()
    if problem:
        raise CompositionError(problem)
    png_white = renderPM.drawToString(drawing, fmt="PNG", bg=0xFFFFFF)
    png_black = renderPM.drawToString(drawing, fmt="PNG", bg=0x000000)
    iw = np.asarray(Image.open(io.BytesIO(png_white)).convert("RGB"), dtype=np.int16)
    ib = np.asarray(Image.open(io.BytesIO(png_black)).convert("RGB"), dtype=np.int16)

    # On white bg a pixel reads  C*A + 255*(1-A); on black bg it reads C*A.
    # diff = white - black = 255*(1-A)  ->  A = 1 - diff/255 (same per channel).
    diff = np.clip(iw - ib, 0, 255)
    alpha = np.clip(255 - diff.max(axis=2), 0, 255).astype(np.uint8)
    # Un-premultiply colour: C = (C*A) / A = black_render / A.
    a_norm = np.clip(alpha.astype(np.float32) / 255.0, 1e-6, 1.0)[:, :, None]
    color = np.clip(ib.astype(np.float32) / a_norm, 0, 255).astype(np.uint8)
    rgba = np.dstack([color, alpha])
    return Image.fromarray(rgba, "RGBA")
