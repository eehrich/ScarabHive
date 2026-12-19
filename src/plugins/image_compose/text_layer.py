"""Text layers: wrapping, tracking and drawing a block of text."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .typefaces import _load_font
from .layout import CompositionError, _check_pixels, _coerce_num, _parse_color, _resolve_position


def _render_text_layer(layer: dict, canvas_size: tuple[int, int],
                       fonts_dir: Path, font_aliases: dict[str, str],
                       warnings: list[str]) -> tuple[Image.Image, tuple[int, int]]:
    text = layer.get("text")
    if text is None:
        raise CompositionError("text layer: 'text' is required")
    text = str(text)
    # Tolerate literal "\n" / "\r\n" / "\r" written as two-character escapes by
    # callers that double-encoded their JSON. Real newlines pass through unchanged.
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
    if layer.get("uppercase"):
        text = text.upper()

    size_pt = int(_coerce_num(layer.get("size"), 48, warnings, "text.size"))
    size_pt = max(4, size_pt)
    font = _load_font(layer.get("font", "sans"), size_pt, fonts_dir, font_aliases, warnings)
    color = _parse_color(layer.get("color", "#ffffff"))
    align = layer.get("align", "left")
    if align not in ("left", "center", "right"):
        raise CompositionError(
            f"text align must be left|center|right, got {align!r}"
        )
    line_height = float(_coerce_num(layer.get("line_height"), 1.1))
    tracking = int(_coerce_num(layer.get("tracking"), 0))

    # Wrapping. If the caller didn't set max_width we fall back to "canvas width
    # minus an 80 px safe margin on each side" so a too-wide title is wrapped
    # instead of overflowing the canvas.
    max_w_field = layer.get("max_width")
    cw, ch = canvas_size
    _DEFAULT_SAFE_MARGIN = 80
    if isinstance(max_w_field, dict) and "width_pct" in max_w_field:
        max_w: int | None = int(cw * float(max_w_field["width_pct"]) / 100.0)
    elif isinstance(max_w_field, (int, float)):
        max_w = int(max_w_field)
    else:
        max_w = max(1, cw - 2 * _DEFAULT_SAFE_MARGIN)

    lines = _wrap_text(text, font, max_w, tracking)

    # Measure layout
    ascent, descent = font.getmetrics()
    line_metrics: list[tuple[str, int, int]] = [  # (line, width, glyph height)
        (line, _text_width(line, font, tracking), ascent + descent) for line in lines
    ] or [("", 0, ascent + descent)]
    block_w = max(w for _, w, _ in line_metrics)
    # The pitch is line_height times the font size, as in CSS -- a font's own
    # ascent + descent runs from 1.0 to 1.6 times its size, so a multiple of
    # that put the lines of the same spec over 50 % further apart in one font
    # than in another, past the layer below them.
    line_h = max(1, round(size_pt * line_height))
    block_h = line_h * (len(line_metrics) - 1) + ascent + descent

    # Padding for stroke / shadow bleed. stroke/shadow must be objects —
    # tolerate a non-dict (LLM passed a string/number) by ignoring it.
    stroke = layer.get("stroke")
    if not isinstance(stroke, dict):
        if stroke is not None:
            warnings.append("text.stroke must be an object {width, color} — ignored")
        stroke = {}
    stroke_w = int(_coerce_num(stroke.get("width"), 0))
    shadow = layer.get("shadow")
    if not isinstance(shadow, dict):
        if shadow is not None:
            warnings.append("text.shadow must be an object {offset, blur, color} — ignored")
        shadow = {}
    shadow_offset = shadow.get("offset", (0, 0))
    if not isinstance(shadow_offset, (list, tuple)) or len(shadow_offset) != 2:
        shadow_offset = (0, 0)
    shadow_blur = int(_coerce_num(shadow.get("blur"), 0))
    pad = max(stroke_w, shadow_blur + max(abs(int(shadow_offset[0])), abs(int(shadow_offset[1])))) + 4

    layer_w = block_w + 2 * pad
    layer_h = block_h + 2 * pad
    _check_pixels(layer_w, layer_h, "text layer")
    img = Image.new("RGBA", (layer_w, layer_h), (0, 0, 0, 0))

    # Shadow first (separate layer for blur)
    if shadow and (shadow_blur or any(shadow_offset)):
        shadow_color = _parse_color(shadow.get("color", "#00000088"))
        shadow_img = Image.new("RGBA", (layer_w, layer_h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow_img)
        _draw_text_block(sd, line_metrics, font, shadow_color, align, line_h, pad,
                         stroke_w=0, stroke_color=(0, 0, 0, 0), tracking=tracking)
        if shadow_blur:
            shadow_img = shadow_img.filter(ImageFilter.GaussianBlur(shadow_blur))
        # Offset shadow
        ox, oy = int(shadow_offset[0]), int(shadow_offset[1])
        offset_img = Image.new("RGBA", (layer_w, layer_h), (0, 0, 0, 0))
        offset_img.paste(shadow_img, (ox, oy), shadow_img)
        img.alpha_composite(offset_img)

    # Main text + optional stroke
    draw = ImageDraw.Draw(img)
    stroke_color = _parse_color(stroke.get("color", "#000000")) if stroke_w else (0, 0, 0, 0)
    _draw_text_block(draw, line_metrics, font, color, align, line_h, pad,
                     stroke_w=stroke_w, stroke_color=stroke_color, tracking=tracking)

    pos = _resolve_position(layer.get("position"), (layer_w, layer_h), canvas_size)
    # Compensate for our internal padding so caller-specified anchor stays accurate
    pos = (pos[0] - pad + pad, pos[1] - pad + pad)  # no-op kept for clarity; pad equal both sides
    return img, pos


def _draw_text_block(draw: ImageDraw.ImageDraw,
                     line_metrics: list[tuple[str, int, int]],
                     font: ImageFont.FreeTypeFont,
                     color: tuple[int, int, int, int],
                     align: str, line_h: int, pad: int,
                     stroke_w: int, stroke_color: tuple[int, int, int, int],
                     tracking: int) -> None:
    block_w = max(w for _, w, _ in line_metrics)
    y = pad
    for line, w, _h in line_metrics:
        if align == "left":
            x = pad
        elif align == "right":
            x = pad + (block_w - w)
        else:  # center
            x = pad + (block_w - w) // 2
        _draw_line_tracking(draw, line, font, (x, y), color, stroke_w, stroke_color, tracking)
        y += line_h


def _draw_line_tracking(draw: ImageDraw.ImageDraw, line: str,
                        font: ImageFont.FreeTypeFont,
                        xy: tuple[int, int],
                        color: tuple[int, int, int, int],
                        stroke_w: int, stroke_color: tuple[int, int, int, int],
                        tracking: int) -> None:
    if tracking == 0:
        if stroke_w > 0:
            draw.text(xy, line, font=font, fill=color,
                      stroke_width=stroke_w, stroke_fill=stroke_color)
        else:
            draw.text(xy, line, font=font, fill=color)
        return
    x, y = xy
    for ch in line:
        if stroke_w > 0:
            draw.text((x, y), ch, font=font, fill=color,
                      stroke_width=stroke_w, stroke_fill=stroke_color)
        else:
            draw.text((x, y), ch, font=font, fill=color)
        x += int(font.getlength(ch)) + tracking


def _text_width(line: str, font: ImageFont.FreeTypeFont, tracking: int) -> int:
    if tracking == 0:
        return int(font.getlength(line))
    return sum(int(font.getlength(ch)) + tracking for ch in line) - tracking if line else 0


def _wrap_text(text: str, font: ImageFont.FreeTypeFont,
               max_width: int | None, tracking: int) -> list[str]:
    out: list[str] = []
    for paragraph in text.split("\n"):
        if max_width is None or not paragraph:
            out.append(paragraph)
            continue
        words = paragraph.split(" ")
        line = ""
        for word in words:
            trial = (line + " " + word).strip() if line else word
            if _text_width(trial, font, tracking) <= max_width:
                line = trial
            else:
                if line:
                    out.append(line)
                # Single word too wide → hard-break it
                if _text_width(word, font, tracking) > max_width:
                    chunk = ""
                    for ch in word:
                        if _text_width(chunk + ch, font, tracking) <= max_width:
                            chunk += ch
                        else:
                            if chunk:
                                out.append(chunk)
                            chunk = ch
                    line = chunk
                else:
                    line = word
        if line:
            out.append(line)
    return out
