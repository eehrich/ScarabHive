"""Fonts: the bundled families, the system fallbacks and how a layer's font name becomes a font."""
from __future__ import annotations

from pathlib import Path
from typing import cast

from PIL import ImageFont

from .layout import check_local

# The fonts that ship with the plugin (fonts/, their licences in
# fonts/licenses/), each under a built-in name: the same picture on every
# machine. A server often has a single family (DejaVu), which made every
# title look alike. A configured alias of the same name wins.
BUNDLED_FONTS_DIR = Path(__file__).parent / "fonts"


BUNDLED_FONTS = {
    "sans": "Inter_18pt-Regular.ttf", "sans_bold": "Inter_18pt-Bold.ttf",
    "sans_black": "ArchivoBlack-Regular.ttf", "geometric": "Montserrat-Bold.ttf",
    "rounded": "Nunito-ExtraBold.ttf", "condensed": "Anton-Regular.ttf",
    "serif": "CrimsonPro-Regular.ttf", "serif_bold": "CrimsonPro-Bold.ttf",
    "serif_old": "EBGaramond-Regular.ttf", "serif_display": "PlayfairDisplay-Bold.ttf",
    "serif_fat": "AbrilFatface-Regular.ttf", "roman_caps": "Cinzel-Bold.ttf",
    "slab": "AlfaSlabOne-Regular.ttf", "mono": "JetBrainsMono-Regular.ttf",
    "typewriter": "SpecialElite-Regular.ttf", "display": "BebasNeue-Regular.ttf",
    "display_grotesk": "Oswald-Bold.ttf", "display_block": "BungeeInline-Regular.ttf",
    "stencil": "StardosStencil-Bold.ttf", "art_deco": "Limelight-Regular.ttf",
    "art_deco_thin": "PoiretOne-Regular.ttf", "retro": "Righteous-Regular.ttf",
    "neon": "Monoton-Regular.ttf", "script": "Caveat-Regular.ttf",
    "brush": "PermanentMarker-Regular.ttf", "calligraphy": "GreatVibes-Regular.ttf",
    "blackletter": "UnifrakturMaguntia-Regular.ttf", "horror": "Creepster-Regular.ttf",
    "pixel": "PressStart2P-Regular.ttf",
}


# Platform fonts, tried when a bundled file is missing.
SYSTEM_FONT_FALLBACKS = {
    "serif":           ["georgia.ttf", "Georgia.ttf", "DejaVuSerif.ttf", "Times New Roman.ttf", "times.ttf"],
    "serif_bold":      ["georgiab.ttf", "Georgia Bold.ttf", "DejaVuSerif-Bold.ttf", "timesbd.ttf"],
    "sans":            ["arial.ttf", "Arial.ttf", "DejaVuSans.ttf", "Helvetica.ttf"],
    "sans_bold":       ["arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "Helvetica-Bold.ttf"],
    "mono":            ["consola.ttf", "Consolas.ttf", "DejaVuSansMono.ttf", "Courier New.ttf", "cour.ttf"],
    "display":         ["impact.ttf", "Impact.ttf", "DejaVuSans-Bold.ttf"],
    "display_grotesk": ["impact.ttf", "Impact.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"],
    "script":          ["segoesc.ttf", "Segoe Script.ttf", "Brush Script.ttf", "DejaVuSans-Oblique.ttf"],
    "stencil":         ["stencil.ttf", "Stencil.ttf", "impact.ttf", "DejaVuSans-Bold.ttf"],
    "display_block":   ["impact.ttf", "Impact.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"],
}


def _bundled_font(spec: str) -> Path | None:
    """The plugin's own font file for a built-in name or a bundled file name."""
    name = BUNDLED_FONTS.get(spec, spec)
    path = BUNDLED_FONTS_DIR / name
    return path if Path(name).name == name and path.is_file() else None


def _system_font(spec: str) -> Path | None:
    for fname in SYSTEM_FONT_FALLBACKS.get(spec, []):
        try:
            return Path(str(ImageFont.truetype(fname, 10).path))
        except OSError:
            continue
    return None


def _load_font(font_spec: str, size: int, fonts_dir: Path,
               aliases: dict[str, str], warnings: list[str]) -> ImageFont.FreeTypeFont:
    # 1) Absolute / existing path
    if font_spec:
        check_local(font_spec, "font")
        p = Path(font_spec)
        if p.is_absolute() and p.exists():
            return ImageFont.truetype(str(p), size=size)
        # 2) Relative within fonts_dir
        if not p.is_absolute():
            candidate = fonts_dir / font_spec
            if candidate.exists():
                return ImageFont.truetype(str(candidate), size=size)
        # 3) Alias
        if font_spec in aliases:
            mapped = aliases[font_spec]
            candidate = fonts_dir / mapped if not Path(mapped).is_absolute() else Path(mapped)
            if candidate.exists():
                return ImageFont.truetype(str(candidate), size=size)
            warnings.append(f"font alias '{font_spec}' → '{mapped}' not found at {candidate}")
        # 4) A font that ships with the plugin, by its built-in name or file name
        bundled = _bundled_font(font_spec)
        if bundled is not None:
            return ImageFont.truetype(str(bundled), size=size)
        # 5) System fallback by alias category
        for fname in SYSTEM_FONT_FALLBACKS.get(font_spec, []):
            try:
                return ImageFont.truetype(fname, size=size)
            except OSError:
                continue
        # 6) Try the spec itself as a system font name
        try:
            return ImageFont.truetype(font_spec, size=size)
        except OSError:
            pass
    warnings.append(f"font '{font_spec}' not found — falling back to PIL default")
    # PIL default is a bitmap font; scale poorly but keeps render running.
    # cast: the bitmap fallback duck-types as FreeTypeFont for our usage
    # (we only call getlength / getmetrics, both supported).
    return cast(ImageFont.FreeTypeFont, ImageFont.load_default())
