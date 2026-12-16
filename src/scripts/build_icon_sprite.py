"""Build static/kit/icons.svg -- the UI kit's icon sprite -- from Lucide.

    .venv/Scripts/python.exe src/scripts/build_icon_sprite.py

Only the icons listed in ICONS land in the sprite. To use a new one, add its
Lucide name here and run the script again; the sprite is committed, the UI
never fetches icons at runtime. Lucide is ISC-licensed (static/kit/LICENSE-lucide.txt).
"""
from __future__ import annotations

import re
import sys
import urllib.request
from pathlib import Path

LUCIDE_VERSION = "0.460.0"
SOURCE = f"https://cdn.jsdelivr.net/npm/lucide-static@{LUCIDE_VERSION}"
KIT_DIR = Path(__file__).resolve().parents[2] / "static" / "kit"

ICONS = sorted({
    # shell and windows
    "menu", "x", "minus", "maximize-2", "minimize-2", "panel-right", "panel-left",
    "picture-in-picture-2", "external-link", "pin", "pin-off", "search", "command",
    "layout-grid", "grip-vertical", "chevron-down", "chevron-right", "chevron-left",
    "chevron-up", "chevrons-down-up", "ellipsis", "ellipsis-vertical", "arrow-left", "arrow-right",
    # theme and account
    "sun", "moon", "monitor", "user", "log-out", "settings", "key-round",
    # actions
    "refresh-cw", "play", "square", "paperclip", "send-horizontal", "plus",
    "trash-2", "eraser", "pencil", "copy", "check", "download", "upload", "filter",
    "arrow-up", "arrow-down", "rotate-ccw", "save", "eye", "eye-off", "link", "power",
    # debugger (stategraph)
    "pause", "step-forward", "circle-dot", "crosshair",
    # editing (stategraph's graph bar, agent_editor's locked tools)
    "undo-2", "redo-2", "zoom-in", "zoom-out", "rotate-cw", "lock",
    # markdown editor toolbar (panel-kit.js initMarkdownEditors)
    "bold", "italic", "heading-2", "list", "list-ordered", "text-quote",
    # states
    "info", "triangle-alert", "circle-alert", "circle-check", "circle-x",
    "loader-circle", "clock", "circle-help", "ban",
    # the status set of runs, stages and jobs (kit.css .pk-status)
    "circle-dashed", "circle-slash", "circle-chevron-right", "circle-play", "circle-pause",
    # domains
    "bug", "activity", "database", "file-text", "book-open", "library", "layers",
    "brain", "list-todo", "message-square", "messages-square", "users", "shield",
    "cpu", "gauge", "server", "terminal", "scroll-text", "network", "workflow",
    "git-branch", "image", "music", "mic", "wrench", "puzzle", "folder", "history",
    "chart-column", "lightbulb", "graduation-cap", "gamepad-2", "clapperboard",
    "notebook-pen", "hard-drive", "plug", "globe",
    # session folders: their own actions, and the icons a viewer picks for a folder (FOLDER_ICONS in sessions.js)
    "folder-plus", "folder-input", "star", "heart", "rocket", "code", "flask-conical",
    "briefcase", "palette", "pen-tool", "archive", "bookmark", "flag", "tag", "sparkles", "house",
    "camera", "map", "coffee", "leaf", "zap", "trophy", "target", "box", "calendar", "film",
    # business: what a company's groups of work are about (law, money, customers, the office)
    "scale", "landmark", "receipt", "handshake", "megaphone", "calculator", "building-2", "piggy-bank", "euro",
    "presentation",
    # the agents at work: notifications when one needs its person
    "bell",
})

#: The kit's own icons, drawn in Lucide's grid and stroke. A part styled `fill: var(--pk-icon-pane, none)`
#: fills while the button carrying the icon says it is open (kit.css): the sidebar toggles show whether
#: their side is showing, as an editor's layout buttons do.
CUSTOM = {
    "sidebar-left": '<path d="M5 3h4v18H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z" style="fill: var(--pk-icon-pane, none); stroke: none" />'
                    '<rect width="18" height="18" x="3" y="3" rx="2" /><path d="M9 3v18" />',
    "sidebar-right": '<path d="M15 3h4a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-4z" style="fill: var(--pk-icon-pane, none); stroke: none" />'
                     '<rect width="18" height="18" x="3" y="3" rx="2" /><path d="M15 3v18" />',
    # a window going back into the dock at the right: the way back of picture-in-picture-2
    "dock-in": '<rect width="18" height="18" x="3" y="3" rx="2" /><path d="M15 3v18" /><path d="M6 12h6" />'
               '<path d="m9 9 3 3-3 3" />',
}

_BODY = re.compile(r"<svg[^>]*>(.*)</svg>", re.DOTALL)


def fetch(path: str) -> str:
    with urllib.request.urlopen(f"{SOURCE}/{path}", timeout=30) as response:  # noqa: S310 -- a fixed https URL
        return response.read().decode("utf-8")


def main() -> int:
    symbols = []
    for name in ICONS:
        body = _BODY.search(fetch(f"icons/{name}.svg"))
        if not body:
            print(f"no <svg> body in {name}.svg", file=sys.stderr)
            return 1
        inner = "".join(line.strip() for line in body.group(1).splitlines())
        symbols.append(f'<symbol id="{name}" viewBox="0 0 24 24">{inner}</symbol>')
    symbols += [f'<symbol id="{name}" viewBox="0 0 24 24">{inner}</symbol>' for name, inner in CUSTOM.items()]

    sprite = (f"<!-- Lucide {LUCIDE_VERSION} (ISC) and the kit's own, generated by src/scripts/build_icon_sprite.py -->\n"
              '<svg xmlns="http://www.w3.org/2000/svg">\n' + "\n".join(symbols) + "\n</svg>\n")
    (KIT_DIR / "icons.svg").write_text(sprite, encoding="utf-8")
    (KIT_DIR / "LICENSE-lucide.txt").write_text(fetch("LICENSE"), encoding="utf-8")
    print(f"{len(symbols)} icons -> {KIT_DIR / 'icons.svg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
