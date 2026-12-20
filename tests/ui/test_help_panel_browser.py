"""The Help panel -- the kit's <pk-guide> -- in a real browser: buttons, Back and Forward, the Previous/Next
cards, search, links, images, HTML pages and what they may ask.

The page is the real panel template, the real kit element and the real help
routes; the guides are fixtures -- a small manual in place of the shipped one
and one plugin with a guide and a picture -- so the checks do not follow the
manual's text. help_embed_probe.html is a plugin panel with a viewer inside.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from agent_system.ui import help as help_module
from agent_system.ui.resources import STATIC_DIR
from agent_system.ui.routes import router
from tests.ui.browser import find_browser, run_app_test_page
from tests.ui.test_help import PNG
from tests.ui.test_help_index import use_fake_model

BROWSER = find_browser()
PAGE_TIMEOUT = 120
pytestmark = [pytest.mark.skipif(BROWSER is None, reason="no Chromium-based browser installed"),
              pytest.mark.timeout(PAGE_TIMEOUT + 60)]

UI_TESTS = Path(__file__).resolve().parent

MANUAL = """@database "Probe manual"
@smartwrap
@node main "Probe manual"
Welcome to the probe.

@{" Second " link second} @{" Plugin " link probe/main 60} @{" Dead " link nowhere} @{" Web " link https://example.org/}
@endnode
@node second "Second page"
This is the second page.
@{code}
  code line one
  code line two
@{body}
@endnode
@node help "Using this help"
Help text.
@endnode
@node md "Blocks page"
@{h1}Heading
@{bullet}item one
@{code yaml}
key: 1
@{body}
@{code yaml}
next: @{" second " link second}
@{body}
@{table}
A | B
1 | 2
@{body}
@{" To second " link second} and @{" the design " link docs/design.md}
@endnode
@node big "Big code"
@{code json}
""" + '{"key": 12345, "value": "abcdefghij"},\n' * 1500 + """@{body}
@{code json}
""" + '{"key": 12345, "value": "abcdefghij"},\n' * 1500 + """@{body}
@{code yaml}
small: 1
@{body}
@endnode
@node page "HTML page"
Before the page.
@{html}
<div id="box" style="height: 321px">Interactive probe</div>
<a id="out" href="https://example.org/docs">docs</a> <a id="script" href="javascript:void(0)">script</a> <a id="here" href="#box">box</a>
<svg width="60" height="20"><a id="drawn" href="https://example.org/svg"><text y="15">svg</text></a></svg>
<svg width="60" height="20"><a id="xdrawn" xlink:href="https://example.org/xlink"><text y="15">xlink</text></a></svg>
<span id="host"></span>
<script>
document.getElementById('host').attachShadow({ mode: 'open' }).innerHTML = '<a href="https://example.org/shadow">shadow</a>';
addEventListener('load', async () => {
  // a reader's clicks, as far as a script can: a link, a script link, a place, SVG links, one in a shadow root
  for (const id of ['out', 'script', 'here']) document.getElementById(id).click();
  for (const id of ['drawn', 'xdrawn']) document.getElementById(id).dispatchEvent(new MouseEvent('click', { bubbles: true, composed: true }));
  document.getElementById('host').shadowRoot.querySelector('a').click();
  let cookie = 'readable';
  try { document.cookie; } catch (error) { cookie = 'blocked'; }
  let shell = 'blocked';
  try { if (parent.document) shell = 'reachable'; } catch (error) { /* another origin */ }
  let api = 'blocked';
  try { await (await fetch('/api/help/node?guide=scarabhive&node=main', { credentials: 'include' })).json(); api = 'read'; }
  catch (error) { /* no CORS for an opaque origin */ }
  const styled = getComputedStyle(document.documentElement).getPropertyValue('--surface-0').trim() !== '';
  guide.toast(`probe cookie=${cookie} shell=${shell} api=${api} styled=${styled}`);
  new MutationObserver(() => guide.toast(`theme=${document.documentElement.dataset.theme}`))
    .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
});
</script>
@{body}
@endnode
@node bridge "Bridge"
@{html}
<script>
guide.openPanel('/ui/panels/help?guide=probe&node=main');
guide.openPanel('//example.org/x');
guide.openPanel('/\\\\example.org/x');  // a backslash, which a browser reads as a slash: another host
guide.openPanel('/\\t/example.org/x');  // a tab, which the URL parser drops: //example.org
guide.openPanel('/.//example.org/x');  // of this origin, but its path is //example.org
guide.openPanel('https://example.org/x');
guide.openPanel({ path: '/ui/panels/help' });
guide.open({ guide: 'scarabhive', node: 'second' });
</script>
@{body}
@endnode
@node anchor "Anchor"
@{html}
<a id="jump" href="#end">to the end</a> <a id="named" href="#middle">middle</a> <a id="up" href="#TOP">top</a>
<a class="tab" id="tab" href="#end">tab</a> <a class="tab" id="tablink" href="https://example.org/tab">tab link</a>
<input name="middle" value="no anchor">
<div style="height: 1000px"></div><a name="middle">The middle.</a>
<div style="height: 1000px"></div><p id="end">The end.</p><div style="height: 2000px"></div>
<script>
// the page's own tabs, delegated to window as a router would: their clicks are the page's, not the viewer's
addEventListener('click', (event) => {
  if (!event.target.closest('a.tab')) return;
  event.preventDefault();
  guide.toast('tab handled');
});
addEventListener('load', () => { document.getElementById('tab').click(); document.getElementById('tablink').click(); });
// the test says when: once it has seen the tabs' clicks, and once the frame is as tall as the page
addEventListener('message', (event) => { if (['jump', 'named', 'up'].includes(event.data)) document.getElementById(event.data).click(); });
// a place link is the page's fragment navigation too
addEventListener('hashchange', () => guide.toast(`hash ${location.hash} ${document.querySelector(':target')?.textContent ?? ''}`));
</script>
@{body}
@endnode
@node loop "Loop"
@{html}
<script>
guide.toast('loop ran');
guide.open('LOOP');  // itself, on every load: the viewer does not take it
guide.open({ guide: 'HELP:ScarabHive.guide', node: 'loop' });  // itself too, as the server reads a guide's name
</script>
@{body}
@endnode
@node foreign "Foreign"
@{html}
<script>
// the frame goes elsewhere; the document there does not know the page's nonce
const says = "parent.postMessage({ pkGuide: 1, action: 'toast', message: 'foreign' }, '*');"
  + "parent.postMessage({ pkGuide: 1, action: 'open', target: 'help' }, '*');";
location.href = 'data:text/html,' + encodeURIComponent('<script>' + says + '<' + '/script>');
</script>
@{body}
@endnode
"""
DESIGN = "# Design\n\nThe design file.\n\n```Python\nprint(1)\n```\n"  # a README's fence may be capitalised

#: Long enough to scroll, and wide: the manual's plugin button and "back" jump to source line 60.
WIDE = " " + "w" * 300
PLUGIN = (f'@node main "Probe plugin"\nPlugin line one.{WIDE}\n@{{image pic.png "Probe picture"}} '
          '@{" notes " link docs/notes.md}\n') + "".join(
    f"Filler line {n}.\n" for n in range(4, 60)) + "Line sixty.\n" + "".join(
    f"More filler {n}.\n" for n in range(61, 120)) + f'@endnode\n@node extra "Extra"\nExtra page. @{{" back " link main 60}}{WIDE}\n' + "".join(
    f"Extra filler {n}.\n" for n in range(100)) + "@endnode\n"
NOTES = "# Notes\n\nThe plugin's notes.\n"


def refuse_prism_once(app: FastAPI) -> None:
    """The first load of the syntax colours fails, as on a restart in between: the viewer must ask again."""
    refused: list[bool] = []

    @app.get("/static/vendor/prism/prism.js")
    def prism_after_one_refusal():
        if not refused:
            refused.append(True)
            return Response(status_code=503)
        return FileResponse(STATIC_DIR / "vendor" / "prism" / "prism.js", media_type="text/javascript")


def building_twice(app: FastAPI) -> None:
    """Two queries answered as the server does while it builds the index: the words' hit, a failure in between (a
    restart), then the ranking at the fourth time of asking -- or at the second for the query whose reader has left
    (a re-ask would replace the page)."""
    asked: list[str] = []

    @app.get("/api/help/search")
    async def search(request: Request, q: str = ""):
        if not q.startswith("index under way"):
            return await help_module.help_search(request, q)
        asked.append(q)
        if asked.count(q) == 2 and not q.endswith("left"):
            return Response(status_code=503)
        building = asked.count(q) <= (1 if q.endswith("left") else 3)
        node, title = ("second", "Second page") if building else ("help", "Using this help")
        hit = {"guide": "scarabhive", "node": node, "title": title, "database": "Probe manual", "snippet": "", "score": None}
        return {"query": q, "exact": None, "hits": [hit], "total": 1,
                **({"fallback": "lexical", "building": True} if building else {})}


def stub_app(plugin_dirs: Path) -> FastAPI:
    app = FastAPI()
    app.state.config = SimpleNamespace(plugins=SimpleNamespace(plugin_dirs=[str(plugin_dirs)]))
    refuse_prism_once(app)
    building_twice(app)
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.mount("/tests/ui", StaticFiles(directory=UI_TESTS), name="ui-tests")
    return app


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    base = tmp_path_factory.mktemp("help")
    manual = base / "guides"
    manual.mkdir()
    (manual / "scarabhive.guide").write_text(MANUAL, encoding="utf-8")
    (manual / "docs").mkdir()
    (manual / "docs" / "design.md").write_text(DESIGN, encoding="utf-8")
    plugin = base / "plugins" / "probe"
    plugin.mkdir(parents=True)
    (plugin / "plugin.toml").write_text('[plugin]\nname = "probe"\ndescription = "Probe"\n', encoding="utf-8")
    (plugin / "probe.guide").write_text(PLUGIN, encoding="utf-8")
    (plugin / "pic.png").write_bytes(PNG)
    (plugin / "docs").mkdir()
    (plugin / "docs" / "notes.md").write_text(NOTES, encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(help_module, "GUIDES_DIR", manual)
        use_fake_model(patch, base / "search_index.json")  # the ranking by shared words, the index kept here
        return run_app_test_page(BROWSER, stub_app(base / "plugins"), "tests/ui/help_panel_tests.html",
                                 timeout=PAGE_TIMEOUT)


EXPECTED = [
    'the manual opens on its main node with Back, Forward and Previous off',
    'a button opens its node, Back comes back and Forward goes there again',
    'an overtaken Back keeps its station, a new page forgets the way ahead',
    'the Next card walks the file, the new page takes the focus and code keeps its lines',
    'a link into a plugin guide opens it with its picture',
    'a jump to a line scrolls only the viewer, a new page starts at its top',
    'a dead link is crossed out and named below the page',
    'a web link opens in a new tab and nothing else',
    'a search lists its hits, a hit opens, Back returns to the hits',
    'a search naming a node shows it exactly above the ranking',
    "a search while the index is built shows the words' hits and why, then the ranking in their place",
    'a page opened while the index is built stays on screen',
    'a node that does not exist says so and offers the manual',
    'a search as the first page still offers the manual',
    'a failed load of the colours is tried again on the next page',
    'the extended format is drawn; its buttons open a node and a Markdown file',
    'code is coloured up to a budget per page, a coloured block is no Tab stop',
    'an HTML page runs sandboxed and as tall as it is, kit-styled, cut off from sign-in, API and shell',
    'an HTML page opens a page of the help and a panel through the viewer, nothing else',
    'a link to a place in an HTML page scrolls the viewer there, and nothing around it',
    'an HTML page that opens itself on load is not taken, so it does not loop',
    "a document the frame navigated to is not heard: it does not know the page's nonce",
    'an embedded viewer leaves the page alone and follows its attributes',
    'an embedded viewer without a height scrolls its panel, never the page around it',
]


@pytest.mark.parametrize("name", EXPECTED)
def test_help_panel(results, name):
    assert results.get(name) == "ok", results
