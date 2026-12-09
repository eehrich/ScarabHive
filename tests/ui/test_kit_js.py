"""panel-kit.js in a real browser: escaping, dialogs, tabs, api errors.

The escaping is the security-relevant part: panels build markup with html``
instead of concatenating strings into innerHTML.
"""
from __future__ import annotations

import pytest

from tests.ui.browser import find_browser, run_test_page

BROWSER = find_browser()
pytestmark = pytest.mark.skipif(BROWSER is None, reason="no Chromium-based browser installed")


@pytest.fixture(scope="module")
def results():
    # The localTime check needs a zone with an offset -- in UTC a stored time read as local time would pass -- and
    # Linux machines and CI runners often run in UTC. Chromium takes its zone from TZ.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TZ", "Europe/Berlin")
        return run_test_page(BROWSER, "tests/ui/kit_js_tests.html")


EXPECTED = [
    "typedFields: what the browser draws by itself is not typed; a ticked checkbox goes back by its value",
    "updateKeeping: what is typed stays through a redraw, with the focus and the caret; for another record it goes",
    "selectRow takes a list without a table, and no id marks no row",
    "a section title is upper case; a count or a name in it stays as written",
    "the toast region is there and open before the first toast, a live region a screen reader already knows",
    "scrollerOf finds the box that scrolls an element up and down, else the page",
    "keepInSight brings an item into sight in a list that scrolls up and down, and in the page itself",
    "on a phone a table lays out as cards, each value under its column, and nothing scrolls sideways",
    "html escapes interpolated markup",
    "html keeps nested html and joins arrays",
    "status draws a state as icon, tone and word, an unknown one as pending, and escapes what it shows",
    "trusted markup passes unchanged",
    "jsonView escapes keys and strings",
    "jsonView shows every level, strings as text with their line breaks, arrays as lists",
    "yamlCode keeps the text and colours keys, values, comments, a block over blank lines and a quote over lines",
    "native confirm is refused, not blocking",
    "a dialog resolves with the pressed action",
    "a prompt resolves with the typed text",
    "dismissing a dialog resolves null",
    "tabs switch their panels",
    "the arrow keys pass over a hidden tab",
    "a tab row with data-pk-tabs-keep keeps the tab chosen through a reload and says so; one without keeps nothing",
    "tabs are as wide as their text while they fit, give way down to five characters, then the row scrolls; the wheel turns it and a chosen tab comes into sight",
    "a tab row in a column short of room keeps its height",
    "a row of page links scrolls as tabs do: its current page in sight from the start, the wheel turns it",
    "autoRefresh starts and stops",
    "api turns an HTTP error into ApiError",
    "overlays cast a shadow",
    "an empty tab list does not break the kit",
    "tabs are wired once however often initTabs runs",
    "pk-refresh falls back to a sane interval",
    "icon escapes its size",
    "api reports a broken body like any other failure",
    "a frame that is not the shell answers dialogs itself",
    "tabs rendered later still switch",
    "the handshake delivers early calls and visibility",
    "a tick missed while the panel was out of sight is caught up once it is back",
    "a page with unsaved input asks before it is left, until it is saved",
    "withBusy guards every control of a NodeList",
    "api refuses latest for a raw response",
    "a row to choose keeps the keyboard focus through a redraw",
    "a pane stuck beside a list fits the scroll area beneath the page head",
    "framed, the toolbar_start block sits at the left edge, the toolbar right, and keeps an otherwise empty head",
    "a menu opens at its button",
    "a menu stays inside the window however wide or tall it is",
    "a theme change reaches its listeners once",
    "a destructive dialog starts on the safe button",
    "the kit speaks the language the page declares",
    "api with latest abandons the older call of that name, quietly",
    "an abandoned call stays abandoned while its body is still being read",
    "a call asks in the language of the page, unless the caller names one",
    "pluginBase finds the plugin above its static folder",
    "update draws only a changed answer",
    "localTime reads a stored time as UTC, in the viewer’s date format; relative in the page language",
    "formQuery leaves empty fields out, setQuery writes the URL without a reload",
    "withBusy disables its controls while it runs and ignores a second call",
    "placeMenu can match the width of its anchor, and leaves a menu its own width otherwise",
    "copyText copies and says so, a refusal is an error toast",
    "a toast is shown above an open modal dialog and its backdrop",
    "notice shows a callout of its kind and hides it again",
    "emptyState and skeleton draw kit components",
    "a status badge carries the mark of its tone, never its colour alone; one with an icon of its own keeps only that",
    "severityBadge speaks the page language and sets critical apart from high",
    "pk-pager steps inside its pages and says where it is",
    "a data-pk-select row is chosen by click and Enter, not through its controls",
    "selectTab shows the named tab without a click",
    "isDark follows the theme choice",
    "pk-refresh with auto refreshes from the start, and its button stops it",
    "pk-refresh remembers the viewer's interval and pause per page",
    "a side pane gets the width the viewer last dragged it to, keeps a new one per pane, and resizes at its corner",
    "a side pane folds away and back with its toggle, and a panel opened again finds it as the viewer left it",
    "a panel in a tab of its own offers ScarabHive with the page it shows when followed, all sessions included while it shows them",
    "a refresh says whether the viewer or the timer asked",
    "pk-refresh idle ticks at its own pace while the panel says nothing runs, at the chosen one while something does, and a click always loads",
    "pk-refresh live refreshes on a run event of the session shown at any depth, once per wave, held while hidden, once on a reopened stream, offers only reloading now, a stored pause notwithstanding, and lets go when removed",
    "pk-refresh mark refreshes when its change mark moves, not on the first version heard, not on a run event, nor on a reopened stream telling the same version, and offers only reloading now",
    "hidden hides whatever display a component sets",
    "a panel pushed narrow scrolls sideways with its scrollbar in view, and prose tables still wrap",
    "a sortable table sorts by the head the viewer clicks: numbers biggest first, text A to Z, a second click reverses",
    "a chosen order holds through a re-render and follows its head when a column comes or goes, empty cells last",
    "the order the markup names holds until the viewer picks one, and ties keep the rendered order",
    "timestamps sort as points in time, with or without a fraction of a second, in any offset, and without one as UTC",
    "a column sorts as numbers only when all its values but the blank ones are numbers, else all as text, whatever order the rows came in",
    "a head holding a control of its own is left as it is",
    "the order a viewer picks outlives a reload of the panel, and only a plain name of the last few is kept",
    "the keyboard stays on the column head it sorted with when the table is drawn anew",
    "a column takes the width its edge is dragged to, cuts its text with a whole one on hover, keeps the width through a re-render and fits its content on a double click",
    "following the chat the session control names it, and with no choice to make it keeps out of the way",
    "the scope picked says what a panel asks about, and the scope already shown asks nothing",
    "a link pins a panel to a session: the control names it, and the way back keeps the rest of the link",
    "the session control still reports the chat switching after it was moved in the page",
    "a page the shell opened set to all sessions starts on all of them, a shell docking it hears so, and a scope picked there drops that start from the address",
    "markdown formats text, keeps raw HTML as text, refuses script links and remote images, opens links outside the panel",
    "a markdown textarea gets a toolbar: bold wraps and unwraps the word, lists skip blank lines, a line break ends the selection, the preview shows it formatted, the caption stays the textarea's",
    "a resizable dialog comes back at the size it was dragged to",
    "an icon picker is a set of radios: the form carries the pick, an unknown one picks the first, labels name the icon",
    "an editable cell opens on a click, Enter hands a number on as a number, Escape drops what was typed",
    "Tab takes the cell and opens the next one, the arrows move between cells, a rejected save puts the old value back",
    "a cell below its minimum stays open on Enter; while a cell is open update() waits and draws when it closes",
    "a select cell offers its options and shows the label of the one picked",
    "a held-back draw comes before the value taken, and a draw that went stale meanwhile is dropped",
    "a required cell refuses empty, an unchanged odd value is not handed on, a hidden cell is skipped by Tab",
    "a save rejected while its cell is open again leaves the open input alone; two tables keep their keys apart",
    "a cell left by a mouse press draws after the click, so the click lands on what was under the pointer",
    "stat draws a figure with its label, value, sub-line and tone, a button only to click or toggle, and escapes what it shows",
    "dueBadge says overdue, soon or later against a fixed clock, a date is due by its end, in the page language",
    "a countdown ticks every second only while the panel is in sight, on one timer that stops when the last one goes",
    "filePicker lists folders and files, opens a folder, chooses only a file, and a double click takes one",
    "folderPicker lists folders, moves and opens with the keys, goes up, says a refusal in the dialog, and resolves the choice or null",
]


@pytest.mark.parametrize("name", EXPECTED)
def test_panel_kit(results, name):
    assert results.get(name) == "ok", results


def test_every_check_the_page_ran_is_one_this_list_knows(results):
    """The list is what turns a check into a test: one added to the page but not
    here ran and was never looked at. (test_shell_browser.py keeps the same guard,
    after six checks were found in exactly that state.)"""
    unexpected = sorted(set(results) - set(EXPECTED))
    assert not unexpected, f"checks the page ran that EXPECTED does not name: {unexpected}"
