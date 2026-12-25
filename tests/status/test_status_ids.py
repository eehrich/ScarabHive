"""What a request id says about its place, read the same way by the server and by the page."""
import re
from pathlib import Path

import pytest

from agent_system.tools.status import StatusBus, StatusEvent
from agent_system.core.status_ids import ID_LEVEL, parse_request_id_hierarchy

SUBRUNS_JS = Path(__file__).resolve().parents[2] / "static" / "js" / "chat" / "subruns.js"


@pytest.mark.parametrize("request_id, base_id, suffixes, parent_id", [
    ("abc123", "abc123", [], None),
    ("abc123_001", "abc123", ["001"], "abc123"),
    ("abc123_001_002", "abc123", ["001", "002"], "abc123_001"),
    ("agent_web_001_002", "agent_web", ["001", "002"], "agent_web_001"),
    ("run_007_async_a1b2", "run", ["007", "async_a1b2"], "run_007"),
    # a sub-agent's own call: read level by level from the left, "run_007_sub_a1_003" would hang under "run_sub_a1_003"
    ("run_007_sub_a1_003", "run", ["007", "sub_a1", "003"], "run_007_sub_a1"),
    ("run_007_sub_cont_a1", "run", ["007", "sub_cont_a1"], "run_007"),
    ("run_007_sub_a1_minlen_2", "run", ["007", "sub_a1", "minlen_2"], "run_007_sub_a1"),
    ("async_xy12ab", "async_xy12ab", [], None),  # nothing above it
    # an agent's calls are counted on past 999, and "%03d" then writes as many digits as there are
    ("ab12_999", "ab12", ["999"], "ab12"),
    ("ab12_1000", "ab12", ["1000"], "ab12"),
    ("ab12_1000_001", "ab12", ["1000", "001"], "ab12_1000"),
    ("ab12_12345_sub_x1", "ab12", ["12345", "sub_x1"], "ab12_12345"),
    # no call's number: it has more than three digits only without a leading zero
    ("worker_0001", "worker_0001", [], None),
    ("abc_12", "abc_12", [], None),
    # a level needs something it hangs under
    ("_001", "_001", [], None),
    ("", "", [], None),
])
def test_an_id_is_read_level_by_level_from_its_right_edge(request_id, base_id, suffixes, parent_id):
    assert parse_request_id_hierarchy(request_id) == {
        "base_id": base_id, "suffixes": suffixes, "depth": len(suffixes), "parent_id": parent_id,
        "is_root": parent_id is None}


async def test_a_status_line_of_the_thousandth_call_names_its_run():
    event = StatusEvent(server="agent", request_id="ab12_1000", message="working")
    await StatusBus().publish(event)
    assert event.to_dict()["tree"] == {"parent_id": "ab12", "depth_level": 1}


def test_the_page_reads_ids_with_the_same_pattern():
    in_js = re.search(r"const ID_LEVEL = /(.+)/;", SUBRUNS_JS.read_text(encoding="utf-8"))
    assert in_js and in_js.group(1) == ID_LEVEL.pattern
