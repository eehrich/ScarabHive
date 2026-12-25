"""The levels of a request id: which run or call a call ran under, read from the id alone.

``abc123`` is a run, ``abc123_001`` its first call and ``abc123_001_002`` a call under that one. An agent called as
a tool runs under the call's own id. The runs sub_agent_manager starts hang under their call as ``_sub_<id>``,
``_sub_cont_<id>`` (continued), ``_async_<id>`` and ``_minlen_<n>`` (a retry).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

#: One level, at the right edge only: peeled off anywhere, "abc_001_sub_x" would become "abc_sub_x", an id nobody
#: has. A call's number is written with three digits, from 1000 on with as many as it has: an agent counts for as
#: long as it lives. static/js/chat/subruns.js (ID_LEVEL) reads ids with the same pattern.
ID_LEVEL = re.compile(r"_((?:sub_cont|sub|async|minlen)_[0-9a-zA-Z]+|\d{3}|[1-9]\d{3,5})$")


def parse_request_id_hierarchy(request_id: str) -> Dict[str, Any]:
    """What an id says about its place: ``base_id`` and ``suffixes`` (its levels), ``depth`` (their number),
    ``parent_id`` (the id one level up, None without one) and ``is_root``."""
    suffixes: List[str] = []
    base_id = request_id or ""
    while (level := ID_LEVEL.search(base_id)) and level.start() > 0:
        suffixes.insert(0, level.group(1))
        base_id = base_id[:level.start()]
    parent_id = "_".join([base_id, *suffixes[:-1]]) if suffixes else None
    return {
        "base_id": base_id,
        "suffixes": suffixes,
        "depth": len(suffixes),
        "parent_id": parent_id,
        "is_root": parent_id is None,
    }
