"""A run's journal read backwards: what a rewind drops, where a fork starts, the key steps and how two runs differ."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from plugins.stategraph.model.code import fingerprint

from .activity import _IN_ENDING
from .run_constants import _STEP, _STEPLESS, failed_transiently

#: The journal rows a resume set aside (rewound_rows): kept under this prefix -- what they cost still counts (spend),
#: the panel lists them, a mock's $visits counts their visits -- and never replayed or forked: a resume's journal load
#: skips them but for that count, and no lookup of a fork matches a key under it.
REWOUND = "rewound."
#: A composite's attempt right after its key: ``a<n>/`` the n-th, nothing the first (activity._ATTEMPT).
_ATTEMPT_BELOW = re.compile(r"a(\d+)/")


class NotRewindable(ValueError):
    """A run that ended on a resumable failure its resume cannot run again alone (rewound_rows says why)."""


def _resumable_error(row: dict[str, Any]) -> bool:
    return row.get("status") == "error" and bool(((row.get("data") or {}).get("error") or {}).get("resumable"))


def _transient_error(row: dict[str, Any]) -> bool:
    return row.get("status") == "error" and failed_transiently((row.get("data") or {}).get("error"))


def rewound_rows(rows: list[dict[str, Any]], *, transient: bool = False) -> list[dict[str, Any]]:
    """The rows a resume sets aside in a run that ended on a resumable failure (docs/stategraph_design.md §5.3), so
    that activity runs again and nothing else does -- with ``transient``, on a transient one (TRANSIENT_ERRORS: the
    same request again, service._by_key): the innermost activity whose error is resumable and ended the
    run (each one, when several did -- two items of one map) with every row below it; the composites it was in
    (their outcome was its); and in every frame on its path, what came after it -- later steps and the frame's end
    with its finally and close activities. A sibling the failure cancelled (fail: fast, a quorum) has no outcome,
    only its ``started`` row: its innermost started row is set aside the same way, but of what ran below it only
    its frame's end -- the steps it had finished replay, a wait it stood in goes on. Everything else replays: the
    steps before, a map's other items, and edits.

    The failure that ended the run is the one whose every enclosing composite ended on it too: a refused branch a
    quorum outvoted, or a finally's failure (swallowed), ended nothing. Raises NotRewindable when a frame on its path
    (or below a cancelled sibling) has resources its end closed (their close activity ran): the steps before would
    replay with them closed. A resource without a close stays as it was opened."""
    activities = {r["key"]: r for r in rows if r["kind"] == "activity" and not r["key"].startswith(REWOUND)}
    reached: dict[str, int] = {}  # each frame's last step taken (a failure's trace is none)
    for r in rows:
        if not r["key"].startswith(REWOUND) and (r["kind"] == "activity" or r.get("status") == "step"):
            for prefix, step in key_steps(r["key"] if r["kind"] == "activity" else _head(r["key"])):
                reached[prefix] = max(reached.get(prefix, step), step)

    def ended_its_frame(row: dict[str, Any]) -> bool:
        """The frame went no further than the activity's step: a resumable error is never caught, a transient
        one an error transition may have handled -- the run went on, and that step is done."""
        steps = key_steps(row["key"])
        return not steps or reached.get(steps[-1][0], steps[-1][1]) <= steps[-1][1]

    failed = (lambda row: _transient_error(row) and ended_its_frame(row)) if transient else _resumable_error

    def ended_the_run(key: str) -> bool:
        return not _IN_ENDING.search(key) and all(
            failed(row) for k, row in activities.items() if key.startswith(f"{k}/"))

    stopped = [k for k, row in activities.items() if failed(row) and ended_the_run(k)]
    if not stopped:
        raise NotRewindable(f"its journal names no activity whose {'transient' if transient else 'resumable'} "
                            "failure ended it")
    within = {k for f in stopped for k in activities if f.startswith(f"{k}/")}  # the composites it ended
    cancelled = [k for k, row in activities.items() if row.get("status") == "started"  # not below a stopped one:
                 and any(k.startswith(f"{c}/") for c in within)                       # that goes aside whole
                 and not any(k.startswith(f"{f}/") for f in stopped if not any(
                     other.startswith(f"{f}/") for other in stopped))]   # (the innermost stopped ones)
    points = stopped + cancelled
    inner = [k for k in points if not any(other.startswith(f"{k}/") for other in points)]

    def open_frame(key: str) -> str:
        """The frame a cancelled composite had open: its current attempt's (``s0/b.a/m/``, ``s0/b.a/a2/m/``)."""
        attempt = int(((activities[key].get("data") or {}).get("attempt")) or 1)
        return f"{key}/m/" if attempt == 1 else f"{key}/a{attempt}/m/"

    for f in inner:  # the frames on its path -- and for a cancelled one, the frame it had open, which runs on
        frames = ({prefix for prefix, _ in key_steps(f)} | {f[:f.rfind("/m/") + 3] if "/m/" in f else ""}
                  | ({open_frame(f)} if f in cancelled else set()))
        held = {(p, k[len(p) + 2:].split("/", 1)[0]) for p in frames for k in activities if k.startswith(f"{p}r.")}
        closed = sorted(name for p, name in held if any(
            k.startswith(f"{p}end.") and k.endswith(f".close.{name}") for k in activities))
        if closed:
            raise NotRewindable(
                f"it stopped in a frame with resources ({', '.join(closed)}): its end closed them, and the steps a "
                "resume would replay used them -- fork it from the step it stopped at, or start it again")
    out = []
    for row in rows:
        key, kind = row["key"], row["kind"]
        base = key.split(":", 1)[0]
        if key.startswith(REWOUND) or kind == "edit" or (kind == "event" and key.startswith("pending:")):
            continue
        for f in inner:
            if base == f or base.startswith(f"{open_frame(f)}end" if f in cancelled else f"{f}/"):  # it, and what
                out.append(row)  # ran below it -- of a cancelled one only its open frame's end: its steps replay
                break
            if f.startswith(f"{base}/") and kind in ("activity", "trace"):  # a composite it was in
                out.append(row)
                break
            if any(base.startswith(prefix) and (base[len(prefix):].startswith("end")
                                                or ((m := _STEP.match(base[len(prefix):])) and int(m.group(1)) > step))
                   for prefix, step in key_steps(f)):                     # after it, in a frame on its path
                out.append(row)
                break
    return out


def ended_without_outcome(rows: list[dict[str, Any]], *, terminal: bool) -> set[str]:
    """The keys of ``started`` activity rows that will never get an outcome: an activity a fail-fast join or a quorum
    cancelled, one below a composite that has its outcome (or resumed interrupted) -- and every one of a run that
    ended. Their rows stay ``started`` (rewound_rows reads them); a reader shows them as ended without an outcome,
    not as in flight. Read time only: the journal is not changed."""
    ended = {r["key"] for r in rows if r["kind"] == "activity" and r.get("status") in ("done", "error")}
    found = set()
    for row in rows:
        key = row["key"]
        if row["kind"] != "activity" or row.get("status") != "started" or key.startswith(REWOUND):
            continue
        if terminal or any(key[:at] in ended for at in range(len(key)) if key[at] == "/"):
            found.add(key)
    return found


def key_steps(key: str) -> list[tuple[str, int]]:
    """``s3/b.x/m/s5`` -> ``[("", 3), ("s3/b.x/m/", 5)]``: every frame a key passes and its step there."""
    found: list[tuple[str, int]] = []
    prefix, rest = "", key
    while True:
        match = _STEP.match(rest)
        if match:
            found.append((prefix, int(match.group(1))))
        elif not rest.startswith(_STEPLESS):
            break
        cut = rest.find("/m/")
        if cut < 0:
            break
        prefix, rest = prefix + rest[:cut + 3], rest[cut + 3:]
    return found


def _head(key: str) -> str:
    """``s3/m/s2:event`` -> ``s3/m/s2`` (suffixes follow the last colon; child labels use dots)."""
    return key.rpartition(":")[0] if ":" in key else key


def _fork_point_of(rows: list[dict[str, Any]], at_step: Optional[int]
                   ) -> tuple[int, list[dict[str, Any]], dict[str, Any]]:
    """Where a fork of the run with these journal rows runs live from, and its root resources' history there:
    ``(at, chain, sources)``.

    ``at``: ``at_step``, but never past the source's journal -- its last top-level step, or the one after it when
    that step has its result (an activity's end, an event, a timer): a fork runs nothing live before its fork point.
    ``sources``: the source's resource values at ``at``; ``chain``: the values before them, as the source's own
    history had them (a chain of forks) -- ``[{values, until}]``, each held for the top-level steps before until.
    """
    own: dict[str, Any] = {}  # the source's root resources as it opened (or forked) them
    forked: Optional[dict[str, Any]] = None  # the source is a fork: where its history begins
    opened_at_start: Optional[dict[str, Any]] = None  # ... a fork of an older engine, its resources forked at start
    last, ended = 0, set()
    for row in rows:
        kind, key, status, data = row["kind"], row["key"], row.get("status"), row.get("data") or {}
        name = key[2:] if key.startswith("r.") else ""
        if kind == "activity" and status == "done" and name and "." not in name and "/" not in name:
            own[name] = data.get("out")
        elif kind == "trace" and status == "fork_resources":
            forked = data
        elif kind == "trace" and status == "resource_sources":
            opened_at_start = data
        anchor = data.get("at", key) if kind == "edit" else key
        steps = [] if anchor.startswith(_STEPLESS) else key_steps(_head(anchor) if kind != "activity" else anchor)
        if steps and (kind != "trace" or status == "step"):
            last = max(last, steps[0][1])
            if (kind == "activity" and key == f"s{steps[0][1]}" and status in ("done", "error")
                    or kind in ("event", "timer") and key in (f"s{steps[0][1]}:event", f"s{steps[0][1]}:timer")):
                ended.add(steps[0][1])
    live_from = last + 1 if last in ended else last
    at = live_from if at_step is None else min(at_step, live_from)
    if forked is not None:
        history = [*(forked.get("chain") or []), {"values": dict(forked.get("sources") or {}), "until": forked["at"]}]
        if own:  # it reached its fork point: its own values from there on
            history.append({"values": {**history[-1]["values"], **own}, "until": None})
        else:  # it never opened its own: the source's held on
            history[-1] = {**history[-1], "until": None}
    elif opened_at_start is not None:
        history = [{"values": dict(opened_at_start), "until": 0}, {"values": {**opened_at_start, **own}, "until": None}]
    else:
        history = [{"values": own, "until": None}]
    chain = [entry for entry in history if entry["until"] is not None and entry["until"] <= at]
    sources = next(entry["values"] for entry in history if entry["until"] is None or entry["until"] > at)
    return at, chain, sources


def _key_hashes(ctx: Any) -> dict[str, str]:
    """Each top-level ctx key's hash (tokenized: a ctx that is a resource value whole has no keys)."""
    return {name: fingerprint(value)[:12] for name, value in ctx.items()} if isinstance(ctx, dict) else {}


#: A changed ctx key's value goes into the step row whole up to this many characters of JSON (DBG-6).
CHANGED_VALUE_CHARS = 2000


def _ctx_changes(before: dict[str, str], after: dict[str, str], ctx: Any) -> dict[str, Any]:
    """A step row's ``changed``: each top-level ctx key whose hash differs from the frame's previous step (the
    first step: from the machine's context), with its new value -- ``{"$size", "$hash"}`` when its JSON is longer
    than CHANGED_VALUE_CHARS, ``{"$gone": true}`` when the step removed it. Edits applied after a step's row
    show in the next one."""
    changed: dict[str, Any] = {}
    for name in sorted(set(before) | set(after)):
        if before.get(name) == after.get(name):
            continue
        if name not in after:
            changed[name] = {"$gone": True}
            continue
        text = json.dumps(ctx[name], ensure_ascii=False, default=str)
        changed[name] = ctx[name] if len(text) <= CHANGED_VALUE_CHARS else {"$size": len(text), "$hash": after[name]}
    return changed


def _step_difference(details: Optional[dict[str, Any]], now: dict[str, Any]) -> str:
    """What differs after a step, from the step row's per-key hashes and states (rows from before 2026-10-15 have
    neither: then only that something does)."""
    if not details:
        return "the context or the active states differ from the recorded run"
    found = []
    then, keys = details.get("keys") or {}, _key_hashes(now["ctx"])
    changed = sorted(name for name in set(then) | set(keys) if then.get(name) != keys.get(name))
    if changed:
        found.append(", ".join(f"ctx.{name}" + (" (new)" if name not in then else " (gone)" if name not in keys
                                                 else "") for name in changed[:8])
                     + (f" and {len(changed) - 8} more" if len(changed) > 8 else ""))
    if details.get("config") is not None and details["config"] != now["config"]:
        found.append(f"the active states (recorded {details['config']}, now {now['config']})")
    return f"{' and '.join(found) or 'the context'} differ from the recorded run"


def _deduplicated(guards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A transition row's guards as the dispatch evaluates them now. Before 2026-10-15 a choice evaluated the
    guard of the branch it picked twice in a row (both true); no dispatch does that any more -- a held guard is
    followed by its target's, never by itself -- so such a repeat is dropped."""
    kept: list[dict[str, Any]] = []
    for guard in guards:
        if (kept and guard.get("result") is True and kept[-1].get("result") is True
                and (guard.get("at"), guard.get("guard")) == (kept[-1].get("at"), kept[-1].get("guard"))):
            continue
        kept.append(guard)
    return kept


def _utc(seconds_from_now: float = 0.0) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds_from_now)).isoformat(timespec="milliseconds")


def _times_out(mock: Any) -> bool:
    """A wait state's mock that ends its wait as its time up would."""
    return isinstance(mock, dict) and mock.get("$timeout") is True


def row_event_due(row: dict[str, Any]) -> bool:
    """Whether a waiting run's row holds an event in its inbox that a waiting frame takes: sent, not taken yet (the
    stored view of another process's run, or a live run's view)."""
    view = row.get("view") or {}
    return row.get("status") == "waiting" and any(
        event.get("name") in (frame.get("accepts") or []) and event.get("frame") in (None, frame.get("prefix", ""))
        for frame in view.get("frames") or [] for event in view.get("inbox") or [])
