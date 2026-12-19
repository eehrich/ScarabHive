"""Writing a bundle: a concept, the log, the index."""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

from filelock import Timeout

from agent_system.core.request_context import outside_content_read

from . import core
from .base import OUTSIDE_CONTENT_KEY, OkfBase, _outside_of, _status_of, _valid
from .storage import LOCK_TIMEOUT_S, _atomic_write, _exclusive, _keep_frontmatter, _read_by

logger = logging.getLogger(__name__)


class WriteTools(OkfBase):
    """Writing a bundle: a concept, the log, the index."""

    async def write_concept(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Write (create/overwrite) a concept. Enforces the format: a non-empty
        ``type`` frontmatter field is required, else the write is rejected.
        Existing extra frontmatter keys are preserved on overwrite."""
        status = _status_of(params)
        if self._read_only:
            await status.error("OKF server is read-only")
            return {"status": "error", "error": "OKF server is read-only"}
        try:
            root = self._resolve_bundle(params.get("bundle", ""))
            abs_path = self._resolve_concept(root, params.get("path", ""))
        except ValueError as e:
            await status.error(str(e))
            return {"status": "error", "error": str(e)}

        # Reserved filenames are NOT concepts (spec MUST) — the producer tool
        # must refuse to write a concept there (use append_log / reindex).
        rel_path = params.get("path", "")
        if core.is_reserved(rel_path):
            msg = (f"'{rel_path}' is a reserved OKF filename "
                   f"(index.md/log.md) — use {self.name}_append_log / {self.name}_reindex")
            await status.error(msg)
            return {"status": "error", "error": msg}
        # Only .md files are concepts: anything else answered ok and was never
        # seen by list, search or validate again.
        if not abs_path.name.endswith(".md"):
            msg = f"concept path '{rel_path}' must end in .md"
            await status.error(msg)
            return {"status": "error", "error": msg}

        frontmatter = params.get("frontmatter")
        # None = not sent: an update of the frontmatter alone keeps the body
        # instead of wiping the page.
        body = params.get("body")
        if not isinstance(frontmatter, dict):
            msg = "'frontmatter' must be an object with at least a 'type'"
            await status.error(msg)
            return {"status": "error", "error": msg}

        # A run that read outside content writes knowledge a later run is given unasked: the concept says so,
        # whatever the caller's frontmatter says (an injected text would leave the key out).
        read = outside_content_read()

        def _write() -> Dict[str, Any]:
            # Read, merge and write as ONE step under the bundle lock: a
            # concurrent writer must not slip between the read and the write, or
            # its frontmatter keys are silently dropped on the next overwrite.
            # Overwrite deep-merges the caller's frontmatter INTO the existing
            # one, mutating the parsed CommentedMap so comments/order/quoting
            # and nested producer keys survive (spec: preserve unknown keys).
            existing_fm, existing_body = None, ""
            existed = abs_path.is_file()
            if existed:
                existing_fm, existing_body, _e = core.parse_frontmatter(
                    abs_path.read_text(encoding="utf-8"))
            # Read before the merge, which changes the parsed map in place.
            marked_before = set(_outside_of(existing_fm))
            merged = core.merge_frontmatter(existing_fm, frontmatter)
            # Kept through every later write, whatever its frontmatter says (null removes a key in the merge):
            # an injected text could ask for that. Only an edit of the file by hand removes it.
            kept = marked_before | set(_outside_of(merged)) | read
            if kept:
                merged[OUTSIDE_CONTENT_KEY] = sorted(kept)

            text = core.dump_frontmatter(
                merged, existing_body if body is None else str(body))
            findings = core.validate_concept_text(rel_path, text)
            errors = [f for f in findings if f.severity == "error"]
            if errors:
                return {"status": "error",
                        "error": errors[0].message,
                        "findings": [f.__dict__ for f in errors]}

            abs_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(abs_path, text)
            return {"status": "ok", "path": rel_path, "bytes": len(text),
                    "_existed": existed}

        try:
            result = await _exclusive(root, _write)
        except Timeout:
            msg = (f"another writer is holding the OKF bundle lock "
                   f"(> {LOCK_TIMEOUT_S:.0f}s) — try again")
            await status.error(msg)
            return {"status": "error", "error": msg}

        if result["status"] == "error":
            await status.error(f"{rel_path} rejected: {result['error']}")
            return result

        existed = result.pop("_existed")
        await status.end(
            f"{'updated' if existed else 'created'} {rel_path} — {result['bytes']} bytes"
            + (f", type={frontmatter.get('type')}" if frontmatter.get("type") else "")
        )
        return result

    async def append_log(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Append an entry to a directory's ``log.md`` (ISO date, newest first).
        ``date`` MUST be supplied by the caller (YYYY-MM-DD) — the server never
        reads the clock (determinism + project UTC discipline)."""
        status = _status_of(params)
        if self._read_only:
            await status.error("OKF server is read-only")
            return {"status": "error", "error": "OKF server is read-only"}
        try:
            root = self._resolve_bundle(params.get("bundle", ""))
        except ValueError as e:
            await status.error(str(e))
            return {"status": "error", "error": str(e)}
        subdir = (params.get("dir") or "").strip("/")
        date = params.get("date")
        action = params.get("action", "Update")
        desc = params.get("description", "")
        if not date or not _valid(r"^\d{4}-\d{2}-\d{2}$", str(date), dt.date):
            await status.error("'date' must be YYYY-MM-DD")
            return {"status": "error", "error": "'date' must be YYYY-MM-DD"}

        time_str = str(params.get("time") or "").strip()
        if time_str:
            if not _valid(r"^\d{2}:\d{2}(:\d{2})?$", time_str, dt.time):
                await status.error("'time' must be HH:MM or HH:MM:SS")
                return {"status": "error", "error": "'time' must be HH:MM or HH:MM:SS"}
        else:
            time_str = self._clock_time_for(str(date))
        log_dir = self._resolve_dir(root, subdir)
        if log_dir is None:
            await status.error("'dir' escapes the bundle")
            return {"status": "error", "error": "'dir' escapes the bundle"}
        log_path = log_dir / core.LOG_FILENAME
        # An entry written after outside content: the log says so in its frontmatter, kept through later entries,
        # as a concept does (write_concept) -- read_concept shows it.
        read = outside_content_read()

        def _append() -> None:
            # THE race that matters in practice: a log append is read-whole-file,
            # prepend, write-whole-file. Two of them interleaved lose an entry
            # outright, and nothing reports it — the tool returns ok to both.
            existing = (log_path.read_text(encoding="utf-8")
                        if log_path.is_file() else None)
            fm, body, _err = core.parse_frontmatter(existing) if existing else (None, "", None)
            text = core.append_log_entry(existing if fm is None else body, str(date), str(action),
                                         str(desc), time_str or None)
            kept = set(_outside_of(fm)) | read
            if kept:
                fm = fm if fm is not None else {}
                fm[OUTSIDE_CONTENT_KEY] = sorted(kept)
            if fm:
                text = core.dump_frontmatter(fm, text)
            log_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write(log_path, text)

        try:
            await _exclusive(root, _append)
        except Timeout:
            msg = (f"another writer is holding the OKF bundle lock "
                   f"(> {LOCK_TIMEOUT_S:.0f}s) — try again")
            await status.error(msg)
            return {"status": "error", "error": msg}

        rel = self._bundle_rel(root, log_path)
        await status.end(
            f"logged to {rel} — {date}{' ' + time_str if time_str else ''} {action}")
        return {"status": "ok", "path": rel, "date": str(date),
                "time": time_str or None}

    def _clock_time_for(self, date_iso: str) -> str:
        """``HH:MM:SS`` for an entry dated TODAY, else ``""``.

        The caller supplies the date, so it may well be a past one (a backfilled
        entry). Stamping the current clock time onto it would not be a missing
        detail but a wrong one, so the time is simply omitted there.

        Both values come from ``get_datetime_context`` — the very function that
        produces the agent's ``{{ current_date }}``. Reading the clock here
        directly would work today and drift the moment the timezone handling
        changes on one side only; a UTC time beside a local date disagrees by
        hours, and around midnight by a whole day.
        """
        from agent_system.utils.prompt_renderer import get_datetime_context

        ctx_cfg = getattr(self.system_config, "context", None)
        tz = getattr(ctx_cfg, "timezone", None)
        location = getattr(ctx_cfg, "location", None)
        now = get_datetime_context(tz if isinstance(tz, str) else "UTC",
                                   location if isinstance(location, str) else "")
        return now["current_time"] if now["current_date"] == date_iso else ""

    @staticmethod
    def _index_description(concept: "core.Concept") -> Optional[str]:
        """Description as it appears in index.md, retirement made visible.

        index.md is the entry point a reader opens first — leaving the
        marker to list/search would hide it exactly where the overview is
        formed. Prefixed rather than appended so it survives a truncated
        line.
        """
        desc = concept.description
        if concept.lifecycle_status != "deprecated":
            return desc
        return f"[deprecated] {desc}" if desc else "[deprecated]"

    async def reindex(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """(Re)generate ``index.md`` from concept frontmatter descriptions.

        With ``dir``: that directory only, one level (unchanged historic
        behaviour — deeper concepts belong to their own subdir index).

        Without ``dir``: the WHOLE bundle, recursively — one ``index.md``
        per directory that holds concepts (spec form, one level each), and
        every index links its child-directory indexes with the subtree
        concept count. Before 2026-08-19 the root call indexed one level
        and silently dropped everything deeper: a bundle organised into
        subdirectories (a library: /topics, /axes, …) produced a
        near-empty root index that read like an empty library.
        """
        status = _status_of(params)
        if self._read_only:
            await status.error("OKF server is read-only")
            return {"status": "error", "error": "OKF server is read-only"}
        try:
            root = self._resolve_bundle(params.get("bundle", ""))
        except ValueError as e:
            await status.error(str(e))
            return {"status": "error", "error": str(e)}
        subdir = (params.get("dir") or "").strip("/")
        index_dir = self._resolve_dir(root, subdir)
        if index_dir is None:
            await status.error("'dir' escapes the bundle")
            return {"status": "error", "error": "'dir' escapes the bundle"}
        prefix = "/" + subdir + "/" if subdir else "/"
        heading = params.get("heading") or (subdir.split("/")[-1].title() if subdir else "Contents")
        index_path = index_dir / core.INDEX_FILENAME

        def _reindex() -> Tuple[int, int]:
            # The bundle scan belongs inside the lock too: an index built from a
            # listing taken before a concurrent write would be published as
            # current while already missing that concept.
            bundle = self._load_bundle(root)

            if subdir:
                # Historic single-directory mode: one level of `dir`.
                entries: List[Tuple[str, Optional[str]]] = []
                for p, c in sorted(bundle.concepts.items()):
                    if not p.startswith(prefix):
                        continue
                    rest = p[len(prefix):]
                    if "/" in rest:  # deeper — belongs to a subdir index
                        continue
                    entries.append((p, self._index_description(c)))
                text = core.render_index(entries, heading=heading)
                index_dir.mkdir(parents=True, exist_ok=True)
                _atomic_write(index_path, _keep_frontmatter(index_path, text,
                                                            _read_by(bundle, [p for p, _ in entries])))
                return len(entries), 1

            # Root mode: recursive. One index.md per directory with concepts;
            # each index links its child-directory indexes with the subtree
            # concept count.
            by_dir: Dict[str, List[Tuple[str, Optional[str]]]] = {}
            subtree: Dict[str, int] = {"": 0}
            for p, c in sorted(bundle.concepts.items()):
                d = str(PurePosixPath(p.lstrip("/")).parent)
                d = "" if d == "." else d
                by_dir.setdefault(d, []).append((p, self._index_description(c)))
                cur = d
                while True:
                    subtree[cur] = subtree.get(cur, 0) + 1
                    if not cur:
                        break
                    parent = str(PurePosixPath(cur).parent)
                    cur = "" if parent == "." else parent
            children: Dict[str, List[str]] = {}
            for d in subtree:
                if d:
                    parent = str(PurePosixPath(d).parent)
                    parent = "" if parent == "." else parent
                    children.setdefault(parent, []).append(d)

            written = 0
            for d in sorted(subtree):
                entries = list(by_dir.get(d, []))
                for child in sorted(children.get(d, [])):
                    n = subtree[child]
                    entries.append((
                        f"/{child}/{core.INDEX_FILENAME}",
                        f"{n} concept(s)",
                    ))
                d_heading = (
                    d.split("/")[-1].title() if d
                    else (params.get("heading") or "Contents")
                )
                text = core.render_index(entries, heading=d_heading)
                target_dir = (root / d) if d else root
                target_dir.mkdir(parents=True, exist_ok=True)
                target = target_dir / core.INDEX_FILENAME
                _atomic_write(target, _keep_frontmatter(target, text,
                                                        _read_by(bundle, [p for p, _ in by_dir.get(d, [])])))
                written += 1
            return subtree.get("", 0), written

        try:
            count, written = await _exclusive(root, _reindex)
        except Timeout:
            msg = (f"another writer is holding the OKF bundle lock "
                   f"(> {LOCK_TIMEOUT_S:.0f}s) — try again")
            await status.error(msg)
            return {"status": "error", "error": msg}

        rel = self._bundle_rel(root, index_path)
        # The only one of the nine tools whose end line named no subject.
        subject = params.get("bundle", "")
        if subdir:
            subject = f"{subject}/{subdir}"
        await status.end(
            f"regenerated {written} index file(s), {count} concept(s) "
            f"-- {subject[:60]}"
        )
        return {"status": "ok", "path": rel, "entries": count, "indexes": written}

    # ------------------------------------------------------------------
    # Consumer hook — fold a bundle into agent context (opt-in per agent)
    # ------------------------------------------------------------------
