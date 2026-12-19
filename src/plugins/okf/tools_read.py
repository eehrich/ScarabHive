"""Reading a bundle: validate, read a concept, list, neighbours, subgraph, search."""

from __future__ import annotations

import logging
from typing import Any, Dict

from agent_system.utils.suggest import siblings_of, suggest_path

from . import core
from .base import (
    LIST_LIMIT,
    OUTSIDE_CONTENT_KEY,
    OkfBase,
    _concept_key,
    _outside_notice,
    _outside_of,
    _status_of,
)

logger = logging.getLogger(__name__)


class ReadTools(OkfBase):
    """Reading a bundle: validate, read a concept, list, neighbours, subgraph, search."""

    async def validate(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Check a bundle against OKF producer conformance (every concept has a
        non-empty ``type``); report broken links as warnings."""
        status = _status_of(params)
        try:
            root = self._resolve_bundle(params.get("bundle", ""))
        except ValueError as e:
            await status.error(str(e))
            return {"status": "error", "error": str(e)}
        bundle = self._load_bundle(root)
        report = core.validate_bundle(bundle)
        d = report.to_dict()
        # to_dict() already reports errors/warnings as COUNTS, not lists.
        await status.end(
            f"{params.get('bundle')}: {len(bundle.concepts)} concept(s), "
            f"{d.get('errors', 0)} error(s), {d.get('warnings', 0)} warning(s)"
            f" — {'conformant' if d.get('conformant') else 'NOT conformant'}"
        )
        return {"status": "ok", "bundle": params.get("bundle"),
                "concepts": len(bundle.concepts), **d}

    async def read_concept(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Return a concept's frontmatter (all keys preserved) and body."""
        status = _status_of(params)
        try:
            root = self._resolve_bundle(params.get("bundle", ""))
            abs_path = self._resolve_concept(root, params.get("path", ""))
        except ValueError as e:
            await status.error(str(e))
            return {"status": "error", "error": str(e)}
        if not abs_path.is_file():
            wanted = str(params.get("path") or "")
            known = list(self._load_bundle(root).concepts)
            hint = suggest_path(wanted, known)
            msg = f"concept not found: {wanted}"
            if hint:
                msg += f" — did you mean '{hint}'?"
            await status.error(msg)
            # Without the listing the agent can only guess again. With it, the
            # "not a typo, it genuinely is not written yet" case is visible too.
            return {"status": "error", "error": msg,
                    "did_you_mean": hint,
                    "available": siblings_of(wanted, known)}
        text = abs_path.read_text(encoding="utf-8")
        fm, body, err = core.parse_frontmatter(text)

        # Paged reading. A page can grow large without hitting the hard cap --
        # one measured at 70 KB (2026-08-06), about 17,000 tokens for ONE call,
        # which floods the context long before anything is cut. Line based.
        all_lines = body.split("\n")
        # A final line break is NOT a line. `split` yields an empty tail for
        # it; counting that reports a phantom line to a reader who has read
        # the whole page -- and the hint sends them after it.
        trailing_newline = bool(all_lines) and all_lines[-1] == ""
        if trailing_newline:
            all_lines = all_lines[:-1]

        start = max(1, int(params.get("start_line") or 1))
        count = params.get("line_count")
        # The schema says minimum: 1, but nothing checks it on this path. A
        # negative value would cut from the end and return some other slice
        # as the one asked for.
        count = max(1, int(count)) if count else None

        if all_lines and start > len(all_lines):
            msg = (f"start_line={start} is past the end: the page has "
                   f"{len(all_lines)} line(s). Nothing read.")
            await status.error(msg)
            return {"status": "error", "error": msg, "path": params.get("path"),
                    "lines_total": len(all_lines), "line_start": start}

        piece = all_lines[start - 1:(start - 1 + count) if count else None]
        rest = len(all_lines) - (start - 1) - len(piece)
        read_text = "\n".join(piece)
        # The final line break belongs to the last slice: `dump_frontmatter`
        # writes the body verbatim, so a read-write round trip would drop it.
        if trailing_newline and piece and rest == 0:
            read_text += "\n"
        # The answer is bounded by the bundle walk's per-file cap; a larger
        # page (a log only grows) stays readable in slices.
        if len(read_text.encode("utf-8")) > self._max_file_kb * 1024:
            msg = (f"the text asked for is larger than {self._max_file_kb} KB "
                   f"— read fewer lines with start_line/line_count")
            await status.error(msg)
            return {"status": "error", "error": msg, "path": params.get("path"),
                    "lines_total": len(all_lines), "line_start": start}

        await status.end(
            f"read {params.get('path')} — {len(text)} chars"
            + (f", lines {start}-{start + len(piece) - 1} of {len(all_lines)}"
               if (count or start > 1) else "")
            + (f", type={fm.get('type')}" if fm and fm.get("type") else "")
            + (" (frontmatter parse error)" if err else "")
        )
        out = {**_outside_notice([str(params.get("path"))] if _outside_of(fm) else []),
               "status": "ok", "path": params.get("path"),
               "frontmatter": dict(fm) if fm else None,
               "body": read_text,
               "parse_error": err,
               "lines_total": len(all_lines),
               "line_start": start,
               "lines_returned": len(piece)}
        # The rest must NOT go missing silently: whoever takes half a page for
        # the whole judges text they never saw.
        if rest > 0:
            out["lines_remaining"] = rest
            out["hint"] = (
                f"{rest} more line(s) — continue with "
                f"start_line={start + len(piece)}. Do NOT write this slice "
                f"back as 'body': that cuts the page to it."
            )
        return out

    async def list(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """List concepts in a bundle (optionally under a subdirectory), with
        type + description — the progressive-disclosure view index.md provides."""
        status = _status_of(params)
        try:
            root = self._resolve_bundle(params.get("bundle", ""))
        except ValueError as e:
            await status.error(str(e))
            return {"status": "error", "error": str(e)}
        subdir = (params.get("dir") or "").strip("/")
        bundle = self._load_bundle(root)
        prefix = "/" + subdir + "/" if subdir else "/"
        # ``lifecycle`` (spec §5.4) belongs in the overview: OKF does not
        # delete, it sets ``deprecated`` ("kept for links and history").
        # Without it a reader would have to open every concept to tell retired
        # knowledge from current -- and quote it as valid until then.
        items = [
            {"path": p, "type": c.type, "title": c.title,
             "description": c.description, "lifecycle": c.lifecycle_status,
             **({OUTSIDE_CONTENT_KEY: _outside_of(c.frontmatter)} if _outside_of(c.frontmatter) else {})}
            for p, c in sorted(bundle.concepts.items())
            if p.startswith(prefix)
        ]
        total = len(items)
        out = {**_outside_notice([i["path"] for i in items[:LIST_LIMIT] if OUTSIDE_CONTENT_KEY in i]),
               "status": "ok", "bundle": params.get("bundle"),
               "count": total, "concepts": items[:LIST_LIMIT],
               "version": bundle.version}
        # Bounded: a bundle may hold thousands of concepts.
        if total > LIST_LIMIT:
            out["omitted"] = total - LIST_LIMIT
            out["hint"] = (f"{total - LIST_LIMIT} more concept(s) not listed — "
                           f"narrow with 'dir' or use search.")
        await status.end(
            f"{total} concept(s) under {prefix} in {params.get('bundle')}"
            + (f", first {LIST_LIMIT} listed" if total > LIST_LIMIT else "")
        )
        return out

    async def neighbors(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Return the concepts a given concept links to (its graph neighbors),
        plus any broken links. This is the OKF 'graph, not just tree' surface."""
        status = _status_of(params)
        try:
            root = self._resolve_bundle(params.get("bundle", ""))
        except ValueError as e:
            await status.error(str(e))
            return {"status": "error", "error": str(e)}
        path = _concept_key(params.get("path", ""))
        bundle = self._load_bundle(root)
        if path not in bundle.concepts:
            known = list(bundle.concepts)
            hint = suggest_path(path, known)
            msg = f"concept not found: {path}"
            if hint:
                msg += f" — did you mean '{hint}'?"
            await status.error(msg)
            return {"status": "error", "error": msg,
                    "did_you_mean": hint,
                    "available": siblings_of(path, known)}
        neighbors = bundle.neighbors(path)
        broken = bundle.broken_links(path)
        await status.end(
            f"{path}: {len(neighbors)} neighbor(s)"
            + (f", {len(broken)} broken link(s)" if broken else "")
        )
        return {"status": "ok", "path": path,
                "neighbors": neighbors,
                "broken_links": broken}

    async def subgraph(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Breadth-first concept paths reachable from seed concept(s) within a
        depth — the mechanism for pulling a related cluster of context."""
        status = _status_of(params)
        try:
            root = self._resolve_bundle(params.get("bundle", ""))
        except ValueError as e:
            await status.error(str(e))
            return {"status": "error", "error": str(e)}
        seeds = params.get("seeds") or ([params["seed"]] if params.get("seed") else [])
        seeds = [_concept_key(s) for s in seeds]
        depth = params.get("depth")
        depth = min(5, max(0, int(1 if depth is None else depth)))
        bundle = self._load_bundle(root)
        paths = bundle.subgraph(list(seeds), depth=depth)
        await status.end(
            f"{len(paths)} concept(s) within depth {depth} of {', '.join(map(str, seeds)) or 'no seed'}"
        )
        return {"status": "ok", "seeds": seeds, "depth": depth,
                "concepts": paths, "count": len(paths)}

    async def search(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Rank a bundle's concepts by lexical relevance to a query. (Ranking is
        pluggable — an embedding ranker would replace the same seam.)"""
        status = _status_of(params)
        try:
            root = self._resolve_bundle(params.get("bundle", ""))
        except ValueError as e:
            await status.error(str(e))
            return {"status": "error", "error": str(e)}
        query = params.get("query", "")
        limit = min(50, max(1, int(params.get("limit") or 8)))
        await status.progress(f"Searching {params.get('bundle')} for '{query}'")
        bundle = self._load_bundle(root)
        ranked = self._rank_lexical(bundle, query, limit)
        # ``lifecycle`` belongs here too, not only in ``list``: for most
        # readers a search is the WAY INTO the bundle. Retired knowledge found
        # unmarked is quoted as valid -- ``deprecated`` would be invisible
        # exactly where it counts.
        results = [
            {"path": p, "score": round(s, 4),
             "type": bundle.concepts[p].type,
             "description": bundle.concepts[p].description,
             "lifecycle": bundle.concepts[p].lifecycle_status,
             **({OUTSIDE_CONTENT_KEY: _outside_of(bundle.concepts[p].frontmatter)}
                if _outside_of(bundle.concepts[p].frontmatter) else {})}
            for p, s in ranked
        ]
        await status.end(
            f"'{query}': {len(results)} hit(s)"
            + (f" — best {results[0]['path']} ({results[0]['score']})" if results
               else f" (searched {len(bundle.concepts)} concepts)")
        )
        return {**_outside_notice([r["path"] for r in results if OUTSIDE_CONTENT_KEY in r]),
                "status": "ok", "query": query, "count": len(results),
                "results": results}
