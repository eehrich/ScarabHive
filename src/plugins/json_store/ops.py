"""The manage_json tool and its operations."""

from __future__ import annotations

import copy
import logging
from typing import Any, Dict, List

from agent_system.utils.suggest import suggest_path

from .documents import JsonDocuments

logger = logging.getLogger(__name__)


class JsonOps(JsonDocuments):
    """The manage_json tool and its operations."""

    async def manage_json(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch to the operation handlers below."""
        operation = (params.get("operation") or "").strip()
        handlers = {
            "write": self.write,
            "read": self.read,
            "merge": self.merge,
            "merge_doc": self.merge_doc,
            "set_value": self.set_value,
            "delete_keys": self.delete_keys,
            "delete_doc": self.delete_doc,
            "undo": self.undo,
            "list": self.list_docs,
            "outline": self.outline,
            "stats": self.stats,
        }
        handler = handlers.get(operation)
        if not handler:
            return {"status": "error",
                    "error": f"Unknown or missing operation '{operation}'. "
                             f"Valid: {sorted(handlers)}"}

        # Before the dispatch, so that NO operation takes the private fallback --
        # a read in the wrong namespace is just as silent as a write.
        #
        # ponytail: detection, not prevention. The tool schema (schema.yaml)
        # still calls ``namespace`` "optional" and shares ``required`` with
        # all instances -- tightening it per instance would need a mechanism
        # in the MCP base. The guard thus costs ONE wasted LLM round instead
        # of five; rebuild it as prevention when a second instance has the
        # same need.
        if self._require_namespace and (params.get("namespace") in (None, "")):
            return {
                "status": "error",
                "error": (
                    "'namespace' is required on this store — pass the shared "
                    "store id you were given (the same value on every call). "
                    "Without it your documents land in a private, "
                    "per-session space that nobody else can read."
                ),
            }

        # Another process may have changed this namespace on disk since we last
        # looked; without this its changes were invisible and overwritten here.
        self._sync_namespace(self._ns(params))
        try:
            result = await handler(params)
        except (AttributeError, TypeError, ValueError) as e:
            # A parameter of the wrong JSON type (doc: 5, depth: "abc"): answer
            # like every other refusal, with a terminal status event.
            logger.warning("json_store: %s refused: %r", operation, e)
            result = {"status": "error",
                      "error": f"Invalid parameter for '{operation}': {e}"}

        # Exactly one terminal status event per operation — the handlers never
        # touch _status, so it can neither go missing nor be emitted twice.
        # Failures go through error() (ERROR phase) so the UI shows them as
        # failures, not as a green "completed".
        status = params.get("_status")
        if status is not None and isinstance(result, dict):
            try:
                if result.get("status") == "error":
                    doc = params.get("doc") or result.get("doc") or "?"
                    await status.error(f"{operation} '{doc}' failed: "
                                       f"{str(result.get('error'))[:150]}")
                else:
                    await status.end(self._status_line(operation, params, result))
            except Exception as e:  # pragma: no cover - status is best-effort
                logger.debug("json_store: status event failed: %s", e)
        return result

    # ------------------------------------------------------------------
    # Operation handlers
    # ------------------------------------------------------------------

    @staticmethod
    def _status_line(operation: str, params: Dict[str, Any],
                     result: Dict[str, Any]) -> str:
        """Human-readable one-liner for the UI's status stream.

        Built centrally so EVERY operation says what it did — a bare
        "completed" leaves the operator guessing which of nine operations on
        which document just finished.
        """
        doc = result.get("doc") or params.get("doc") or "?"
        chars = result.get("chars")
        size = f" ({chars} chars)" if chars is not None else ""

        if operation == "write":
            verb = "replaced" if result.get("replaced") else "wrote"
            return f"{verb} '{doc}'{size}"
        if operation == "read":
            path = result.get("path")
            where = f"'{doc}'.{path}" if path else f"'{doc}'"
            return f"read {where}{size}"
        if operation in ("merge", "merge_doc"):
            keys = result.get("merged_keys") or []
            shown = ", ".join(str(k) for k in keys[:4])
            more = f" +{len(keys) - 4}" if len(keys) > 4 else ""
            detail = f" [{shown}{more}]" if shown else ""
            if operation == "merge_doc":
                head = f"merged '{result.get('merged_from', params.get('source'))}' → '{doc}'"
            else:
                head = f"merged into '{doc}'"
            created = " (created)" if result.get("created") else ""
            return f"{head}{created}{detail}{size}"
        if operation == "set_value":
            return f"set '{doc}'.{result.get('set_path', params.get('path'))}{size}"
        if operation == "delete_keys":
            deleted, missing = result.get("deleted") or [], result.get("missing") or []
            tail = f", {len(missing)} not found" if missing else ""
            return f"deleted {len(deleted)} key(s) from '{doc}'{tail}"
        if operation == "delete_doc":
            return f"deleted doc '{result.get('deleted', doc)}'"
        if operation == "list":
            return f"listed {result.get('count', 0)} doc(s)"
        if operation == "outline":
            return f"outline of '{doc}'"
        if operation == "stats":
            n_terms = len(result.get("recurring_terms", []))
            return (f"stats of '{doc}': {n_terms} recurring term(s) across "
                    f"{result.get('n_children', 0)} children")
        if operation == "undo":
            left = result.get("snapshots_left", 0)
            undone = result.get("undone", "?")
            if result.get("deleted"):
                return f"undid {undone} → deleted '{doc}' ({left} undo(s) left)"
            return f"undid {undone} → '{doc}'{size} ({left} undo(s) left)"
        return f"{operation} '{doc}'"  # pragma: no cover - future operations

    async def write(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Create a document. Give ``doc`` to name it yourself, or OMIT it to get
        a fresh collision-free id back (best for parallel writers — each gets its
        own document with no name coordination). ``if_exists`` ('error' default —
        catch a name collision / 'replace' — overwrite on purpose) applies only to
        a named doc; an auto-id is always a fresh create."""
        name = (params.get("doc") or "").strip()
        bucket = self._bucket(params)
        if name:
            # Ownership first: otherwise a foreign doc answers "already exists,
            # use if_exists='replace'" — an invitation to retry that only then
            # hits the owner check. One wasted turn and a misleading hint.
            denied = self._write_guard(params, name)
            if denied:
                return denied
            if_exists = (params.get("if_exists") or "error").lower()
            if if_exists not in ("error", "replace"):
                return {"status": "error", "error": "if_exists must be 'error' or 'replace'"}
            exists = name in bucket
            if exists and if_exists == "error":
                return {"status": "error",
                        "error": f"Document '{name}' already exists. Use a unique doc id, "
                                 f"or if_exists='replace' to overwrite on purpose."}
        else:
            # No name given: mint a fresh collision-free id so parallel writers
            # never clobber each other. The caller returns this id to whoever
            # merges it (coordinator / panel moderator).
            name = self._new_doc_id(bucket)
            exists = False
        try:
            value, repairs = self._extract_payload(params)
        except ValueError as e:
            return {"status": "error", "error": str(e)}

        return self._commit(params, name, value, op="write", replaced=exists,
                            **({"repairs": repairs} if repairs else {}))

    async def read(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Read a document (whole or sub-path) as canonical JSON."""
        bucket, name, err = self._require_doc(params)
        if err:
            return err
        value = bucket[name]
        path = (params.get("path") or "").strip()
        try:
            if path:
                value = self._resolve(value, self._split_path(path))
        except ValueError as e:
            return {"status": "error", "error": str(e)}
        text = self._canonical(value)
        if len(text) > self._max_read_chars:
            return {"status": "error",
                    "error": f"'{name}'{'.' + path if path else ''} is {len(text)} "
                             f"chars, over the read limit of {self._max_read_chars}. "
                             f"Read a part with 'path'; 'outline' shows the structure."}
        return {"status": "ok", "doc": name, "path": path or None,
                "chars": len(text), "json": text}

    async def merge(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Deep-merge an object into a document (dicts recurse, scalars overwrite)."""
        name = (params.get("doc") or "").strip()
        if not name:
            return {"status": "error", "error": "'doc' (document name) is required"}
        denied = self._write_guard(params, name)
        if denied:
            return denied
        array_mode = params.get("array_mode") or "replace"
        if array_mode not in ("replace", "concat"):
            return {"status": "error", "error": "array_mode must be 'replace' or 'concat'"}
        try:
            incoming, repairs = self._extract_payload(params)
        except ValueError as e:
            return {"status": "error", "error": str(e)}

        bucket = self._bucket(params)
        existed = name in bucket
        base = bucket.get(name)
        # Root-type mismatch (object vs non-object, either direction) would
        # silently discard the whole document — force an explicit write instead.
        if existed and isinstance(base, dict) != isinstance(incoming, dict):
            return {"status": "error",
                    "error": f"Root type mismatch: document '{name}' is "
                             f"{type(base).__name__}, incoming is "
                             f"{type(incoming).__name__} — use write to replace."}
        merged = self._deep_merge(base, incoming, array_mode) if existed else incoming
        merged_keys = list(incoming.keys()) if isinstance(incoming, dict) else None
        return self._commit(params, name, merged, op="merge", created=not existed,
                            merged_keys=merged_keys,
                            **({"repairs": repairs} if repairs else {}))

    async def merge_doc(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Deep-merge one stored document into another (``source`` -> ``doc``),
        entirely in code — the moderator/coordinator never re-types the JSON.

        Same semantics as merge (dicts recurse, scalars/new keys overwrite,
        arrays replace or concat). The source is deep-copied so the two stored
        documents never share references afterwards. Both docs are in the same
        namespace (pass ``namespace`` to share across sessions)."""
        name = (params.get("doc") or "").strip()          # target
        source = (params.get("source") or "").strip()
        if not name or not source:
            return {"status": "error",
                    "error": "'doc' (target) and 'source' document names are required"}
        if name == source:
            return {"status": "error", "error": "source and target must differ"}
        denied = self._write_guard(params, name)   # target only; source is read-only
        if denied:
            return denied
        array_mode = params.get("array_mode") or "replace"
        if array_mode not in ("replace", "concat"):
            return {"status": "error", "error": "array_mode must be 'replace' or 'concat'"}

        bucket = self._bucket(params)
        if source not in bucket:
            existing = sorted(bucket.keys())
            hint = suggest_path(source, existing)
            return {"status": "error",
                    "error": f"Source document '{source}' not found."
                             + (f" Did you mean '{hint}'?" if hint else "")
                             + f" Existing: {existing[:15]}",
                    "did_you_mean": hint,
                    "existing": existing[:15]}
        incoming = copy.deepcopy(bucket[source])  # decouple the two stored docs
        existed = name in bucket
        base = bucket.get(name)
        if existed and isinstance(base, dict) != isinstance(incoming, dict):
            return {"status": "error",
                    "error": f"Root type mismatch: target '{name}' is "
                             f"{type(base).__name__}, source '{source}' is "
                             f"{type(incoming).__name__} — use write to replace."}
        merged = self._deep_merge(base, incoming, array_mode) if existed else incoming
        merged_keys = list(incoming.keys()) if isinstance(incoming, dict) else None
        return self._commit(params, name, merged, op="merge_doc", created=not existed,
                            merged_from=source, merged_keys=merged_keys)

    async def set_value(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Set one value at a path; missing intermediates are created
        (objects for name segments, arrays for ``[i]`` segments)."""
        name = (params.get("doc") or "").strip()
        path = (params.get("path") or "").strip()
        if not name or not path:
            return {"status": "error", "error": "'doc' and 'path' are required"}
        if "value" not in params:
            return {"status": "error", "error": "'value' is required"}
        denied = self._write_guard(params, name)
        if denied:
            return denied
        value = params["value"]

        bucket = self._bucket(params)
        # Work on a copy so a failed check leaves the stored document untouched.
        doc = copy.deepcopy(bucket[name]) if name in bucket else {}
        try:
            segments = self._split_path(path)
            parent: Any = doc
            for i, seg in enumerate(segments[:-1]):
                nxt = segments[i + 1]
                container: Any = [] if isinstance(nxt, int) else {}
                if isinstance(parent, list):
                    idx = self._as_index(seg)
                    if idx is None:
                        raise ValueError(f"'{seg}' is not a list index")
                    if idx == len(parent):
                        parent.append(container)
                    elif not (0 <= idx < len(parent)):
                        raise ValueError(f"List index {idx} out of range (length {len(parent)})")
                    parent = parent[idx]
                else:
                    if isinstance(seg, int):
                        # an int key would be stored as-is: unreadable by path, "0" after a restart
                        raise ValueError(f"Path expects an array at '[{seg}]' but found an object")
                    if seg not in parent or not isinstance(parent[seg], (dict, list)):
                        parent[seg] = container
                    parent = parent[seg]
                if not isinstance(parent, (dict, list)):
                    raise ValueError(f"Cannot descend into {type(parent).__name__} before '{nxt}'")
            last = segments[-1]
            if isinstance(parent, list):
                idx = self._as_index(last)
                if idx is None:
                    raise ValueError(f"'{last}' is not a list index")
                if idx == len(parent):
                    parent.append(value)
                elif 0 <= idx < len(parent):
                    parent[idx] = value
                else:
                    raise ValueError(f"List index {idx} out of range (length {len(parent)})")
            elif isinstance(last, int):
                raise ValueError(f"Path expects an array at '[{last}]' but found an object")
            else:
                parent[last] = value
        except (ValueError, IndexError, KeyError, TypeError) as e:
            return {"status": "error", "error": f"set_value failed at path '{path}': {e}"}
        return self._commit(params, name, doc, op="set_value", set_path=path)

    async def delete_keys(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Delete one or more paths from a document. Each path is applied
        independently; unknown paths are reported in 'missing'."""
        paths = params.get("paths") or []
        if not paths or not isinstance(paths, list):
            return {"status": "error", "error": "non-empty 'paths' list is required"}
        bucket, name, err = self._require_doc(params)
        if err:
            return err
        denied = self._write_guard(params, name)
        if denied:
            return denied
        self._snapshot(params, name, "delete_keys")   # before in-place deletion
        deleted, missing = [], []
        for path in paths:
            try:
                segments = self._split_path(str(path))
                parent = self._resolve(bucket[name], segments[:-1]) if len(segments) > 1 \
                    else bucket[name]
                last = segments[-1]
                if isinstance(parent, list):
                    idx = self._as_index(last)
                    if idx is None or not (0 <= idx < len(parent)):
                        raise ValueError("not found")
                    parent.pop(idx)
                elif isinstance(parent, dict) and last in parent:
                    del parent[last]
                else:
                    raise ValueError("not found")
                deleted.append(path)
            except (ValueError, IndexError, KeyError, TypeError):
                missing.append(path)
        extra: Dict[str, Any] = {}
        if deleted:
            persist_error = self._persist_doc(params, name)
            if persist_error:
                extra["persist_error"] = persist_error
        else:
            self._pop_snapshot(params, name)   # nothing changed → no-op snapshot
        return self._summary(name, bucket[name], self._size(bucket[name]),
                             deleted=deleted, missing=missing, **extra)

    async def delete_doc(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Delete a whole document."""
        bucket, name, err = self._require_doc(params)
        if err:
            return err
        denied = self._write_guard(params, name)
        if denied:
            return denied
        self._snapshot(params, name, "delete_doc")   # so undo can recreate it
        del bucket[name]
        self._owners(params).pop(name, None)
        result = {"status": "ok", "deleted": name, "remaining": list(bucket.keys())}
        persist_error = self._unpersist_doc(params, name)
        if persist_error:
            result["persist_error"] = persist_error
        return result

    async def undo(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Revert the LAST mutation on a document (repeatable up to the history
        depth). Parameter-free by design — the agent never has to count how many
        operations to reverse; call it again to step further back. Reverts write/
        replace/merge/merge_doc/set_value/delete_keys/delete_doc; undoing the
        operation that created a document deletes it again. Owner-guarded like
        any mutation. This is the recovery path for a mistake, so the agent
        doesn't have to reconstruct the previous JSON by hand."""
        name = (params.get("doc") or "").strip()
        if not name:
            return {"status": "error", "error": "'doc' (document name) is required"}
        if self._undo_depth <= 0:
            return {"status": "error", "error": "undo is disabled for this store"}
        stack = self._history(params).get(name)
        if not stack:
            return {"status": "error",
                    "error": f"Nothing to undo for '{name}' (no recorded history)."}

        bucket = self._bucket(params)
        top = stack[-1]
        # Authorize against the current owner, or the snapshot's owner when the
        # document was deleted (so only its owner may undo the deletion).
        owner = self._owners(params).get(name, top.get("owner"))
        if owner is not None and owner != self._caller(params):
            return {"status": "error",
                    "error": f"Document '{name}' belongs to another agent — you "
                             f"cannot undo changes to it."}

        snap = stack.pop()
        if not stack:
            self._history(params).pop(name, None)   # don't leave an empty deque
        owners = self._owners(params)
        if snap["existed"]:
            bucket[name] = snap["value"]
            owners[name] = snap["owner"]
            size = self._size(snap["value"])
            result = {"status": "ok", "doc": name, "undone": snap["op"],
                      "restored": True, "chars": size,
                      "top_level": self._top_level(snap["value"]),
                      "snapshots_left": len(stack)}
            persist_error = self._persist_doc(params, name)
            if persist_error:
                result["persist_error"] = persist_error
            return result
        # The undone operation had created the document → remove it again.
        bucket.pop(name, None)
        owners.pop(name, None)
        result = {"status": "ok", "doc": name, "undone": snap["op"],
                  "restored": False, "deleted": True,
                  "snapshots_left": len(stack)}
        persist_error = self._unpersist_doc(params, name)
        if persist_error:
            result["persist_error"] = persist_error
        return result

    async def list_docs(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """List the caller's documents with size and top-level keys."""
        bucket = self._bucket(params)
        owners = self._owners(params)
        caller = self._caller(params)
        docs = [{"doc": name, "chars": self._size(value),
                 "writable": owners.get(name) in (None, caller),
                 "top_level": self._top_level(value)}
                for name, value in bucket.items()]
        return {"status": "ok", "count": len(docs), "docs": docs}

    async def outline(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Structure overview (keys + types, no values) — cheap inspection."""
        bucket, name, err = self._require_doc(params)
        if err:
            return err
        depth_param = params.get("depth")
        depth = 3 if depth_param is None else max(0, int(depth_param))
        outline = self._outline(bucket[name], depth)
        size = len(self._canonical(outline))
        if size > self._max_read_chars:
            return {"status": "error",
                    "error": f"Outline of '{name}' at depth {depth} is {size} chars, "
                             f"over the read limit of {self._max_read_chars}. "
                             f"Use a smaller 'depth'."}
        return {"status": "ok", "doc": name, "outline": outline}

    async def stats(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Per-child recurrence of terms across a doc subtree.

        Deterministic saturation analysis: for each child under ``path``
        (dict values or list elements) all string values are collected
        recursively, split into words (>=4 characters, lowercase) and word
        bigrams, and counted per child as a SET. Result: terms that occur in
        >= ``min_children`` children -- i.e. recurring props/phrases/motifs,
        not mere frequency within one child.

        Params: doc (required), path (e.g. "beats"; empty = whole data),
        min_children (default 2), top (default 12).
        """
        bucket, name, err = self._require_doc(params)
        if err:
            return err
        node: Any = bucket[name]
        path = (params.get("path") or "").strip()
        if path:
            # Same path syntax as read/set_value (incl. [i] array index)
            try:
                node = self._resolve(node, self._split_path(path))
            except ValueError as e:
                # _resolve names the failing segment AND the available keys —
                # replacing that with a generic line forced a second read turn.
                return {"status": "error",
                        "error": f"path '{path}' in doc '{name}': {e}"}
            except (KeyError, IndexError, TypeError):
                return {"status": "error",
                        "error": f"path '{path}' not found in doc '{name}'"}
        if isinstance(node, dict):
            children = list(node.values())
        elif isinstance(node, list):
            children = node
        else:
            return {"status": "error",
                    "error": f"path '{path or '.'}' is not a dict/list"}
        try:
            min_children = max(2, int(params.get("min_children") or 2))
            top = max(1, int(params.get("top") or 12))
        except (TypeError, ValueError):
            return {"status": "error",
                    "error": "min_children/top must be integers"}
        # exclude: filter out expectedly frequent terms (character/place names)
        # so the top slots belong to the real saturation signals.
        # Empty/very short entries are dropped (substring match: "" would hit
        # EVERYTHING, 1-2 characters would over-filter massively); non-list
        # scalars are a param error, not a crash.
        exclude_raw = params.get("exclude") or []
        if isinstance(exclude_raw, str):
            exclude_raw = exclude_raw.split(",")
        if not isinstance(exclude_raw, list):
            return {"status": "error",
                    "error": "exclude must be a list of strings (or comma-string)"}
        exclude = [s for s in (str(x).strip().lower() for x in exclude_raw)
                   if len(s) >= 3]

        def collect_strings(obj: Any, out: List[str]) -> None:
            if isinstance(obj, str):
                out.append(obj)
            elif isinstance(obj, dict):
                for v in obj.values():
                    collect_strings(v, out)
            elif isinstance(obj, list):
                for v in obj:
                    collect_strings(v, out)

        import re as _re
        term_children: Dict[str, int] = {}
        for child in children:
            texts: List[str] = []
            collect_strings(child, texts)
            words = [w for w in _re.findall(r"[^\W\d_]{4,}", " ".join(texts).lower())
                     if w not in self._STATS_STOPWORDS]
            terms = set(words)
            terms.update(f"{a} {b}" for a, b in zip(words, words[1:]))
            for t in terms:
                term_children[t] = term_children.get(t, 0) + 1
        recurring = [
            {"term": t, "children": c}
            for t, c in term_children.items()
            if c >= min_children and not any(x in t for x in exclude)
        ]
        # Prefer bigrams over their component words: same count ->
        # keep the more specific bigram, suppress the component word.
        # (Index lookup instead of rescan -- linear instead of O(n^2).)
        by_count = sorted(recurring, key=lambda x: (-x["children"], -len(x["term"])))
        count_by_term = {e["term"]: e["children"] for e in by_count}
        suppressed: set = set()
        for entry in by_count:
            if " " in entry["term"]:
                for part in entry["term"].split(" "):
                    if count_by_term.get(part) == entry["children"]:
                        suppressed.add(part)
        result = [e for e in by_count if e["term"] not in suppressed][:top]
        return {"status": "ok", "doc": name, "path": path or ".",
                "n_children": len(children), "min_children": min_children,
                "recurring_terms": result}
