"""What every json_store part shares: configuration, namespaces, documents on disk (file names, writing and removing them, syncing a namespace with its folder, legacy layouts, expired files)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Set, Tuple

from agent_system.paths import data_path
from agent_system.tools.schema_based import SchemaBasedToolServer

from .files import _file_sig, _retry_sharing_violation

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


class JsonStoreBase(SchemaBasedToolServer):
    """What every json_store part shares: configuration, namespaces, documents on disk (file names, writing and removing them, syncing a namespace with its folder, legacy layouts, expired files)."""

    _WIN_RESERVED: Set[str] = {"CON", "PRN", "AUX", "NUL",
                               *{f"COM{i}" for i in range(1, 10)},
                               *{f"LPT{i}" for i in range(1, 10)}}
    # JSON type names usable as a LEAF constraint in a key model (a string
    # model node, e.g. ``title_suggestion: string``). Value = predicate.
    _JSON_TYPE_CHECKS = {
        "string": lambda v: isinstance(v, str),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "array": lambda v: isinstance(v, list),
        "object": lambda v: isinstance(v, dict),
        "null": lambda v: v is None,
        "any": lambda v: True,
    }
    #: Common German/English function words (>=4 characters) that are
    #: worthless as a saturation signal. Deliberately small -- perfect
    #: filtering is not needed, the consumer (LLM) ignores residual noise itself.
    _STATS_STOPWORDS = frozenset((
        "aber auch beim dann dass dein deine dem den einer einem einen eines "
        "eine doch dort durch fast hier ihre ihrem ihren ihrer mehr nach nicht "
        "noch nur ohne schon sein seine seinem seinen seiner sich sind ueber "
        "unter viel wieder wird wurde zwei zum zur als wenn weil wie was wer "
        "the and with from that this have will into over "
        # narrative-agnostic everyday verbs/words -- worthless as a saturation
        # signal, they would clog the top slots otherwise
        "kommt sitzt liegt steht geht sagt sieht legt nimmt macht bleibt "
        "beginnt haelt laesst zeigt spuert wirkt traegt bringt erste ersten "
        "zurueck davor danach dabei etwas nichts alles beide diesem dieser "
        "dieses jetzt heute leser kapitel szene beat "
        # native umlaut forms (the tokenizer is Unicode-aware, .lower()
        # does NOT transliterate -- cover both spellings)
        "über während möchte hält lässt spürt trägt zurück wäre könnte "
        "müsste hätte würde später früher nächste nächsten für"
    ).split())

    def __init__(self, name: str, system_config: "AgentSystemConfig",
                 server_config: "ToolServerConfig") -> None:
        super().__init__(name, system_config, server_config)

        config_dict = getattr(server_config, "config", None) or {}
        self._session_scoped: bool = bool(config_dict.get("session_scoped", True))
        # A missing ``namespace`` silently falls back to the caller's own
        # session (see ``_ns``). For a store whose ONLY purpose is a shared
        # workspace that default is wrong and invisible: the write reports
        # success and returns a doc id that nobody — not even its author, who
        # reads WITH the namespace — can ever resolve. Observed on a writing
        # panel: one writer omitted the namespace five times in a row, each
        # ~11 KB delta landing in its private session, five failed read-backs,
        # ~3 minutes and five LLM turns burnt before it happened to switch.
        # With this flag the first such call fails loudly instead.
        self._require_namespace: bool = bool(
            config_dict.get("require_namespace", False))
        self._max_docs: int = int(config_dict.get("max_docs", 50))
        self._max_doc_bytes: int = int(config_dict.get("max_doc_bytes", 2 * 1024 * 1024))
        # Idle namespaces are dropped after this TTL so a months-running server
        # process doesn't accumulate session state forever. 0 disables.
        self._namespace_ttl_s: float = float(
            config_dict.get("namespace_ttl_hours", 48)) * 3600.0
        # Optional per-document key models: doc name -> nested dict of allowed
        # keys. "*" allows any key at that level (dynamic names); {} = free
        # subtree (no further enforcement). Writes with keys outside the model
        # are rejected with the allowed keys listed.
        key_models = config_dict.get("key_models") or {}
        self._key_models: Dict[str, Any] = key_models if isinstance(key_models, dict) else {}
        # Explicit wrong->right key remaps applied before fuzzy matching (for
        # semantic renames fuzzy is too weak for, e.g. synopsis -> synopsis_text).
        aliases = config_dict.get("key_aliases") or {}
        self._key_aliases: Dict[str, str] = {
            str(k): str(v) for k, v in aliases.items()} if isinstance(aliases, dict) else {}

        # Write protection: a document belongs to the session that created it and
        # only that session may modify it; everyone sharing the namespace may
        # read. Agents share a namespace to collaborate, and a confused (or
        # overeager) reader would otherwise silently clobber the coordinator's
        # main document — observed live: three panel writers merging into and
        # deleting keys from the same 'synopsis' doc, shrinking it each time.
        # Ownership is bound to the runtime-injected _session_id (which the LLM
        # cannot forge), not to a token the model has to carry around.
        # 'shared' opts a document out at creation time.
        self._default_write_access: str = str(
            config_dict.get("default_write_access", "owner")).lower()

        # Undo: each mutation snapshots the document's prior state, so an agent
        # that made a mistake can revert it ('undo' operation) instead of
        # re-typing the previous JSON by hand — the exact error class the store
        # exists to avoid. The interface is single-step ("undo the last change"),
        # deliberately parameter-free (an LLM must never have to count how many
        # ops to reverse); depth lets it be called repeatedly to walk a few
        # steps back. 0 disables.
        self._undo_depth: int = int(config_dict.get("undo_depth", 5))

        # Disk persistence (like the todo/memory plugins, but per NAMESPACE —
        # a coordinator and its sub-agents share documents via the namespace,
        # so that is the durable unit, not the session): every mutation writes
        # the touched document to <storage_path>/<server>/<namespace>/<doc>.json
        # (atomic tmp+rename), including its owner session id — the read-only
        # write protection survives a restart because session ids are restored
        # on continue. A namespace missing from memory is lazily reloaded from
        # disk in _bucket(). Undo history stays volatile by design.
        self._persist: bool = bool(config_dict.get("persist", True))
        self._storage_dir: Path = (
            Path(str(config_dict.get("storage_path") or data_path("json_store")))
            / self._safe_filename(name))
        # Files (not memory) are cleaned by this retention; 0 keeps them forever.
        self._file_retention_s: float = float(
            config_dict.get("file_retention_hours", 14 * 24)) * 3600.0

        # namespace (session id or "global") -> doc name -> Python object
        self._docs: Dict[str, Dict[str, Any]] = {}
        # namespace -> doc name -> owning session id (None = shared)
        self._doc_owners: Dict[str, Dict[str, Optional[str]]] = {}
        # namespace -> doc name -> bounded stack of pre-mutation snapshots
        self._doc_history: Dict[str, Dict[str, "deque[Dict[str, Any]]"]] = {}
        self._ns_last_access: Dict[str, float] = {}
        # namespace -> file name -> ((inode, mtime_ns, size) as this process
        # last loaded or saved it, doc name). A file whose stat differs was
        # written by another process and is reloaded before the next operation.
        self._file_sigs: Dict[str, Dict[str, Tuple[Tuple[int, int, int], Optional[str]]]] = {}

        # A read answer is sent to the model whole; above this it is refused
        # with a hint to narrow it, never cut (cut JSON is invalid JSON). A store
        # that sizes its documents (max_doc_bytes set) reads them whole, indented.
        default_read = (2 * self._max_doc_bytes if "max_doc_bytes" in config_dict
                        else 50000)
        try:
            self._max_read_chars: int = int(config_dict.get("max_read_chars", default_read))
        except (TypeError, ValueError):
            self._max_read_chars = default_read
        if self._max_read_chars < 1:
            self._max_read_chars = default_read

        if self._persist:
            self._sweep_expired_files()

    def get_template_vars(self) -> Dict[str, Any]:
        """schema.yaml variables: where a call without namespace lands."""
        return {"name": self.name,
                "ns_default": "your session" if self._session_scoped else "the default store"}

    # ------------------------------------------------------------------
    # Namespaces
    # ------------------------------------------------------------------

    def _ns(self, params: Dict[str, Any]) -> str:
        # Explicit namespace wins — lets a coordinator and its (separately
        # sessioned) sub-agents share one document by passing the same id.
        explicit = params.get("namespace")
        if explicit not in (None, ""):
            return str(explicit)
        if self._session_scoped:
            return str(params.get("_session_id") or "global")
        return "global"

    @classmethod
    def _safe_filename(cls, raw: str, hash_trailing_dot: bool = True) -> str:
        """Deterministic filesystem-safe name. Namespace and doc names are
        LLM-supplied, so they must not be able to escape the storage dir or
        hit Windows-invalid names — and distinct raws must never share a file.
        Only a pure-lowercase safe name maps to itself; everything else (incl.
        anything with uppercase — NTFS/macOS paths are case-INsensitive, so
        'Run7' and 'run7' would otherwise be the same file) gets a '~<sha1>'
        suffix of the exact raw. '~' is outside the safe charset, so the two
        forms can never collide with each other. A trailing '.' is hashed too:
        Windows drops it, so namespace 'run.' would open the directory 'run'."""
        s = re.sub(r"[^A-Za-z0-9_.-]", "_", raw)[:60]  # keep Windows MAX_PATH headroom
        reserved = s.split(".")[0].upper() in cls._WIN_RESERVED
        if (s != raw or s != s.lower() or reserved or not s.strip("._-")
                or (hash_trailing_dot and s.endswith("."))):
            # surrogatepass: names come from parsed LLM JSON, which can carry
            # lone surrogates — hashing must never raise on them.
            digest = hashlib.sha1(
                raw.encode("utf-8", "surrogatepass"), usedforsecurity=False).hexdigest()[:10]
            s = f"{s.strip('._-')[:48].lower() or 'x'}~{digest}"
        return s

    def _doc_file(self, ns: str, doc: str) -> Path:
        return self._storage_dir / self._safe_filename(ns) / (
            self._safe_filename(doc) + ".json")

    def _persist_doc(self, params: Dict[str, Any], name: str) -> Optional[str]:
        """Write one document (value + owner + original names) to disk,
        atomically. Returns an error string instead of raising — persistence
        failure must not roll back the in-memory mutation, but it must be
        VISIBLE (logged + surfaced in the result), never silent."""
        if not self._persist:
            return None
        ns = self._ns(params)
        try:
            payload = {"namespace": ns, "doc": name,
                       "owner": self._doc_owners.get(ns, {}).get(name),
                       "data": self._docs.get(ns, {}).get(name)}
            path = self._doc_file(ns, name)
            self._file_sigs.setdefault(ns, {})[path.name] = (
                self._write_payload(path, payload), name)
            return None
        except (OSError, UnicodeError, ValueError, TypeError) as e:
            logger.error("json_store: persisting %r (ns %r) failed: %s",
                         name, ns, e)
            return f"document saved in memory, but writing it to disk failed: {e}"

    @staticmethod
    def _write_payload(path: Path, payload: Dict[str, Any]) -> Tuple[int, int, int]:
        """Write atomically (tmp + replace); return the sig of the file written."""
        path.parent.mkdir(parents=True, exist_ok=True)
        # Per-process tmp name: two processes sharing the storage must not
        # write into (and then rename) each other's half-written tmp file.
        tmp = path.parent / f"{path.name}.{os.getpid()}.tmp"
        # surrogatepass mirrors _sync_namespace's read: document values come
        # from parsed LLM JSON and may contain lone surrogates — strict
        # utf-8 would raise and the doc would silently stay memory-only.
        tmp.write_text(json.dumps(payload, ensure_ascii=False),
                       encoding="utf-8", errors="surrogatepass")
        try:
            # Stat the tmp BEFORE the replace: the rename keeps its identity,
            # so a file another process puts in place right after ours never
            # passes for ours.
            st = os.stat(tmp)
            _retry_sharing_violation(lambda: os.replace(tmp, path))
        except OSError:
            tmp.unlink(missing_ok=True)
            raise
        return _file_sig(st)

    def _unpersist_doc(self, params: Dict[str, Any], name: str) -> Optional[str]:
        """Remove a document's file. Returns an error string when that fails —
        the file then keeps its sig, so a sync does not load it back."""
        if not self._persist:
            return None
        ns = self._ns(params)
        path = self._doc_file(ns, name)
        try:
            _retry_sharing_violation(lambda: path.unlink(missing_ok=True))
        except OSError as e:
            logger.error("json_store: removing persisted %r failed: %s", name, e)
            return f"document deleted in memory, but removing its file failed: {e}"
        self._file_sigs.get(ns, {}).pop(path.name, None)
        return None

    def _sync_namespace(self, ns: str, migrate: bool = True) -> None:
        """Bring a namespace in memory up to date with its directory: load
        files this process has not seen or that changed since it last loaded
        or saved them (another process wrote them), drop documents whose file
        another process deleted. A reloaded document takes value and owner
        from the file and loses its undo history — those snapshots describe a
        state that is no longer the one on disk. Documents never saved (persist
        failed) are left alone. A corrupt file is skipped with a warning."""
        bucket = self._docs.setdefault(ns, {})
        if not self._persist:
            return
        owners = self._doc_owners.setdefault(ns, {})
        history = self._doc_history.get(ns, {})
        first_sync = ns not in self._file_sigs
        sigs = self._file_sigs.setdefault(ns, {})
        ns_dir = self._storage_dir / self._safe_filename(ns)
        legacy_dir = self._storage_dir / self._safe_filename(ns, hash_trailing_dot=False)
        if first_sync and legacy_dir != ns_dir:
            self._migrate_legacy_dir(ns, legacy_dir, ns_dir)
        try:
            files = {f.name: f for f in ns_dir.glob("*.json")} if ns_dir.is_dir() else {}
        except OSError as e:
            logger.warning("json_store: listing %s failed: %s", ns_dir, e)
            return
        for fname in [n for n in sigs if n not in files]:
            _, name = sigs.pop(fname)
            if name is not None:
                bucket.pop(name, None)
                owners.pop(name, None)
                history.pop(name, None)
        loaded = 0
        moved = False
        for fname, f in sorted(files.items()):
            try:
                sig = _file_sig(f.stat())
                if fname in sigs and sigs[fname][0] == sig:
                    continue
                payload = json.loads(_retry_sharing_violation(
                    lambda: f.read_text(encoding="utf-8", errors="surrogatepass")))
            except OSError as e:  # vanished or locked: try again next call
                logger.warning("json_store: reading %s failed: %s", f, e)
                continue
            except (ValueError, UnicodeError) as e:
                logger.warning("json_store: skipping corrupt persisted doc %s: %s",
                               f, e)
                sigs[fname] = (sig, None)
                continue
            if not isinstance(payload, dict):
                logger.warning("json_store: skipping malformed persisted "
                               "doc %s (not an object)", f)
                sigs[fname] = (sig, None)
                continue
            if payload.get("namespace") not in (None, ns):
                # Another namespace's file (Windows once stored 'run.' in the
                # folder of 'run'); _migrate_legacy_dir moves it out.
                sigs[fname] = (sig, None)
                continue
            name = str(payload.get("doc") or f.stem)
            expected = self._safe_filename(name) + ".json"
            if fname != expected:
                # Written under an older naming rule: move it to its name now,
                # then load the result in a second pass. A file still there in
                # that pass could not be removed; its data is in the new one.
                if not migrate:
                    sigs[fname] = (sig, None)
                    continue
                if self._move_legacy_file(f, payload, ns_dir / expected) is not None:
                    moved = True
                    continue
            bucket[name] = payload.get("data")
            owners[name] = payload.get("owner")
            history.pop(name, None)
            sigs[fname] = (sig, name)
            loaded += 1
        if loaded:
            # %r: a name parsed from model output may hold a lone surrogate, which a UTF-8 log handler cannot write
            logger.info("json_store: loaded %d doc(s) for namespace %r from disk", loaded, ns)
        if moved:
            self._sync_namespace(ns, migrate=False)

    @staticmethod
    def _remove_file(f: Path) -> None:
        try:
            _retry_sharing_violation(lambda: f.unlink(missing_ok=True))
        except OSError as e:
            logger.warning("json_store: removing %s failed: %s", f, e)

    def _move_legacy_file(self, f: Path, payload: Dict[str, Any],
                          target: Path) -> Optional[Tuple[int, int, int]]:
        """Move a file saved under an older name to ``target`` without losing
        newer data: a hard link never overwrites (a second process migrating
        at the same moment gets FileExistsError). When both exist, the later
        written one wins — a process still running old code keeps writing the
        old name. Returns the target's sig, or None when ``f`` stays in place."""
        def old_is_newer() -> bool:
            return f.stat().st_mtime_ns > target.stat().st_mtime_ns
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(f, target)
            except FileExistsError:
                if old_is_newer():
                    self._write_payload(target, payload)
            except (OSError, AttributeError, NotImplementedError):
                # no hard links on this file system: check, then write
                if not target.exists() or old_is_newer():
                    self._write_payload(target, payload)
            sig = _file_sig(target.stat())
        except OSError as e:
            logger.warning("json_store: moving %s failed: %s", f, e)
            return None
        self._remove_file(f)
        return sig

    def _migrate_legacy_dir(self, ns: str, legacy_dir: Path, ns_dir: Path) -> None:
        """Move this namespace's files out of the folder an older naming rule
        gave it (a trailing '.', which Windows drops: 'run.' landed in 'run').
        Only files whose payload names this namespace move — on Windows the
        legacy folder is another namespace's folder."""
        try:
            if not legacy_dir.is_dir():
                return
            files = sorted(legacy_dir.glob("*.json"))
        except OSError:
            return
        for f in files:
            try:
                payload = json.loads(_retry_sharing_violation(
                    lambda: f.read_text(encoding="utf-8", errors="surrogatepass")))
            except (OSError, ValueError, UnicodeError):
                continue
            if not isinstance(payload, dict) or payload.get("namespace") != ns:
                continue
            target = ns_dir / (self._safe_filename(str(payload.get("doc") or f.stem))
                               + ".json")
            self._move_legacy_file(f, payload, target)
        try:
            # On Windows 'run.' IS the folder of namespace 'run': leave it.
            if legacy_dir.resolve().name == legacy_dir.name:
                legacy_dir.rmdir()   # only succeeds when empty
        except OSError:
            pass

    def _sweep_expired_files(self) -> None:
        """Drop namespace dirs whose NEWEST file is past the retention —
        run once at startup so abandoned working state doesn't pile up."""
        if self._file_retention_s <= 0 or not self._storage_dir.is_dir():
            return
        cutoff = time.time() - self._file_retention_s
        try:
            for ns_dir in self._storage_dir.iterdir():
                if not ns_dir.is_dir():
                    continue
                newest = max((f.stat().st_mtime for f in ns_dir.glob("*.json")),
                             default=ns_dir.stat().st_mtime)
                if newest < cutoff:
                    shutil.rmtree(ns_dir, ignore_errors=True)
                    logger.info("json_store: removed expired namespace dir %s",
                                ns_dir)
        except OSError as e:  # pragma: no cover - startup sweep is best-effort
            logger.warning("json_store: retention sweep failed: %s", e)

    # ------------------------------------------------------------------
    # Write protection (owner = creating session)
    # ------------------------------------------------------------------
