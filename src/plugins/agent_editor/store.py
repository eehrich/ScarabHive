"""Agent entries in the YAML files that define them: scan, read, write in place with comments kept, diff, roll back.

A write renders the edited file with ruamel and takes from that rendering only the lines the edit changed; every other
line is copied from the file as it was. So a file ruamel would reformat (trailing blanks, `null`, spacing in a flow
list) stays byte-exact outside the edit. Before anything is written, the result is parsed with the loader's parser
and must equal the intended data.

No FastAPI here: failures are `StoreError` with the HTTP status to answer.

`Store` lives here; what it builds on: `config_view.py` (the loaded configuration as the editor shows it),
`yaml_text.py` (rendering and splicing YAML text), `files.py` (stamps, reads, atomic writes), `errors.py`.
"""
from __future__ import annotations

import copy
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from ruamel.yaml.comments import CommentedMap

from agent_system.auth.agent_access import agent_allowed
from agent_system.config.merging import overlay_section
from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.config.settings import config_files, get_tool_server_config, load_settings
from agent_system.utils import yaml_io
from agent_system.utils.params import as_list

from .config_view import (
    MANAGER_TYPE,
    PLACEHOLDER,
    Snapshot,
    _merge_style,
    _secret_names,
    catalog_for,
    jsonable,
    manager_rule,
    parent_of,
    quiet_loader,
    resolve_with,
    servers_of,
    spawn_rule,
    unplain,
    version_of,
)
from .errors import StoreError, error_text
from .files import _file_problem, _read, _retry, _stamp, atomic_write
from .yaml_text import (
    CREATED_HEADER,
    INDENTS,
    _check_parse,
    _parses_to,
    _rebase_templates,
    _remove_entry,
    dump,
    render,
    to_node,
    unified_diff,
    update_node,
)

logger = logging.getLogger(__name__)

NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]{1,63}")
PROMPT_SUFFIXES = (".md", ".txt", ".markdown")


class Store:
    def __init__(self, config_path: Path, root: Path, writable: Iterable[str] = ()):
        self.config_path = Path(config_path)
        self.root = Path(root).resolve()
        # The folders whose files the editor writes: the master config's by default. An agent a plugin ships sits
        # in the plugin's folder and is versioned with it -- edited here, it would meet the next pull.
        self.writable = [(self.root / w).resolve() for w in writable] or [self.config_path.resolve().parent]
        # ponytail: one lock for every read and write of the config tree; per-file locks if saves ever queue up.
        self._lock = threading.RLock()
        self._key: Any = None
        self._snapshot: Optional[Snapshot] = None
        self._checked = 0.0
        #: The variables the files named at the last scan, kept when that scan's load failed.
        self._names: set[str] = set()

    # ------------------------------------------------------------------ reading

    def known_names(self) -> set[str]:
        """The variables the files named at the last scan (also one whose load failed), and those `secrets.env`
        defines."""
        return self._names | _secret_names(self.config_path.parent)

    def rel(self, path: Path) -> str:
        resolved = Path(path).resolve()
        return resolved.relative_to(self.root).as_posix() if resolved.is_relative_to(self.root) else resolved.as_posix()

    def snapshot(self) -> Snapshot:
        with self._lock:
            # ponytail: the stamp check parses the master config (~35 ms), so it runs at most once a second; own
            # writes clear the key, edits by others show up within that second.
            if self._snapshot is not None and self._key is not None and time.monotonic() - self._checked < 1.0:
                return self._snapshot
            # An include matched twice is loaded twice, but it is still one file.
            # A file included twice is loaded twice; its later load is the one that wins, so it keeps that place.
            try:
                loaded = [path.resolve() for path in config_files(str(self.config_path))]
            except Exception as error:
                raise StoreError(500, f"The config on disk does not load:\n{error_text(error)}")
            files = list(reversed(dict.fromkeys(reversed(loaded))))
            key = tuple((path, *_stamp(path)) for path in files)
            if key != self._key or self._snapshot is None:
                with quiet_loader():  # get_tool_server_config reports as well (cycles, dropped llm_params)
                    self._snapshot, self._key = self._scan(files), key
            self._checked = time.monotonic()
            return self._snapshot

    def _scan(self, files: list[Path]) -> Snapshot:
        data: dict[Path, Any] = {}
        versions: dict[Path, str] = {}
        defined: dict[str, list[Path]] = {}
        errors: list[str] = []
        names = _secret_names(self.config_path.parent)
        read: list[tuple[Path, bytes, Any]] = []
        for path in files:
            try:
                raw = path.read_bytes()
                text = raw.decode("utf-8")
                names |= set(PLACEHOLDER.findall(text))
                read.append((path, raw, yaml_io.safe_load(text) or {}))
            except Exception as error:  # a file a glob matched the loader skips; one the master names fails the load
                errors.append(f"{self.rel(path)}: {error}")
        # before the load: its error may quote a value the files name
        self._names = names
        try:
            config = load_settings(str(self.config_path))
        except Exception as error:
            raise StoreError(500, f"The config on disk does not load:\n{error_text(error)}")
        for path, raw, parsed in read:
            if not isinstance(parsed, dict):
                errors.append(f"{self.rel(path)}: not a mapping -- the loader skips it where a glob matched it")
                continue
            data[path], versions[path] = parsed, version_of(raw)
            for name in servers_of(parsed):
                defined.setdefault(name, []).append(path)
        resolved: dict[str, Optional[ToolServerConfig]] = {}
        resolve_errors: dict[str, str] = {}
        for name in config.plugins.servers:
            try:
                resolved[name] = get_tool_server_config(name, config)
            except Exception as error:
                resolve_errors[name] = error_text(error)
        secrets = {os.environ[name]: f"${{{name}}}" for name in names if os.environ.get(name)}
        return Snapshot(config, files, data, versions, defined, errors, resolved, resolve_errors, secrets, names)

    def present(self, value: Any, snap: Snapshot) -> Any:
        """A resolved dump as the panel shows it: secrets as placeholders, and templates under the root relative to it.

        The loader turns `./` templates into absolute paths; relative to the root (the working directory the loader
        resolves other templates against) the value stays valid when an override copies it into an entry.
        """
        return jsonable(snap.mask(self._relative_templates(value)))

    def _relative_templates(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self._relative_templates(item) for item in value]
        if not isinstance(value, dict):
            return value
        shown = {key: self._relative_templates(item) for key, item in value.items()}
        template = shown.get("system_template")
        if isinstance(template, str) and Path(template).is_absolute() and Path(template).is_relative_to(self.root):
            shown["system_template"] = Path(template).relative_to(self.root).as_posix()
        return shown

    def files_of(self, name: str, snap: Optional[Snapshot] = None) -> list[Path]:
        return (snap or self.snapshot()).defined.get(name, [])

    def readonly_reason(self, name: str, snap: Optional[Snapshot] = None) -> Optional[str]:
        files = self.files_of(name, snap)
        if not files:
            return "not defined in any config file"
        if len(files) > 1:
            return f"defined in {len(files)} files: {', '.join(self.rel(path) for path in files)}"
        if not self.is_writable(files[0]):
            return (f"{self.rel(files[0])} is not in a writable folder ({', '.join(map(self.rel, self.writable))}): "
                    "an agent a plugin ships is read-only here -- Duplicate makes one of your own from it")
        return _file_problem(files[0], self.root, _stamp(files[0]))

    def is_writable(self, path: Path) -> bool:
        return any(Path(path).resolve().is_relative_to(folder) for folder in self.writable)

    def form_reason(self, name: str, snap: Optional[Snapshot] = None) -> Optional[str]:
        """Why the form cannot edit the entry although its file can be written, None when it can: the form carries an
        entry as JSON, and a date or a number key would come back changed. Delete and the manager switches work on
        the parsed file and are not affected."""
        snap = snap or self.snapshot()
        files = snap.defined.get(name)
        plain = unplain(self.own(name, snap), name) if files else None  # all of what the form would carry
        return f"{plain}: the form cannot carry this value, edit the file itself" if plain else None

    def own(self, name: str, snap: Optional[Snapshot] = None) -> Optional[dict]:
        """The entry as written: no `${VAR}` expansion, prefixes and `./` paths kept. Of an entry several files
        define, the files stacked as the loader stacks them -- the last file alone showed an agent that a second
        file only adds a hook to as an empty one of its type. A `./` template of an earlier file is written as
        the last file would name it: that file's folder is what the preview and a copy resolve such a path
        against."""
        snap = snap or self.snapshot()
        files = snap.defined.get(name, [])
        entry: Any = None
        for path in files:
            layer = copy.deepcopy(servers_of(snap.data[path])[name])
            if path.parent != files[-1].parent:
                _rebase_templates(layer, path.parent, files[-1].parent)
            entry = overlay_section(entry, layer)
        return entry

    def version(self, name: str, snap: Optional[Snapshot] = None) -> Optional[str]:
        """The version of the bytes `own` was read from, so a save based on them fails if the file moved on."""
        snap = snap or self.snapshot()
        files = snap.defined.get(name, [])
        return snap.versions[files[0]] if len(files) == 1 else None

    def children(self, name: str, snap: Optional[Snapshot] = None) -> list[str]:
        """Servers whose own `type` names this one."""
        servers = (snap or self.snapshot()).config.plugins.servers
        return sorted(n for n, s in servers.items() if n != name and "type" in s.model_fields_set and s.type == name)

    def descendants(self, name: str, snap: Optional[Snapshot] = None) -> list[str]:
        snap = snap or self.snapshot()
        found: list[str] = []
        pending = self.children(name, snap)
        while pending:
            child = pending.pop()
            if child not in found:
                found.append(child)
                pending += self.children(child, snap)
        return found

    def sams(self, snap: Optional[Snapshot] = None) -> list[str]:
        """Enabled servers whose resolved type is the sub-agent manager."""
        snap = snap or self.snapshot()
        return sorted(name for name, resolved in snap.resolved.items()
                      if resolved is not None and resolved.type == MANAGER_TYPE
                      and snap.config.plugins.servers[name].enabled)

    def spawnable(self, name: str, snap: Optional[Snapshot] = None) -> list[dict]:
        snap = snap or self.snapshot()
        rows = []
        for sam in self.sams(snap):
            allowed, blocked, problem = manager_rule(snap.resolved[sam])
            files = self.files_of(sam, snap)
            rows.append({"sam": sam, "file": self.rel(files[0]) if files else None,
                         "editable": self.readonly_reason(sam, snap) is None, "version": self.version(sam, snap),
                         "allowed": agent_allowed(name, allowed, blocked),
                         "rule": problem or spawn_rule(name, allowed, blocked)})
        return rows

    # ------------------------------------------------------------------ writing

    def save(self, name: str, entry: dict, version: str, dry_run: bool) -> dict:
        with self._lock:
            path = self._editable(name)
            reason = self.form_reason(name)
            if reason:
                raise StoreError(400, f"{name} is read-only here: {reason}")
            return self._change(path, version, name, entry, dry_run)

    def delete(self, name: str, version: str, dry_run: bool) -> dict:
        with self._lock:
            path = self._editable(name)
            snap = self.snapshot()
            children = self.children(name, snap)
            if children:
                raise StoreError(400, f"{name} cannot be deleted while other entries inherit from it: {', '.join(children)}")
            notes = [f"{sam} still lists {name} in allowed_agents" for sam in self.sams(snap)
                     if any(item in (name, f"+{name}")
                            for item in as_list((self.own(sam, snap) or {}).get("allowed_agents")))]
            return {"deleted_file": False, **self._change(path, version, name, None, dry_run), "notes": notes}

    def set_spawnable(self, name: str, sam: str, allow: bool, version: str, dry_run: bool) -> dict:
        """Let `sam` spawn `name` or not, by editing the manager's own lists as little as possible.

        A list the manager does not have, or has in merge form, gets `+name` / `!name` entries, so what it inherits
        keeps applying; a plain own list gets the bare name.
        """
        with self._lock:
            snap = self.snapshot()
            if sam not in self.sams(snap):
                raise StoreError(404, f"{sam} is not an enabled sub-agent manager")
            path = self._editable(sam)
            config, own = snap.config, self.own(sam, snap)
            if own is None:  # _editable found exactly one file, so this is a race with a delete
                raise StoreError(409, f"{sam} changed on disk; reload")
            allowed_key, blocked_key = "allowed_agents", "blocked_agents"
            for key in (allowed_key, blocked_key):
                if own.get(key) is not None and not isinstance(own[key], list):
                    raise StoreError(400, f"{sam}'s {key} is not a list ({own[key]!r}); change it in {self.rel(path)}")
            lists = {key: list(own[key]) if isinstance(own.get(key), list) else None for key in (allowed_key, blocked_key)}

            def decision() -> tuple[bool, bool, str]:
                entry = {**{k: v for k, v in own.items() if k not in lists}, **{k: v for k, v in lists.items() if v is not None}}
                allowed, blocked, problem = manager_rule(resolve_with(config, sam, entry))
                if problem:
                    raise StoreError(400, f"{sam}: {problem}")
                return (agent_allowed(name, allowed, blocked), not agent_allowed(name, ["*"], blocked),
                        spawn_rule(name, allowed, blocked))

            def take_out(key: str) -> None:
                current = lists[key]
                if current is not None:
                    merge = _merge_style(current)
                    current = [item for item in current if item not in (name, f"+{name}")]
                    # An emptied merge list would read as "replace with nothing" and drop the inherited one.
                    lists[key] = None if merge and not current else current

            def put_in(key: str, entry: str) -> None:
                current = lists[key]
                if current is None or _merge_style(current):
                    lists[key] = [item for item in current or [] if item not in (f"+{name}", f"!{name}")] + [entry]
                elif entry == name:
                    lists[key] = current + [name]

            if allow:
                take_out(blocked_key)
                if decision()[1]:
                    put_in(blocked_key, f"!{name}")  # blocked by the inherited list
                if not decision()[0]:
                    put_in(allowed_key, f"+{name}" if lists[allowed_key] is None or _merge_style(lists[allowed_key]) else name)
            else:
                take_out(allowed_key)
                if decision()[0]:
                    put_in(blocked_key, f"+{name}" if lists[blocked_key] is None or _merge_style(lists[blocked_key]) else name)
            allowed_now, _, rule = decision()
            if allowed_now != allow:
                raise StoreError(400, f"{sam}'s own lists cannot {'allow' if allow else 'block'} {name}: {rule}")
            new = dict(own)
            for key, value in lists.items():
                if value is None:
                    new.pop(key, None)
                else:
                    new[key] = value
            return self._change(path, version, sam, new, dry_run)

    def create(self, name: str, entry: dict, source: Optional[str], dry_run: bool) -> dict:
        with self._lock:
            snap = self.snapshot()
            if not NAME_PATTERN.fullmatch(name):
                raise StoreError(422, f"name: must match {NAME_PATTERN.pattern}")
            if name in snap.config.plugins.servers:
                raise StoreError(400, f"{name} is already a server in the config")
            if name in catalog_for(snap.config).types():
                raise StoreError(400, f"{name} is a plugin type; an entry of that name would shadow it")
            path = (self.config_path.parent / "agents" / f"{name}.yaml").resolve()
            rel = self.rel(path)
            if not path.is_relative_to(self.root):
                raise StoreError(400, f"{rel} is outside the repository root, where the editor cannot edit it")
            if not self.is_writable(path):
                raise StoreError(400, f"{rel} is not in a writable folder, where the editor puts a new agent")
            if path.exists():
                raise StoreError(400, f"{rel} already exists")
            entry = copy.deepcopy(entry)
            if source:
                if not snap.defined.get(source):
                    raise StoreError(404, f"source agent {source} is not defined in any config file")
                reason = self.form_reason(source, snap)
                if reason:
                    raise StoreError(400, f"{source} cannot be copied here: {reason}")
                _rebase_templates(entry, snap.defined[source][-1].parent, path.parent)
            doc = CommentedMap(plugins=CommentedMap(servers=CommentedMap({name: to_node(entry)})))
            doc.yaml_set_start_comment(CREATED_HEADER)
            text = dump(doc, INDENTS[0])
            _check_parse(text, {"plugins": {"servers": {name: entry}}})
            result = {"name": name, "file": rel, "diff": unified_diff("", text, rel)}
            if dry_run:
                return result
            path.parent.mkdir(parents=True, exist_ok=True)
            data = text.encode("utf-8")
            self._put(path, data, create=True)
            try:
                if path not in {p.resolve() for p in config_files(str(self.config_path))}:
                    raise StoreError(422, f"{self.config_path.name} does not include agents/*.yaml, so {rel} would not be read")
                self._verify(snap.config, [name])
            except Exception as error:
                self._roll_back(path, data, None, error)
            return {**result, "version": version_of(data)}

    def _editable(self, name: str) -> Path:
        snap = self.snapshot()
        files = self.files_of(name, snap)
        if not files:
            raise StoreError(404, f"{name} is not defined in any config file")
        reason = self.readonly_reason(name, snap)
        if reason:
            raise StoreError(400, f"{name} is read-only: {reason}")
        return files[0]

    def _change(self, path: Path, version: str, name: str, entry: Optional[dict], dry_run: bool) -> dict:
        """Set (`entry`) or remove (None) one server in `path`; dry run answers the diff only."""
        rel = self.rel(path)
        raw = self._read_for_change(path)
        if raw is None or version != version_of(raw):
            self._key = None  # the conflict proves the snapshot stale: the reload that follows must see the disk
            raise StoreError(409, f"{rel} changed on disk; reload")
        old = raw.decode("utf-8")
        crlf = "\r\n" in old
        src = old.replace("\r\n", "\n")
        before = yaml_io.safe_load(src) or {}
        expected = copy.deepcopy(before)
        servers = servers_of(expected)
        if entry is None:
            del servers[name]
        else:
            servers[name] = entry

        def edit(doc: CommentedMap) -> None:
            node = doc["plugins"]["servers"]
            if entry is None:
                del node[name]
            else:
                update_node(node, name, servers_of(before)[name], entry)

        empty = False
        removal = _remove_entry(src, name) if entry is None else None
        if removal and _parses_to(removal[0], expected):
            new, empty = removal
            new = "" if empty else new
        else:
            new = render(src, edit, expected)
        result: dict = {"diff": unified_diff(src, new, rel)}
        if empty:
            result["deleted_file"] = True
        if dry_run:
            return result
        if not result["diff"]:
            return {**result, "version": version}
        snap = self.snapshot()
        checks = self.descendants(name, snap) + ([] if entry is None else [name])
        data = None if empty else (new.replace("\n", "\r\n") if crlf else new).encode("utf-8")
        # the rendering and the snapshot take a while: a save by someone else meanwhile is not overwritten
        if self._read_for_change(path) != raw:
            self._key = None
            raise StoreError(409, f"{rel} changed on disk; reload")
        # ponytail: the invalid file is on disk for the ~0.1 s of the check below; validate a temp tree if a reader
        # ever trips over that window. The re-read above leaves a window of microseconds.
        self._put(path, data)
        try:
            self._verify(snap.config, checks)
        except Exception as error:
            self._roll_back(path, data, raw, error)
        return result if data is None else {**result, "version": version_of(data)}

    def _read_for_change(self, path: Path) -> Optional[bytes]:
        try:
            return _read(path)
        except OSError as error:
            raise StoreError(400, f"{self.rel(path)} cannot be read: {error}")

    def _put(self, path: Path, data: Optional[bytes], create: bool = False) -> None:
        """Write `data` atomically, or delete the file for None; `create` makes a new file and never replaces one."""
        self._key = None  # a rollback restores the same size, possibly within the same mtime tick: rescan next time
        try:
            if data is None:
                _retry(path.unlink)
            elif create:
                handle = path.open("xb")
                try:
                    with handle:
                        handle.write(data)
                except BaseException:
                    try:
                        _retry(lambda: path.unlink(missing_ok=True))
                    except OSError as failure:
                        logger.error("Agent editor: the partial file %s could not be removed: %s", path, failure)
                    raise
            else:
                atomic_write(path, data)
        except FileExistsError:
            raise StoreError(409, f"{self.rel(path)} was created meanwhile; reload")
        except OSError as error:
            raise StoreError(400, f"{self.rel(path)} cannot be written: {error}")

    def _roll_back(self, path: Path, written: Optional[bytes], original: Optional[bytes], error: Exception) -> None:
        """Put back what `path` held before our write, unless someone changed it meanwhile; re-raise the reason."""
        rel = self.rel(path)
        reason = error if isinstance(error, StoreError) else StoreError(500, f"the check after writing failed: {error}")
        try:
            current = _read(path)
            if current == written:
                self._put(path, original)
        except (OSError, StoreError) as failure:
            logger.error("Agent editor: %s holds rejected content and could not be restored: %s", path, failure)
            raise StoreError(500, f"{rel} could not be restored and holds the rejected content ({failure}). "
                                  f"The edit was rejected:\n{reason}")
        if current != written:
            raise StoreError(409, f"{rel} changed on disk while it was checked, so it was left as it is now; reload. "
                                  f"The edit was rejected:\n{reason}")
        raise reason

    def _verify(self, before: AgentSystemConfig, names: list[str]) -> None:
        """The written tree loads, and `names` resolve without a problem they did not have before."""
        with quiet_loader():
            try:
                after = load_settings(str(self.config_path))
            except Exception as error:
                raise StoreError(422, error_text(error))
            missing = [f"{name}: not in the config after the write" for name in names if name not in after.plugins.servers]
            new = sorted(self.problems(after, names) - self.problems(before, names))
        if missing or new:
            raise StoreError(422, "\n".join(missing + new))

    def problems(self, config: AgentSystemConfig, names: list[str]) -> set[str]:
        """What the loader would not catch until the agent starts or runs, per entry: an unknown type or an
        inheritance cycle, a resolution error, unknown profiles, a missing template. An entry that does not resolve
        is checked on the fields it sets itself, so one problem never hides another. An error of an entry its heirs
        in *names* fail on too is told once, as its own."""
        found: set[str] = set()
        unresolved: dict[str, str] = {}
        profiles = set(getattr(config.llm_system, "profiles", None) or {})
        types = catalog_for(config).types() | {"agent"}
        for name in names:
            server = config.plugins.servers.get(name)
            if server is None:
                continue
            # The resolver's own parent rule; get_tool_server_config only logs a cycle and carries on without parents.
            chain, current = [name], name
            while (parent := parent_of(config, current)) is not None and parent not in chain:
                chain.append(parent)
                current = parent
            if parent is not None:
                found.add(f"{name}: inheritance cycle {' -> '.join([*chain, parent])}")
            elif config.plugins.servers[current].type not in types:
                found.add(f"{name}: the type chain ends in unknown type '{config.plugins.servers[current].type}'")
            try:
                resolved = get_tool_server_config(name, config)
            except Exception as error:
                unresolved[name] = error_text(error)
                agent, own_fields = server.agent_config, True
            else:
                agent, own_fields = (resolved.agent_config if resolved else None), False
            if agent is None:
                continue
            given = agent.model_fields_set if own_fields else set(type(agent).model_fields)
            chain = [*(([agent.llm_profile] if isinstance(agent.llm_profile, str) else agent.llm_profile)
                       if "llm_profile" in given else []),
                     *((agent.llm_profile_advanced or []) if "llm_profile_advanced" in given else []),
                     *((agent.llm_profile_worker or []) if "llm_profile_worker" in given else [])]
            if profiles:
                found |= {f"{name}: llm profile '{p}' does not exist" for p in chain if p not in profiles}
            template = agent.system_template if "system_template" in given else None
            inline = agent.system_prompt if "system_prompt" in given else None
            if template and not inline and not (self.root / template).is_file():
                found.add(f"{name}: system_template {template} does not exist")
        return found | {f"{name}: {error}" for name, error in unresolved.items()
                        if unresolved.get(parent_of(config, name)) != error}
