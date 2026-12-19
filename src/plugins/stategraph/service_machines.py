"""The machines: listing and checking them, reading, creating, saving, editing and deleting one, its layout."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

from .kinds import describe_kinds
from .machine_head import _head
from .model.loader import MachineTree, load_snapshot
from .model.spec import agent_entry
from .model.validate import validate_tree
from .service_base import ServiceBase
from .service_common import (
    NEW_MACHINE,
    ServiceError,
    _id_of,
    _one_file_twice,
    _origin,
    _same_file,
)
from .store import FileInTheWay, NotUtf8, VersionConflict, version_of

logger = logging.getLogger("plugins.stategraph.service")  # one logger for the service, as before the split


class MachineOps(ServiceBase):
    """The machines: listing and checking them, reading, creating, saving, editing and deleting one, its layout."""

    def _hides_a_machine(self, machine_id: str, files: dict[str, str]) -> Optional[str]:
        """Why a file of a save would hide another machine: an ``<x>.yaml`` written into a machine root is machine x
        there, found before the one of that id that lies elsewhere -- its own runs, and every import of it by id,
        would take the new file."""
        base = self.store.base_dir(machine_id)
        # find() takes the first root that has the id: a file hides one only in a root searched before that one's
        order = [os.path.realpath(str(directory)) for _, directory in self.store.root_dirs()]
        for rel in files:
            target = Path(os.path.normpath(str(base / rel)))
            here = os.path.realpath(str(target.parent))
            if target.suffix.lower() != ".yaml" or target.stem == machine_id or here not in order:  # glob is caseless
                continue
            found = self.store.find(target.stem)
            there = os.path.realpath(str(found.path.parent)) if found is not None else None
            if there in order and order.index(here) < order.index(there):
                return (f"{rel} would hide machine {target.stem!r} ({found.path}): a file of this name in a machine "
                        "folder is that machine -- give it another name")
        return None

    def _not_in_tree(self, machine_id: str, files: dict[str, str], tree: MachineTree) -> list[str]:
        """The files of a save that the loaded tree does not hold: no import of it, no companion module."""
        def key(path: str) -> str:
            return os.path.normcase(os.path.normpath(path))

        held = {key(path) for path, loaded in tree.files.items() if loaded.local_of is None}
        held |= {key(loaded.python_path) for loaded in tree.files.values() if loaded.python_path}
        base = self.store.base_dir(machine_id)
        unchanged = self.store.unchanged(machine_id, files)  # left alone by write_files: no extra (API-5)
        return sorted(rel for rel in files if key(str(base / rel)) not in held and rel not in unchanged)

    def _own_files(self, machine_id: str) -> set[str]:
        """The relative paths of the saved machine's files (none when there is no such machine)."""
        if self.store.find(machine_id) is None:
            return set()
        own = {f"{machine_id}.yaml"}
        try:
            own |= set(self._files_of(machine_id, self.store.load(machine_id))[0])
        except Exception:  # a file that does not load: its root file is still its own
            pass
        return own

    # ------------------------------------------------------------ machines
    def list_machines(self, *, checked: bool = False) -> list[dict[str, Any]]:
        """Every machine with what its root file's head says (title, description, group): read, not loaded -- a
        load with its imports and the validation cost a few dozen machines seconds. ``checked`` adds each one's
        problem counts (``machine_checks``)."""
        out = []
        for machine in self.store.list():
            head = _head(machine.path)
            entry: dict[str, Any] = {"id": machine.id, "file": str(machine.path), "root": machine.root,
                                     "writable": machine.writable, "title": head.get("title", ""),
                                     "description": head.get("description", ""),
                                     "group": head.get("group") or _origin(machine)}
            if checked:
                entry.update(self._check(machine.id))
            out.append(entry)
        return out

    def machine_checks(self) -> dict[str, dict[str, Any]]:
        """Each machine's problem counts, by id: every machine loaded with its imports and validated. Costly: the
        panel asks for it apart from the list, off the event loop."""
        return {machine.id: self._check(machine.id) for machine in self.store.list()}

    def _check(self, machine_id: str) -> dict[str, Any]:
        # The counts of the last check while no file of the tree (YAML, companion modules) and no semaphore changed:
        # loading and validating every machine takes seconds each time the list is shown.
        # ponytail: python code a machine calls (module:function) and the agent config are not in the stamp -- after
        # such a change the list's badge waits for a tree file to change or a restart; opening a machine validates anew
        cached = self._checks.get(machine_id)
        if cached is not None and cached[0] == self._check_stamp(cached[0][0]):
            return cached[1]
        try:
            tree = self._validate(self.store.load(machine_id))
        except Exception as exc:  # one broken file must not hide the others
            return {"valid": False, "errors": 1, "warnings": 0, "error": f"{type(exc).__name__}: {exc}"}
        errors = [p for p in tree.problems if p.level == "error"]
        counts = {"valid": not errors, "errors": len(errors), "warnings": len(tree.problems) - len(errors)}
        paths = tuple(sorted({p for f in tree.files.values() for p in (f.path, f.python_path) if p}))
        self._checks[machine_id] = (self._check_stamp(paths), counts)
        return counts

    def _check_stamp(self, paths: tuple[str, ...]) -> tuple[Any, ...]:
        def stat(path: str) -> Any:
            try:
                st = os.stat(path)
            except OSError:
                return None
            return st.st_mtime_ns, st.st_size
        return paths, tuple(stat(p) for p in paths), tuple(sorted(self.runs.semaphores or {}))

    def get_machine(self, machine_id: str) -> dict[str, Any]:
        self._require(machine_id)
        found = self.store.find(machine_id)
        assert found is not None
        tree = self.store.load(machine_id)
        if tree.root not in tree.files:  # a root it could not read (not UTF-8, gone): the loader's problem says why,
            # by the file's name (API-3) -- not a KeyError of root_file with the absolute path
            raise ServiceError(422, "; ".join(p.message.replace(str(found.path), found.path.name)
                                              for p in tree.problems if p.level == "error")
                               or f"{found.path.name} could not be read")
        tree = self._validate(tree)
        files, versions = self._files_of(machine_id, tree)
        agents = self.server.agents_of(machine_id)
        spec = tree.root_file.spec
        offer = None
        if spec is not None and spec.agent is not None:  # declared: this process read the block as it started
            name = agent_entry(spec, self.server.name)[0]
            servers = getattr(getattr(self.server.system_config, "plugins", None), "servers", None) or {}
            held = servers.get(name)  # by whichever instance: machine folders overlap
            offer = {"name": name, "declared": bool(getattr(held, "from_machine_file", False))
                     and str(getattr(held, "machine", None) or "") == machine_id}
        return {"id": machine_id, "file": str(found.path), "writable": found.writable,
                "root_file": f"{machine_id}.yaml", "files": files, "versions": versions,
                "problems": self._problems(tree), "graph": self._graph(tree), "layout": self.store.layout(machine_id),
                "agents": agents, "offer": offer, **self._runner(machine_id)}

    def machine_of_run(self, run_id: str, *, user_id: Optional[str] = None) -> dict[str, Any]:
        """The machine a run runs, shaped as get_machine answers but read from the run's snapshot and never
        writable: a dynamic workflow has no saved file to open. ``from_run`` names the run it came from."""
        row = self._run(run_id, user_id)
        try:
            tree = load_snapshot(row.get("definition") or {}, execute_python=False)
        except Exception as exc:
            raise ServiceError(409, f"run {run_id}: its definition does not load ({exc})") from None
        # checked as get_machine checks a saved one, by the run's runner and a workflow's author
        tree = validate_tree(tree, self.config_check(row.get("runner"),
                                                     caller=(row.get("workflow") or {}).get("caller")))
        files: dict[str, str] = {}
        for path, loaded in tree.files.items():
            if loaded.local_of is not None:
                continue  # a machine inside the file: its text is the file's
            files[path] = loaded.text
            if loaded.python_path and loaded.python_text is not None:
                files[loaded.python_path] = loaded.python_text
        machine_id = row.get("machine_id") or ""
        return {"id": machine_id, "file": tree.root, "writable": False, "from_run": run_id,
                "root_file": tree.root, "files": files, "versions": {path: version_of(text) for path, text in files.items()},
                "problems": self._problems(tree), "graph": self._graph(tree), "layout": {}, "agents": [], "offer": None,
                "runner": row.get("runner") or self.server.runner_agent}

    def create_machine(self, machine_id: str, title: Optional[str] = None) -> dict[str, Any]:
        from .model.spec import check_name

        try:
            check_name(machine_id, "machine id")
        except ValueError as exc:
            raise ServiceError(422, str(exc)) from None
        if self.store.find(machine_id) is not None:
            raise ServiceError(409, f"machine {machine_id!r} exists already")
        title = title or machine_id.replace("_", " ").title()
        if not isinstance(title, str) or not title.isprintable():
            raise ServiceError(422, "title is one line of printable text")
        text = NEW_MACHINE.format(id=machine_id, title=json.dumps(title, ensure_ascii=False))  # JSON is valid YAML
        try:
            self.store.write_files(machine_id, {f"{machine_id}.yaml": text})
        except FileInTheWay:  # made meanwhile, or a file no root lists
            raise ServiceError(409, f"machine {machine_id!r} exists already") from None
        except PermissionError as exc:
            raise ServiceError(403, str(exc)) from None
        except NotUtf8 as exc:
            raise ServiceError(422, str(exc)) from None
        return self.get_machine(machine_id)

    def delete_machine(self, machine_id: str, expected_version: str) -> dict[str, Any]:
        """Delete a machine of a writable root: its file (the version the caller saw), its layout and its companion
        module -- unless another machine uses that module, or it lies outside the writable roots. Refused while
        another machine imports it: that one would stop loading. Its runs keep their snapshot and stay readable."""
        self._require(machine_id)
        try:
            found, _ = self.store.read(machine_id)  # a file that is not UTF-8 says so, before it is loaded
        except NotUtf8 as exc:
            raise ServiceError(422, str(exc)) from None
        own = self.store.load(machine_id).root_file
        importers, sharers = [], []
        for other in self.store.list():
            if other.id == machine_id:
                continue
            try:
                tree = self.store.load(other.id)
            except Exception:  # a broken machine imports nothing that loads
                continue
            if any(_same_file(path, found.path) for path in tree.files if path != tree.root):
                importers.append(other.id)
            if own.python_path and any(f.python_path and _same_file(f.python_path, own.python_path)
                                       for f in tree.files.values()):
                sharers.append(other.id)
        if importers:
            raise ServiceError(409, f"{machine_id!r} is imported by {', '.join(sorted(importers))}: remove those "
                                    "imports first")
        module = Path(own.python_path) if own.python_path else None
        keep = module is None or sharers or not self.store.is_writable(module)
        try:
            removed = self.store.delete(machine_id, expected_version=expected_version,
                                        companion=None if keep else module)
        except VersionConflict as exc:
            raise ServiceError(409, f"the machine changed since it was read ({exc}): reload it first") from None
        except PermissionError as exc:
            raise ServiceError(403, str(exc)) from None
        except NotUtf8 as exc:
            raise ServiceError(422, str(exc)) from None
        return {"deleted": machine_id, "files": [Path(path).name for path in removed],
                "kept_module": Path(module).name if module is not None and keep else None}

    def _tree_from(self, files: Optional[dict[str, str]], yaml: Optional[str],
                   machine_id: Optional[str]) -> tuple[str, dict[str, str], MachineTree]:
        if files is None and yaml is None:
            raise ServiceError(422, "pass files {relative path: text} or yaml")
        if files is not None and not isinstance(files, dict):
            raise ServiceError(422, f"files must be an object {{relative path: text}}, not {type(files).__name__}")
        if yaml is not None and not isinstance(yaml, str):
            raise ServiceError(422, f"yaml must be the machine's text, not {type(yaml).__name__}")
        if files is None:
            files = {}
        files = {str(k): str(v) for k, v in files.items()}
        if yaml is not None:
            machine_id = machine_id or _id_of(yaml)
            if not machine_id:
                raise ServiceError(422, "the YAML has no id: (and no machine_id was given)")
            files[f"{machine_id}.yaml"] = yaml
        if not machine_id:
            roots = [rel for rel in files if rel.endswith(".yaml") and "/" not in rel and os.sep not in rel]
            ids = [_id_of(files[rel]) for rel in roots]
            machine_id = next((i for i, rel in zip(ids, roots) if i and rel == f"{i}.yaml"), None)
            if not machine_id:
                raise ServiceError(422, "name the root machine with machine_id (its file is <machine_id>.yaml)")
        from .model.spec import check_name

        try:  # as create_machine's: "sub/x" would be saved where no machine root lists it (API-7)
            check_name(machine_id, "machine id")
        except ValueError as exc:
            raise ServiceError(422, str(exc)) from None
        if f"{machine_id}.yaml" not in files and self.store.find(machine_id) is None:
            raise ServiceError(422, f"files has no {machine_id}.yaml")
        try:
            tree = self.store.load_files(files, machine_id=machine_id)
        except PermissionError as exc:
            raise ServiceError(403, str(exc)) from None
        return machine_id, files, tree

    def validate(self, files: Optional[dict[str, str]] = None, yaml: Optional[str] = None,
                 machine_id: Optional[str] = None) -> dict[str, Any]:
        machine_id, _, tree = self._tree_from(files, yaml, machine_id)
        tree = self._validate(tree)
        return {"machine_id": machine_id, "problems": self._problems(tree), "graph": self._graph(tree)}

    def save_machine(self, machine_id: Optional[str], files: dict[str, str],
                     expected_versions: Optional[dict[str, str]] = None, force: bool = False) -> dict[str, Any]:
        twice = _one_file_twice(files)
        if twice:  # validation would read one text and the write leave the other on the disk
            raise ServiceError(422, f"{twice[0]} and {twice[1]} are one file here: send it once")
        machine_id, files, tree = self._tree_from(files, None, machine_id)
        tree = self._validate(tree)
        errors = [p for p in tree.problems if p.level == "error"]
        if errors and not force:
            first = "; ".join(f"{p.file.rsplit('/', 1)[-1]}:{p.line or '?'} {p.code} {p.message}" for p in errors[:3])
            raise ServiceError(422, f"{len(errors)} error(s), not saved: {first}")
        hidden = self._hides_a_machine(machine_id, files)
        if hidden:
            raise ServiceError(409, hidden)
        extra = [] if force else self._not_in_tree(machine_id, files, tree)
        if extra:  # validation saw only the tree: a file outside it would be written unchecked (API-7)
            raise ServiceError(422, f"{', '.join(extra)}: not part of machine {machine_id!r} (neither imported nor "
                                    "its python module) -- save each machine under its own id")
        try:
            versions = self.store.write_files(machine_id, files, expected_versions)
        except FileInTheWay as exc:
            if exc.rel in self._own_files(machine_id):  # the machine's own file, sent without the version read
                raise ServiceError(409, f"{exc.rel} is a file of machine {machine_id!r} already: pass its version "
                                        "from get_machine in expected_versions to change it") from None
            raise ServiceError(409, str(exc)) from None
        except VersionConflict as exc:
            raise ServiceError(409, str(exc)) from None
        except PermissionError as exc:
            raise ServiceError(403, str(exc)) from None
        except NotUtf8 as exc:
            raise ServiceError(422, str(exc)) from None
        return {"machine_id": machine_id, "versions": versions, "problems": self._problems(tree),
                "graph": self._graph(tree)}

    async def edit_machine(self, machine_id: str, op: dict[str, Any], expected_version: Optional[str],
                           drafts: Optional[dict[str, str]] = None) -> dict[str, Any]:
        """One graph edit. On the file (its version the caller read), written at once; or, given ``drafts`` (the
        caller's unsaved files, by relative path), on the root file's draft, else the file: nothing is written, the
        answer is ``graph`` and ``problems`` of the drafts and ``draft``, the new root text."""
        from .model.yamledit import EditError, apply_op

        self._require(machine_id)
        try:
            found, text = self.store.read(machine_id)
        except NotUtf8 as exc:
            raise ServiceError(422, str(exc)) from None
        root = f"{machine_id}.yaml"
        if drafts is not None:
            try:
                draft = await asyncio.to_thread(apply_op, str(drafts.get(root, text)), op)
            except EditError as exc:
                raise ServiceError(422, str(exc)) from None
            def checked() -> dict[str, Any]:  # load, validate and lay out: off the event loop (API-2)
                tree = self._validate(self._tree_from({**drafts, root: draft}, None, machine_id)[2])
                return {"machine_id": machine_id, "problems": self._problems(tree), "graph": self._graph(tree),
                        "draft": draft, **self._rename_warnings(machine_id, op, tree)}
            return await asyncio.to_thread(checked)
        if expected_version != version_of(text):
            raise ServiceError(409, f"the file changed since you read it (current version {version_of(text)})")
        try:
            # the edit renders the file anew (a batch once per edit it holds): off the event loop. The write stays
            # on it and checks the version again -- a request that wrote meanwhile makes this one a conflict
            new_text = await asyncio.to_thread(apply_op, text, op)
        except EditError as exc:
            raise ServiceError(422, str(exc)) from None
        try:
            self.store.write_files(machine_id, {root: new_text}, {root: expected_version})
        except VersionConflict as exc:
            raise ServiceError(409, str(exc)) from None
        except PermissionError as exc:
            raise ServiceError(403, str(exc)) from None
        except NotUtf8 as exc:
            raise ServiceError(422, str(exc)) from None
        return await asyncio.to_thread(lambda: {**self.get_machine(machine_id),
                                                **self._rename_warnings(machine_id, op)})

    def _rename_warnings(self, machine_id: str, op: dict[str, Any], tree: Optional[MachineTree] = None
                         ) -> dict[str, Any]:
        """A rename_state (alone or in a batch) leaves the old name where code reads it as a string -- the
        companion module's ``run.visits["old"]``, say: the lines that still name it, as ``warnings`` (MOD-2)."""
        from .model.yamledit import companion_mentions

        ops = op.get("ops") if op.get("op") == "batch" and isinstance(op.get("ops"), list) else [op]
        renamed = [o.get("old") for o in ops if isinstance(o, dict) and o.get("op") == "rename_state"
                   and isinstance(o.get("old"), str)]
        if not renamed:
            return {}
        try:
            root = (tree or self.store.load(machine_id)).root_file
        except Exception:  # a machine that does not load: the answer's problems say why
            return {}
        if not root.python_text:
            return {}
        warnings = []
        for old in renamed:
            lines = companion_mentions(root.python_text, old)
            if lines:
                warnings.append(f"{Path(root.python_path or '').name} still names {old!r} at line "
                                f"{', '.join(map(str, lines))}: code that reads run.visits or run.state by that name "
                                "needs the new one")
        return {"warnings": warnings} if warnings else {}

    def save_layout(self, machine_id: str, layout: dict[str, Any]) -> dict[str, Any]:
        self._require(machine_id)
        try:
            self.store.write_layout(machine_id, layout)
        except PermissionError as exc:
            raise ServiceError(403, str(exc)) from None
        return {}

    def kinds(self) -> list[dict[str, Any]]:
        return describe_kinds()
