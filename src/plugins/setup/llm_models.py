"""LLM models and profiles: what the configuration defines, where, and a change written to one of two places.

`config` is the file that defines the entry (a new model goes where the one it extends is, a new profile where the
profiles are); `local` is config/local.yaml, this machine's last layer, which no `git pull` meets. The local layer is
merged over the files field by field: a field left out keeps what the files say, `field: null` takes it away on this
machine.

A write keeps the file's comments and layout outside the edited entry (the agent editor's round-trip,
plugins.agent_editor.yaml_text), and nothing is written unless the configuration loads with the change in it.
A key is never written here: `api_key` may only name a variable (`${NAME}`), its value goes into
config/local.env through the Setup panel's keys.
"""
from __future__ import annotations

import codecs
import contextlib
import copy
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Collection, Iterator, NamedTuple, Optional

import yaml
from ruamel.yaml.comments import CommentedMap

from agent_system.api.agent_routes import route_host
from agent_system.config.inheritance import _resolve_model_inheritance
from agent_system.config.environment import ENV_PLACEHOLDER, text_encoding
from agent_system.config.layers import LOCAL_CONFIG, config_files, pending, read_config_bytes, read_config_text, \
    read_layers
from agent_system.config.local_layer import writing
from agent_system.config.settings import get_tool_server_config, preview_settings
from agent_system.llm.pricing import load_pricing
from agent_system.utils import yaml_io
from plugins.agent_editor.config_view import quiet_loader
from plugins.agent_editor.errors import StoreError
from plugins.agent_editor.files import atomic_write
from plugins.agent_editor.yaml_text import dump, render, to_node, unified_diff, update_node

SECTIONS = ("models", "profiles")
TARGETS = ("config", "local")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}\Z")
#: What a listing shows of a model, resolved through `extends`.
SHOWN = ("provider", "model", "base_url", "context_window", "max_tokens", "thinking_level")
#: A key that names a chat profile: an agent's llm_profile, llm_profile_worker, a default_profile ...
PROFILE_KEY = re.compile(r"(?:\A|_)profile(?:_advanced|_worker)?\Z")


def _rel(path: Path, cfg_path: Path) -> str:
    try:
        return path.resolve().relative_to(cfg_path.parent.parent.resolve()).as_posix()
    except ValueError:
        return path.name


def _section(data: Any, section: str) -> dict:
    llm = data.get("llm_system") if isinstance(data, dict) else None
    entries = llm.get(section) if isinstance(llm, dict) else None
    return entries if isinstance(entries, dict) else {}


def _read(path: Path) -> dict:
    try:
        return yaml_io.safe_load(read_config_text(path)) or {}
    except (OSError, ValueError, yaml.YAMLError):
        return {}   # the loader names a file it cannot read; the listing goes on without it


def _defined(cfg_path: Path) -> tuple[dict, dict]:
    """Per section and name: the files (not the local layer) that define it, in load order; and the local layer's
    entries."""
    local_path = cfg_path.parent / LOCAL_CONFIG
    files: dict = {section: {} for section in SECTIONS}
    local: dict = {section: {} for section in SECTIONS}
    for path in config_files(str(cfg_path)):
        data = _read(path)
        is_local = path.resolve() == local_path.resolve()
        for section in SECTIONS:
            for name, entry in _section(data, section).items():
                if is_local:
                    local[section][name] = entry
                else:
                    files[section].setdefault(name, []).append(path)
    return files, local


def catalogue(cfg_path: Path) -> dict[str, Any]:
    """Every model and profile as the configuration merges it: a model with its fields resolved through `extends`,
    the files that define it and what the local layer sets of it."""
    merged = read_layers(cfg_path)
    resolved = copy.deepcopy(merged)
    _resolve_model_inheritance(resolved)
    files, local = _defined(cfg_path)
    profiles = _section(merged, "profiles")
    used: dict[str, list[str]] = {}
    for name, profile in profiles.items():
        if isinstance(profile, dict) and profile.get("model_ref"):
            used.setdefault(str(profile["model_ref"]), []).append(name)
    prices = load_pricing()
    models = []
    for name, entry in sorted(_section(merged, "models").items()):
        full = _section(resolved, "models").get(name) or {}
        price = prices.get(str(full.get("model") or ""))
        models.append({"name": name, "extends": (entry or {}).get("extends") if isinstance(entry, dict) else None,
                       **{key: full.get(key) for key in SHOWN}, "service": service(full),
                       "price": {key: price[key] for key in ("input", "output") if key in price} if price else None,
                       "defined_in": [_rel(p, cfg_path) for p in files["models"].get(name, [])],
                       "local": name in local["models"], "used_by": sorted(used.get(name, []))})
    services = {model["name"]: model["service"] for model in models}
    listed = []
    for name, entry in sorted(profiles.items()):
        entry = entry if isinstance(entry, dict) else {}
        listed.append({"name": name, "model_ref": entry.get("model_ref"), "description": entry.get("description"),
                       "service": services.get(str(entry.get("model_ref") or "")),
                       "defined_in": [_rel(p, cfg_path) for p in files["profiles"].get(name, [])],
                       "local": name in local["profiles"]})
    return {"models": models, "profiles": listed}


def profile_users(config: Any, agents: set[str]) -> dict[str, list[str]]:
    """Per profile, the enabled servers that name it, as their configuration resolves (inherited too). An agent counts
    wherever it names one; another server only outside agent_config -- every server inherits that block, an agent's
    profiles among it, from the defaults."""
    used: dict[str, set[str]] = {}
    servers = getattr(getattr(config, "plugins", None), "servers", None) or {}
    for name, raw in servers.items():
        if not getattr(raw, "enabled", False):
            continue
        try:
            resolved = get_tool_server_config(name, config)
            data = resolved.model_dump() if resolved is not None else {}
        except Exception:  # noqa: BLE001 - an entry that does not resolve (the runtime reports it): what it writes
            data = raw.model_dump(exclude_unset=True)
        if name not in agents:
            data.pop("agent_config", None)
        for _, value in _profile_refs(data, name):
            for one in value if isinstance(value, list) else [value]:
                if isinstance(one, str) and one:
                    used.setdefault(one, set()).add(name)
    return {profile: sorted(names) for profile, names in used.items()}


def service(model: dict) -> Optional[str]:
    """Where a model's requests go, as the chat's model picker groups them: the host, else the provider's name."""
    return route_host(SimpleNamespace(base_url=model.get("base_url"), provider=model.get("provider"),
                                      batch_provider=model.get("batch_provider"))) or model.get("provider")


def entry(cfg_path: Path, section: str, name: str) -> dict[str, Any]:
    """One entry as each place holds it: the file that defines it (its own fields, not inherited ones), the local
    layer, and -- for a model -- every field after `extends` and the local layer."""
    _check_section(section)
    files, local = _defined(cfg_path)
    paths = files[section].get(name, [])
    own = _section(_read(paths[-1]), section).get(name) if paths else None
    overlay = local[section].get(name)
    if own is None and overlay is None:
        raise StoreError(404, f"no {section[:-1]} named {name!r}")
    result: dict[str, Any] = {"section": section, "name": name, "config": own, "local": overlay,
                              "config_file": _rel(_target(cfg_path, section, name, own or overlay, "config"), cfg_path)}
    if section == "models":
        result["resolved"] = resolved_model(cfg_path, name)
    return result


def resolved_model(cfg_path: Path, name: str) -> Optional[dict]:
    """The model entry as the files write it after `extends` and the local layer, its ${VAR}s not expanded."""
    resolved = read_layers(cfg_path)
    _resolve_model_inheritance(resolved)
    return _section(resolved, "models").get(name)


def _check_section(section: str) -> None:
    if section not in SECTIONS:
        raise StoreError(400, f"section must be one of {', '.join(SECTIONS)}")


def _target(cfg_path: Path, section: str, name: str, new: Optional[dict], target: str) -> Path:
    """The file a change goes into: config/local.yaml, or the file that defines the entry -- for a new model the
    one that defines the model it extends, else the file holding the profiles (config/llm.yaml as shipped)."""
    if target == "local":
        return cfg_path.parent / LOCAL_CONFIG
    files, _ = _defined(cfg_path)
    paths = files[section].get(name)
    if paths:
        return paths[-1]
    parent = (new or {}).get("extends") if section == "models" else None
    if parent and files["models"].get(parent):
        return files["models"][parent][-1]
    for path in files["profiles"].values():
        return path[-1]
    return cfg_path


def _check_entry(value: Any, path: str = "") -> None:
    """No key in an entry: `api_key` names a variable, and its value lives in config/local.env."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "api_key" and item is not None and not (
                    isinstance(item, str) and ENV_PLACEHOLDER.fullmatch(item.strip())):
                raise StoreError(400, f"{path}api_key must name a variable like ${{OPENROUTER_API_KEY}}: the key "
                                      "itself is entered in the Setup panel (API keys), never in a config file")
            _check_entry(item, f"{path}{key}.")
    elif isinstance(value, list):
        for item in value:
            _check_entry(item, path)


@contextlib.contextmanager
def sole_writer(cfg_path: Path, dry_run: bool) -> Iterator[None]:
    """The lock of all who write the files beside *cfg_path* (local_layer.writing); none for a dry run, which a folder
    this process may not write to shows too. StoreError where it is not to be had."""
    with contextlib.ExitStack() as held:
        if not dry_run:
            try:
                held.enter_context(writing(cfg_path))
            except OSError as error:
                raise StoreError(400, f"{cfg_path.parent.name}/ cannot be written: {error}") from None
        yield


def write(cfg_path: Path, section: str, name: str, new: Optional[dict], target: str,
          dry_run: bool = False, create: bool = False, changed: Optional[Collection[str]] = None) -> dict[str, Any]:
    """Set `llm_system.<section>.<name>` to *new* (None takes it out) in the file *target* names. The answer: the
    file and the diff; with *dry_run* nothing is written. With *create* the name must be a new one. StoreError where
    it must not or cannot be.

    A change to the config file also takes out of config/local.yaml what it sets of the fields this change sets
    anew -- that layer merges over the file and would keep them as they were on this machine -- and what it sets to
    what the file says now: what is saved is what runs. Set anew are the fields *changed* names (a form knows what
    a person touched: one set back to the file's value is set anew too), else those whose value in the file
    changes. The answer then names both files, its diff holds both. Taking an entry out of the config file takes
    this computer's part of it out too: left behind, it would be an entry of a few fields, still named.
    Nothing is written unless the configuration loads with every change in it (judged on the bytes, before a file
    is touched)."""
    _check_section(section)
    if target not in TARGETS:
        raise StoreError(400, f"target must be one of {', '.join(TARGETS)}")
    if not isinstance(name, str) or not NAME.match(name):
        raise StoreError(400, "a name is letters, digits, '.', '_' and '-', at most 100, starting with a letter or digit")
    if new is not None and not isinstance(new, dict):
        raise StoreError(400, "an entry is a mapping of fields")
    if new is not None:
        _check_entry(new)
        if section == "profiles" and not new.get("model_ref") and target == "config":
            raise StoreError(400, "a profile needs model_ref: the model entry it uses")
    with sole_writer(cfg_path, dry_run):
        files, local = _defined(cfg_path)
        if create and (files[section].get(name) or name in local[section]):
            raise StoreError(409, f"a {section[:-1]} named {name!r} exists already: open it to change it, or choose "
                                  "another name")
        broken_before = _broken(cfg_path)
        plans = [_plan(cfg_path, section, name, new, target)]
        here = local[section].get(name)
        if target == "config" and new is not None and isinstance(here, dict):
            previous = plans[0].previous if isinstance(plans[0].previous, dict) else {}
            anew = set(changed) if changed is not None else {key for key in {*new, *previous}
                                                             if new.get(key) != previous.get(key)}
            runs = {**new, **{key: value for key, value in here.items() if key not in anew}}
            with pending({plans[0].path: plans[0].data}):   # judged against the file as this change leaves it
                plans.append(_plan(cfg_path, section, name, runs, "local"))
        elif target == "config" and new is None and here is not None and files[section].get(name):
            # the entry goes: what this computer set of it would stay behind as an entry of a few fields, still named
            with pending({plans[0].path: plans[0].data}):
                plans.append(_plan(cfg_path, section, name, None, "local"))
        changes = [plan for plan in plans if plan.diff]
        result: dict[str, Any] = {"file": ", ".join(plan.rel for plan in changes) or plans[0].rel,
                                  "diff": "".join(plan.diff for plan in changes)}
        if not changes:
            return result
        with pending({plan.path: plan.data for plan in changes}):
            # on the configuration the write would leave: neither a preview the write refuses nor a file another
            # process reads while it does not load
            _verify(cfg_path, broken_before)
        if not dry_run:
            apply(changes)
    return result


def apply(changes: list["_Plan"]) -> None:
    """Write each planned file, all or nothing: the first file without the second is a third state."""
    written: list[_Plan] = []
    for plan in changes:
        try:
            atomic_write(plan.path, plan.data)
        except OSError as error:
            stuck = []
            for done in written:
                try:
                    _put_back(done.path, done.raw)
                except OSError:
                    stuck.append(done.rel)
            raise StoreError(400, f"{plan.rel} cannot be written: {error}" + (
                f"; {', '.join(stuck)} was changed and could not be put back: compare it with the diff" if stuck
                else "")) from None
        written.append(plan)


class _Plan(NamedTuple):
    """One file's change: its new bytes and the diff, not written yet; *previous* is the entry it held."""
    path: Path
    rel: str
    raw: Optional[bytes]
    data: bytes
    diff: str
    previous: Any


def _plan(cfg_path: Path, section: str, name: str, new: Optional[dict], target: str) -> _Plan:
    """The bytes the file *target* names holds with `<section>.<name>` set to *new*; for the local layer only what
    differs from the files (nothing there: its entry goes)."""
    nothing_over = False
    if target == "local" and new is not None:
        new = _over(cfg_path, section, name, new)
        if not new:   # the files say it all: the local entry goes, where there is one
            new, nothing_over = None, True
    path = _target(cfg_path, section, name, new, target)
    rel = _rel(path, cfg_path)
    raw = read_config_bytes(path) if path.is_file() else None
    encoding = text_encoding(raw or b"")   # as the loader reads it: UTF-8, with a BOM or not, or UTF-16
    written_as = encoding if encoding == "utf-16" or (raw or b"").startswith(codecs.BOM_UTF8) else "utf-8"
    try:
        old = (raw or b"").decode(encoding)
    except UnicodeDecodeError:
        raise StoreError(400, f"{rel} is no text the configuration reads: fix it by hand") from None
    crlf = "\r\n" in old
    src = old.replace("\r\n", "\n")
    before = yaml_io.safe_load(src) or {}
    if not isinstance(before, dict):
        raise StoreError(400, f"{rel} is no mapping")
    expected = copy.deepcopy(before)
    llm = expected.get("llm_system")
    if not isinstance(llm, dict):
        llm = expected["llm_system"] = {}
    place = llm.get(section)
    if not isinstance(place, dict):
        place = llm[section] = {}
    previous = place.get(name)
    if new is None:
        if name not in place:
            if nothing_over:
                return _Plan(path, rel, raw, raw or b"", "", previous)
            raise StoreError(404, f"{rel} defines no {section[:-1]} named {name!r}")
        del place[name]
        _prune(expected)
    else:
        place[name] = new

    def edit(doc: CommentedMap) -> None:
        if not isinstance(doc.get("llm_system"), CommentedMap):
            doc["llm_system"] = CommentedMap()
        node = doc["llm_system"]
        if not isinstance(node.get(section), CommentedMap):
            node[section] = CommentedMap()
        node = node[section]
        if new is None:
            del node[name]
            _prune(doc)
        elif name in node and isinstance(previous, dict):
            update_node(node, name, previous, new)
        else:
            node[name] = to_node(new)

    text = render(src, edit, expected) if src.strip() else dump(to_node(expected))
    data = (text.replace("\n", "\r\n") if crlf else text).encode(written_as)
    return _Plan(path, rel, raw, data, unified_diff(src, text, rel), previous)


def _prune(doc: Any) -> None:
    """A section left empty goes, and llm_system with it: config/local.yaml keeps no `models: {}`."""
    llm = doc.get("llm_system")
    for section in SECTIONS:
        if isinstance(llm, dict) and llm.get(section) == {}:
            del llm[section]
    if llm == {}:
        del doc["llm_system"]


def _over(cfg_path: Path, section: str, name: str, new: dict) -> Optional[dict]:
    """What the local layer has to set for the entry to be *new*: the fields that differ from the file that defines
    it. The layer merges over the files, so a field the files have and *new* lacks stays as the files have it; one
    *new* sets to null is taken away on this machine."""
    files, _ = _defined(cfg_path)
    paths = files[section].get(name)
    own = _section(_read(paths[-1]), section).get(name) if paths else None
    if not isinstance(own, dict):
        return new
    return {key: value for key, value in new.items() if own.get(key) != value or key not in own}


def _broken(cfg_path: Path) -> set[str]:
    """What names an entry there is not: a profile its model, the default profile, an agent or plugin its profile."""
    data = read_layers(cfg_path)
    models, profiles = _section(data, "models"), _section(data, "profiles")
    broken = {f"profile {name} names model {profile['model_ref']}" for name, profile in profiles.items()
              if isinstance(profile, dict) and profile.get("model_ref") and profile["model_ref"] not in models}
    llm = data.get("llm_system") if isinstance(data, dict) else None
    named = [("llm_system.default_profile", llm.get("default_profile") if isinstance(llm, dict) else None)]
    plugins = data.get("plugins") if isinstance(data, dict) else None
    named += _profile_refs(plugins.get("servers") if isinstance(plugins, dict) else None, "plugins.servers")
    for where, value in named:
        for one in value if isinstance(value, list) else [value]:
            if isinstance(one, str) and one and one not in profiles:
                broken.add(f"{where} names profile {one}")
    return broken


def _profile_refs(node: Any, where: str) -> list[tuple[str, Any]]:
    """Every (place, value) under *node* whose key names a chat profile."""
    found: list[tuple[str, Any]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str) and PROFILE_KEY.search(key):
                found.append((f"{where}.{key}", value))
            else:
                found += _profile_refs(value, f"{where}.{key}")
    return found


def _verify(cfg_path: Path, broken_before: set[str]) -> None:
    """The written configuration loads, and nothing names an entry there is not that did not before. (The entry
    itself is there: every file a write goes into is one the loader reads.)"""
    with quiet_loader():
        try:
            preview_settings(str(cfg_path))
        except Exception as error:  # noqa: BLE001 -- anything the loader refuses is the reason to put it back
            raise StoreError(422, f"the configuration does not load with this change, nothing kept: {error}")
    broken = sorted(_broken(cfg_path) - broken_before)
    if broken:
        raise StoreError(422, f"this would leave a name pointing at nothing: {'; '.join(broken[:10])}; nothing kept")


def _put_back(path: Path, raw: Optional[bytes]) -> None:
    if raw is None:
        path.unlink(missing_ok=True)
    else:
        atomic_write(path, raw)
