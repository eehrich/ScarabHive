"""The whole configuration, one value at a time, and the price table.

A value is addressed by its path, a list of keys (`["plugins", "servers", "chat", "agent_config", "max_steps"]`):
a list, not a dotted string, because model and profile names hold dots. `read` shows a value as the configuration
merges it, as the file that defines it holds it and as config/local.yaml sets it; `find` looks for a key or value;
`write` sets or removes one value in the file that defines it or in config/local.yaml -- with the guarantees of an LLM
entry's write (llm_models): the file's comments and layout kept, a dry run answering the diff, nothing written unless
the configuration loads with the change, and no key's value in a file.

`write_price` sets or removes one model's rates in config/llm_pricing.yaml, which no configuration layer reads: the
usage tracker reads it on its next call.
"""
from __future__ import annotations

import codecs
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from ruamel.yaml.comments import CommentedMap

from agent_system.config.environment import environment_at_restart, text_encoding
from agent_system.config.layers import AUTH_RULE_SECTIONS, LOCAL_CONFIG, MASTER_ONLY_SECTIONS, _named_includes, \
    config_files, pending, read_config_bytes, read_layers, read_master
from agent_system.llm import pricing
from agent_system.utils import yaml_io
from plugins.agent_editor.config_view import PLACEHOLDER, _secret_names, hide_environment
from plugins.agent_editor.errors import StoreError
from plugins.agent_editor.yaml_text import dump, render, to_node, unified_diff, update_node

from . import llm_models
from .llm_models import _Plan, _read, _rel

TARGETS = ("config", "local")
#: A key whose value is a secret -- and everything below it: in a file it may only name a variable (`${NAME}`,
#: also inside a text: "Bearer ${TOKEN}"), and a read shows no literal one. A true/false is no secret
#: (auth.reject_default_secret_key, auth.cors_credentials).
SECRET = re.compile(r"(?:\A|[-_])(?:api[-_]?key|secret(?:[-_]key)?|password|passwd|token|access[-_]token|"
                    r"private[-_]key|credentials?|authorization)\Z", re.IGNORECASE)
HIDDEN = "<hidden: a literal secret>"
#: A value read longer than this (as JSON) is shown as its keys: read one below it.
SHOWN_CHARS = 12000
FOUND = 60
PRICE_FIELDS = ("input", "output", "cached_input", "cache_write", "batch_discount")
MODEL_ID = re.compile(r"\S{1,200}\Z")   # ruamel quotes what YAML would read otherwise ("gemma4:12b")


def check_path(keys: Any) -> list[str]:
    if not (isinstance(keys, list) and keys and len(keys) <= 20
            and all(isinstance(key, str) and key.strip() and len(key) <= 200 for key in keys)):
        raise StoreError(400, "path is a list of keys, e.g. [\"plugins\", \"servers\", \"chat\", \"agent_config\", "
                              "\"max_steps\"] -- at least one, at most 20")
    return list(keys)


def _at(data: Any, keys: list[str]) -> tuple[bool, Any]:
    for key in keys:
        if not isinstance(data, dict) or key not in data:
            return False, None
        data = data[key]
    return True, data


def _depth(data: Any, keys: list[str]) -> int:
    """How many keys of the path the mapping holds, from the top."""
    for depth, key in enumerate(keys):
        if not isinstance(data, dict) or key not in data:
            return depth
        data = data[key]
    return len(keys)


def _secret(keys: list[str]) -> bool:
    """Whether a value at this path is a secret: some key on it names one."""
    return any(SECRET.search(str(key)) for key in keys)


def _literal(value: Any) -> bool:
    """A value that would be a literal secret under a secret's key: no true/false, no null, no empty text, no text
    naming a variable."""
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, str):
        return bool(value.strip()) and not PLACEHOLDER.search(value)
    return not isinstance(value, (dict, list))


def mask(value: Any, secret: bool = False) -> Any:
    """`value` with every literal secret hidden: a scalar under a key naming a secret, at any depth below it."""
    if isinstance(value, dict):
        return {k: mask(v, secret or bool(SECRET.search(str(k)))) for k, v in value.items()}
    if isinstance(value, list):
        return [mask(item, secret) for item in value]
    return HIDDEN if secret and _literal(value) else value


def _check_secrets(value: Any, keys: list[str]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _check_secrets(v, [*keys, str(k)])
    elif isinstance(value, list):
        for item in value:
            _check_secrets(item, keys)
    elif _secret(keys) and _literal(value):
        raise StoreError(400, f"{'.'.join(keys)} may only name a variable like ${{OPENROUTER_API_KEY}}: a key's "
                              "value is entered in the Setup panel (API keys), never written into a config file")


def _shown(value: Any, keys: list[str]) -> Any:
    """A value small enough to show, else a mapping's keys with what each holds."""
    value = mask(value, _secret(keys))
    if len(json.dumps(value, default=str)) <= SHOWN_CHARS:
        return value
    if isinstance(value, dict):
        return {"$keys": {str(k): (f"mapping of {len(v)}" if isinstance(v, dict) else f"list of {len(v)}"
                                   if isinstance(v, list) else v) for k, v in value.items()},
                "$note": "too long to show whole: read a key below this path"}
    return {"$note": f"too long to show: a {type(value).__name__} of {len(value) if hasattr(value, '__len__') else '?'}"}


def _files(cfg_path: Path) -> tuple[list[Path], Path]:
    local = (cfg_path.parent / LOCAL_CONFIG).resolve()
    return [path for path in config_files(str(cfg_path)) if path.resolve() != local], cfg_path.parent / LOCAL_CONFIG


def _read_from(cfg_path: Path, files: list[Path], keys: list[str]) -> list[Path]:
    """The files the loader takes the value at *keys* from: a section only the master config file may set (auth,
    paths, includes) only from the master -- and auth's route rules from an include the master names by its path."""
    if keys[0] not in MASTER_ONLY_SECTIONS:
        return files
    master = cfg_path.resolve()
    named: set[Path] = set()
    if keys[0] == "auth" and len(keys) > 1 and keys[1] in AUTH_RULE_SECTIONS:
        try:
            named = {(cfg_path.parent / inc).resolve() for inc in _named_includes(read_master(cfg_path))}
        except Exception:  # noqa: BLE001 -- a master that does not load: the write's own check says so
            named = set()
    return [path for path in files if path.resolve() == master or path.resolve() in named]


def _target(cfg_path: Path, keys: list[str], target: str) -> Path:
    """The file a value goes into: config/local.yaml; or the file that defines it -- where several do, the last, whose
    value wins; for a new value the first file that holds the most of its path, so that a new server goes where the
    servers are (config/plugins.yaml), not into the last plugin's file. A section only the master config file may set
    goes there."""
    files, local = _files(cfg_path)
    if target == "local":
        return local
    held = [(_depth(_read(path), keys), path) for path in _read_from(cfg_path, files, keys)]
    full = [path for depth, path in held if depth == len(keys)]
    if full:
        return full[-1]
    deepest = max((depth for depth, _ in held), default=0)
    return next((path for depth, path in held if depth == deepest), cfg_path) if deepest else cfg_path


def read(cfg_path: Path, keys: Any) -> dict[str, Any]:  # checked here: a tool's argument
    """The value as the configuration merges it (`effective`), as the file that defines it holds it (`config`) and as
    config/local.yaml sets it (`local`, absent: not set there)."""
    keys = check_path(keys)
    found, effective = _at(read_layers(cfg_path), keys)
    files, local_path = _files(cfg_path)
    defined_in = [path for path in _read_from(cfg_path, files, keys) if _depth(_read(path), keys) == len(keys)]
    in_local, local = _at(_read(local_path), keys)
    if not found and not defined_in and not in_local:
        raise StoreError(404, f"nothing is set at {keys}: find a key with `query`, or read the path above it")
    target = _target(cfg_path, keys, "config")
    result: dict[str, Any] = {"path": keys, "effective": _shown(effective, keys),
                              "config_file": _rel(target, cfg_path),
                              "defined_in": [_rel(path, cfg_path) for path in defined_in]}
    held, own = _at(_read(target), keys)
    if held:
        result["config"] = _shown(own, keys)
    if in_local:
        result["local"] = _shown(local, keys)
    return result


def find(cfg_path: Path, query: str) -> dict[str, Any]:
    """The paths whose key, or whose value (a scalar), contains *query*, case-insensitive -- in the merged
    configuration."""
    query = query.strip().lower()
    if not query:
        raise StoreError(400, "query is the text a key or value must contain")
    hits: list[dict[str, Any]] = []
    total = 0

    def walk(node: Any, path: list[str]) -> None:
        nonlocal total
        if isinstance(node, dict):
            for key, value in node.items():
                here = [*path, str(key)]
                secret = _secret(here)
                # a secret's value is not searched: a match would tell it, a few letters at a time
                scalars = [] if secret else value if isinstance(value, list) else [value]
                if query in str(key).lower() or any(not isinstance(item, (dict, list)) and query in str(item).lower()
                                                    for item in scalars):
                    total += 1
                    if len(hits) < FOUND:
                        shown = mask(value, secret)
                        text = json.dumps(shown, default=str)
                        hits.append({"path": here, "value": shown if len(text) <= 200 else text[:200] + " ..."})
                if isinstance(value, dict):   # a list is shown whole where it matches: a path ends at it
                    walk(value, here)

    walk(read_layers(cfg_path), [])
    return {"query": query, "found": hits, **({"left_out": total - len(hits)} if total > len(hits) else {})}


def plan_at(cfg_path: Path, path: Path, keys: list[str], new: Any, remove: bool = False) -> _Plan:
    """The bytes *path* holds with the value at *keys* set to *new* (or taken out, mappings left empty going with
    it), its comments and layout kept outside the change; not written."""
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
    expected = yaml_io.safe_load(src) or {}
    if not isinstance(expected, dict):
        raise StoreError(400, f"{rel} is no mapping")
    found, previous = _at(expected, keys)
    if remove and not found:
        return _Plan(path, rel, raw, raw or b"", "", None)
    node: Any = expected
    for depth, key in enumerate(keys[:-1]):
        if not isinstance(node.get(key), dict):
            if key in node and node[key] is not None:
                raise StoreError(400, f"{rel}: {keys[:depth + 1]} holds a {type(node[key]).__name__}, not a mapping: "
                                      "set that path instead")
            node[key] = {}
        node = node[key]
    if remove:
        del node[keys[-1]]
        _prune(expected, keys)
    else:
        node[keys[-1]] = new

    def edit(doc: CommentedMap) -> None:
        here: Any = doc
        for key in keys[:-1]:
            if not isinstance(here.get(key), CommentedMap):
                here[key] = CommentedMap()
            here = here[key]
        if remove:
            del here[keys[-1]]
            _prune(doc, keys)
        elif keys[-1] in here and found:
            update_node(here, keys[-1], previous, new)
        else:
            here[keys[-1]] = to_node(new)

    text = render(src, edit, expected) if src.strip() else dump(to_node(expected))
    data = (text.replace("\n", "\r\n") if crlf else text).encode(written_as)
    return _Plan(path, rel, raw, data, unified_diff(src, text, rel), previous)


def _prune(doc: Any, keys: list[str]) -> None:
    """The mappings on the path left empty go, innermost first: config/local.yaml keeps no `servers: {}`."""
    for depth in range(len(keys) - 1, 0, -1):
        found, node = _at(doc, keys[:depth])
        if found and node == {}:
            _, parent = _at(doc, keys[:depth - 1])
            del parent[keys[depth - 1]]


def write(cfg_path: Path, keys: Any, value: Any, target: str, dry_run: bool = True,
          remove: bool = False) -> dict[str, Any]:
    """Set the value at *keys* (or take it out) in the file that defines it or in config/local.yaml. A change to the
    config file also takes out of config/local.yaml what it sets at that path: that layer merges over the files and
    would keep it as it was on this machine. The answer: the files and the diff; with *dry_run* nothing is written."""
    keys = check_path(keys)
    if target not in TARGETS:
        raise StoreError(400, f"target must be one of {', '.join(TARGETS)}")
    if keys[0] in ("includes", "files") and target == "local":
        raise StoreError(400, f"{keys[0]} is read from the master config file only: write it with target config")
    if not remove:
        _check_secrets(value, keys)
    with llm_models.sole_writer(cfg_path, dry_run):
        broken_before = llm_models._broken(cfg_path)
        plans = [plan_at(cfg_path, _target(cfg_path, keys, target), keys, value, remove)]
        if remove and not plans[0].diff:
            raise StoreError(404, f"{plans[0].rel} sets nothing at {keys}")
        local_path = cfg_path.parent / LOCAL_CONFIG
        if target == "config" and _at(_read(local_path), keys)[0]:
            with pending({plans[0].path: plans[0].data}):
                plans.append(plan_at(cfg_path, local_path, keys, None, remove=True))
        changes = [plan for plan in plans if plan.diff]
        result: dict[str, Any] = {"file": ", ".join(plan.rel for plan in changes) or plans[0].rel,
                                  "diff": "".join(plan.diff for plan in changes)}
        if not changes:
            return result
        with pending({plan.path: plan.data for plan in changes}):
            try:
                llm_models._verify(cfg_path, broken_before)
            except StoreError as error:   # the loader's message may quote a value it expanded from a variable
                filled_in = environment_at_restart(str(cfg_path), remember=False)
                names = _secret_names(cfg_path.parent) | (set(filled_in) - set(os.environ))
                raise StoreError(error.status, hide_environment(str(error), names, filled_in)) from None
        if not dry_run:
            llm_models.apply(changes)
    return result


def check_price(price: Any) -> dict[str, float]:
    if not isinstance(price, dict) or not {"input", "output"} <= set(price) or set(price) - set(PRICE_FIELDS):
        raise StoreError(400, f"a price is a mapping with input and output, and optionally "
                              f"{', '.join(PRICE_FIELDS[2:])}: USD per 1M tokens (batch_discount: a multiplier)")
    for key, rate in price.items():
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate < 0:
            raise StoreError(400, f"{key} must be a number of 0 or more")
    return dict(price)


def read_price(model: str) -> dict[str, Any]:
    path = pricing.DEFAULT_PRICING_PATH
    entry = (_read(path) if path.is_file() else {}).get(model)
    return {"model": model, "price": entry if isinstance(entry, dict) else None,
            "file": f"config/{path.name}"}


def write_price(model: Any, price: Any, dry_run: bool = True, remove: bool = False) -> dict[str, Any]:
    """Set one model's rates in the price table (or take them out). The model is the provider's model id, as a model
    entry's `model` names it."""
    if not isinstance(model, str) or not MODEL_ID.match(model):
        raise StoreError(400, "model is the provider's model id, as a model entry's `model` field names it")
    new = None if remove else check_price(price)
    path = pricing.DEFAULT_PRICING_PATH
    with llm_models.sole_writer(path, dry_run):
        plan = plan_at(path.parent / "config.yaml", path, [model], new, remove)
        if remove and not plan.diff:
            raise StoreError(404, f"{plan.rel} has no price for {model!r}")
        result = {"file": plan.rel, "diff": plan.diff}
        if plan.diff and not dry_run:
            llm_models.apply([plan])
    return result
