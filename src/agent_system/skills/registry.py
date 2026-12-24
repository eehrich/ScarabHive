"""Discovery and lookup of skills.

One layout, the Agent Skills standard (https://agentskills.io)::

    skills/
    └── my-skill/
        ├── SKILL.md        # YAML frontmatter (name, description) + markdown
        ├── references/     # optional: docs loaded on demand
        ├── scripts/        # optional: executable code
        └── assets/         # optional: templates, data

The body is used as it is written: Jinja renders unknown variables as empty and would delete every literal
``{{ ... }}`` of a skill that comes from elsewhere. A prompt of our own is put together with ``{% include %}``
in the prompt templates.
"""
from __future__ import annotations

import glob
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from agent_system.utils import yaml_io
from agent_system.utils.params import as_bool

logger = logging.getLogger(__name__)

#: The roots scanned where the config names none, relative to the working directory. The first definition of a name
#: counts, so our own ``skills`` win over ``.claude/skills``, where other tools put the skills of a project.
#: A skill that is found is in no prompt yet: an agent's config names it under ``always`` or ``on_demand``.
DEFAULT_SKILL_DIRS: tuple[str, ...] = ("skills", ".claude/skills")

#: Roots to scan instead of these, separated by os.pathsep ("skills:/opt/team-skills")
SKILL_DIRS_ENV = "AGENT_SKILL_DIRS"


def default_skill_dirs() -> tuple[str, ...]:
    """Roots to scan: ``$AGENT_SKILL_DIRS`` if set, else :data:`DEFAULT_SKILL_DIRS`."""
    raw = os.environ.get(SKILL_DIRS_ENV, "").strip()
    if not raw:
        return DEFAULT_SKILL_DIRS
    return tuple(p for p in (part.strip() for part in raw.split(os.pathsep)) if p)

#: A manifest beside the body, which defines no skill: it is reported and left out of the listing of a skill's files
LEGACY_MANIFEST_NAME = "skill.toml"
DEFAULT_ENTRY = "SKILL.md"

#: utf-8 without the BOM some editors on Windows write: with it the file would not open with ``---``, and the skill
#: would not be found
TEXT_ENCODING = "utf-8-sig"

#: The file opens with ``---``, and the closing fence is a line of its own: a header line that only starts with dashes
#: would cut the header short
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)

#: The limits below are the standard's: lowercase letters, digits and single hyphens inside the name
_VALID_NAME_RE = re.compile(r"\A[a-z0-9]+(-[a-z0-9]+)*\Z")

MAX_NAME_LEN = 64
MAX_DESCRIPTION_LEN = 1024
MAX_COMPATIBILITY_LEN = 500


def split_frontmatter(text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """``(frontmatter, body)``; ``(None, text)`` when there is no header that parses to a mapping."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return None, text
    try:
        data = yaml_io.safe_load(match.group(1))
    except Exception:  # a broken header must not lose the body
        return None, text
    if not isinstance(data, dict):
        return None, text
    return data, text[match.end():]


@dataclass(frozen=True)
class Skill:
    """One discovered skill; the fields from ``version`` on are empty where its header does not set them."""

    name: str
    path: Path          # the skill's directory
    entry_path: Path    # its SKILL.md
    version: str = "0.0.0"
    description: str = ""
    tags: tuple[str, ...] = ()
    license: str = ""
    compatibility: str = ""
    #: hash=False: a frozen dataclass hashes its fields, and a dict has no hash
    metadata: Mapping[str, str] = field(default_factory=dict, hash=False)
    #: What the skill declares; nothing here enforces it, which discovery says in a warning
    allowed_tools: tuple[str, ...] = ()
    #: The ``arguments`` frontmatter: names for ``$name``, in argument order.
    argument_names: tuple[str, ...] = ()
    #: ``disable-model-invocation: true``: only a person starts it, with ``/name``. The model is not told of it
    #: (the skills plugin, the on_demand index); an operator's ``always`` still puts it into a prompt.
    user_only: bool = False

    @property
    def entry(self) -> str:
        """``entry_path`` as a string, as the prompt renderer wants it."""
        return str(self.entry_path)

    def body(self) -> str:
        """The instructions, without the header and the blank lines behind it."""
        text = self.entry_path.read_text(encoding=TEXT_ENCODING)
        _front, body = split_frontmatter(text)
        return body.lstrip("\n")

    def resolve(self, relative_path: str) -> Path:
        """Absolute path of a file of the skill, confined to its directory.

        An agent names the path, so this is the security boundary of the skill tools.

        Raises:
            ValueError: the path is absolute or leads out of the skill's directory
            FileNotFoundError: the skill has no such file
        """
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise ValueError(f"'{relative_path}' must be relative to the skill directory")

        root = self.path.resolve()
        target = (root / candidate).resolve()
        # Both sides are resolved, so a symlink that points out of the directory is refused too
        if not target.is_relative_to(root):
            raise ValueError(f"'{relative_path}' escapes skill '{self.name}'")
        if not target.is_file():
            raise FileNotFoundError(f"'{relative_path}' not found in skill '{self.name}'")
        return target

    def list_files(self) -> List[str]:
        """The skill's files as relative POSIX paths, sorted; without hidden files, bytecode and a leftover manifest."""
        root = self.path.resolve()
        out = []
        for p in root.rglob("*"):
            if not p.is_file() or p.name == LEGACY_MANIFEST_NAME:
                continue
            try:
                rel = p.resolve().relative_to(root)
            except ValueError:  # pragma: no cover - symlink escaping the bundle
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            out.append(rel.as_posix())
        # The strings, not the Path objects: those sort without case on Windows only
        return sorted(out)


def _clean_name(raw: str, skill_dir: Path) -> str:
    """The name of a skill: what its header says, or the directory's name where that is missing or breaks the rules.

    A violation of the standard is logged, not refused: the aim is to load a skill from elsewhere, not to grade it.
    """
    candidate = (raw or "").strip()
    if not candidate:
        return skill_dir.name
    if len(candidate) > MAX_NAME_LEN or not _VALID_NAME_RE.match(candidate):
        logger.warning(
            "Skill at %s: name %r violates the Agent Skills naming rules "
            "(1-%d chars, lowercase a-z/0-9 and single hyphens) - using the "
            "directory name %r instead",
            skill_dir, candidate, MAX_NAME_LEN, skill_dir.name,
        )
        return skill_dir.name
    if candidate != skill_dir.name:
        logger.warning(
            "Skill at %s: name %r does not match the directory name - the spec "
            "requires them to be equal; using %r",
            skill_dir, candidate, candidate,
        )
    return candidate


def _first_paragraph(body: str) -> str:
    """First prose paragraph of a body, for a skill without a description: before an agent opens a skill, that line is
    all it sees of it.
    """
    for block in body.split("\n\n"):
        text = " ".join(
            line.strip() for line in block.strip().splitlines()
            if line.strip() and not line.lstrip().startswith(("#", "---", "```"))
        ).strip()
        if text:
            return text[:MAX_DESCRIPTION_LEN]
    return ""


def _truncate(value: str, limit: int, field_name: str, skill_dir: Path) -> str:
    text = (value or "").strip()
    if len(text) > limit:
        logger.warning("Skill at %s: %s exceeds %d characters - truncating",
                       skill_dir, field_name, limit)
        return text[:limit]
    return text


def _parse_frontmatter(skill_dir: Path) -> Optional[Skill]:
    """The skill a directory holds, or None if it has no readable SKILL.md with a header."""
    entry_path = skill_dir / DEFAULT_ENTRY
    if not entry_path.is_file():
        return None
    try:
        text = entry_path.read_text(encoding=TEXT_ENCODING)
    except Exception as e:  # one unreadable file must not stop the start
        logger.warning("Skipping skill at %s: unreadable %s (%s)",
                       skill_dir, DEFAULT_ENTRY, e)
        return None

    front, body = split_frontmatter(text)
    if front is None:
        if text.startswith("---"):
            why = "YAML does not parse to a mapping" if _FRONTMATTER_RE.match(text) else "closing fence is no line of just ---"
            logger.warning("Skipping skill at %s: %s has a frontmatter fence but its %s - fix the header to make it "
                           "discoverable", skill_dir, DEFAULT_ENTRY, why)
        return None

    name = _clean_name(str(front.get("name") or ""), skill_dir)
    description = _truncate(str(front.get("description") or ""),
                            MAX_DESCRIPTION_LEN, "description", skill_dir)
    if not description:
        description = _first_paragraph(body)
        logger.debug("Skill '%s': no description field, using the first paragraph", name)

    # The standard knows no version and no tags; a skill may have them here as well as at the top level
    raw_meta = front.get("metadata")
    meta: Dict[str, str] = {}
    if isinstance(raw_meta, dict):
        meta = {str(k): str(v) for k, v in raw_meta.items()}

    raw_tools = front.get("allowed-tools") or front.get("allowed_tools") or ""
    if isinstance(raw_tools, (list, tuple)):
        tools = tuple(str(t) for t in raw_tools if str(t).strip())
    else:
        tools = tuple(str(raw_tools).split())
    if tools:
        # A restriction that nobody applies must not pass unnoticed
        logger.warning(
            "Skill at %s declares allowed-tools %s - this system does not gate "
            "tools per skill; the agent's own tool config applies unchanged",
            skill_dir, " ".join(tools),
        )

    try:
        user_only = as_bool(front.get("disable-model-invocation"), name="disable-model-invocation", strict=True)
    except ValueError as error:
        logger.warning("Skill at %s: %s - the model may open it", skill_dir, error)
        user_only = False

    # Words separated by blanks, or a YAML list
    raw_args = front.get("arguments") or ()
    if isinstance(raw_args, str):
        raw_args = raw_args.split()
    argument_names = (tuple(str(a).strip() for a in raw_args if str(a).strip())
                      if isinstance(raw_args, (list, tuple)) else ())

    raw_tags = front.get("tags") or meta.get("tags") or ()
    if isinstance(raw_tags, str):
        raw_tags = [t.strip() for t in raw_tags.split(",") if t.strip()]

    return Skill(
        name=name,
        path=skill_dir,
        entry_path=entry_path,
        version=str(front.get("version") or meta.get("version") or "0.0.0"),
        description=description,
        tags=tuple(str(t) for t in raw_tags) if isinstance(raw_tags, (list, tuple)) else (),
        license=str(front.get("license") or "").strip(),
        compatibility=_truncate(str(front.get("compatibility") or ""),
                                MAX_COMPATIBILITY_LEN, "compatibility", skill_dir),
        metadata=meta,
        allowed_tools=tools,
        argument_names=argument_names,
        user_only=user_only,
    )


def _expand_roots(skill_dirs: Sequence[str]) -> List[Path]:
    """The directories that *skill_dirs* names, in order and each once: a root scanned twice (``skills`` and
    ``skills/**/`` overlap) would report every skill in it as a duplicate.

    Glob patterns work, ``**`` included: ``skills/*/`` finds skills grouped as ``skills/<group>/<skill>/SKILL.md``.
    """
    roots: List[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        if not path.is_dir():
            return
        try:
            key = path.resolve()
        except OSError:  # pragma: no cover - unresolvable path
            key = path
        if key not in seen:
            seen.add(key)
            roots.append(path)

    for raw in skill_dirs:
        if any(ch in raw for ch in "*?["):
            matches = sorted(glob.glob(raw, recursive=True))
            if not matches:
                # Not a warning: a pattern may name folders that do not exist yet (``src/plugins*/*/skills``)
                logger.info("Skill dir pattern %r matched no directory", raw)
            for match in matches:
                _add(Path(match))
        else:
            path = Path(raw)
            if path.is_dir():
                _add(path)
            else:
                logger.warning("Skill dir %s does not exist, skipping", path)
    if skill_dirs and not roots:
        logger.warning(
            "No skill directory resolved from %r — skills stay empty",
            list(skill_dirs),
        )
    return roots


class SkillRegistry:
    """The discovered skills by name; safe to use from several threads."""

    def __init__(self) -> None:
        self._skills: Dict[str, Skill] = {}
        self._scanned_dirs: List[str] = []
        self._requested_dirs: Optional[tuple[str, ...]] = None
        self._lock = threading.Lock()

    def discover(self, skill_dirs: Sequence[str]) -> None:
        """Scan the roots (paths or glob patterns, see :func:`_expand_roots`); each directory in one may be a skill.

        What was known before is replaced, so a skill added, changed or removed since is seen. Of two skills with one
        name the first counts: the earlier root wins, as with plugin_dirs.
        """
        found: Dict[str, Skill] = {}
        scanned: List[str] = []

        for root in _expand_roots(skill_dirs):
            scanned.append(str(root))
            try:
                children = sorted(root.iterdir())
            except OSError as e:
                logger.warning("Skill dir %s cannot be listed, skipping: %s", root, e)
                continue
            for child in children:
                if not child.is_dir():
                    continue
                skill = _parse_frontmatter(child)
                if skill is None:
                    if (child / LEGACY_MANIFEST_NAME).is_file():
                        logger.warning(
                            "Skill at %s has a %s but no YAML frontmatter in %s "
                            "- the manifest layout is gone; move name/description "
                            "into the %s header to make it discoverable again",
                            child, LEGACY_MANIFEST_NAME, DEFAULT_ENTRY, DEFAULT_ENTRY,
                        )
                    continue
                if skill.name in found:
                    logger.warning(
                        "Duplicate skill '%s': keeping %s, ignoring %s",
                        skill.name, found[skill.name].path, skill.path,
                    )
                    continue
                found[skill.name] = skill

        with self._lock:
            self._skills = found
            self._scanned_dirs = scanned
            self._requested_dirs = tuple(skill_dirs)
        logger.info("Discovered %d skill(s) in %s", len(found), scanned or "(no dirs)")

    def ensure_discovered(self, skill_dirs: Sequence[str]) -> None:
        """Scan only if the last scan had other roots: every prompt render asks and must not read the disk each time."""
        with self._lock:
            unchanged = self._requested_dirs == tuple(skill_dirs)
        if not unchanged:
            self.discover(skill_dirs)

    def get(self, name: str) -> Optional[Skill]:
        with self._lock:
            return self._skills.get(name)

    def list_skills(self) -> List[Skill]:
        with self._lock:
            return sorted(self._skills.values(), key=lambda s: s.name)

    def names(self) -> List[str]:
        with self._lock:
            return sorted(self._skills)

    @property
    def scanned_dirs(self) -> List[str]:
        with self._lock:
            return list(self._scanned_dirs)


_registry: Optional[SkillRegistry] = None
_registry_lock = threading.Lock()


def get_skill_registry() -> SkillRegistry:
    """The process-wide registry as it is, empty before the first scan: which roots count is
    :func:`configured_skill_registry`'s to say."""
    global _registry
    with _registry_lock:
        if _registry is None:
            _registry = SkillRegistry()
        return _registry


def configured_skill_registry(system_config: Any, *, rescan: bool = False) -> SkillRegistry:
    """The process-wide registry, scanned with ``skills.skill_dirs`` of the config, or with default_skill_dirs() where
    that is empty.

    The disk is read only when the roots changed (every prompt render comes through here), or with ``rescan``, which
    finds the skills written since.
    """
    configured = list(getattr(getattr(system_config, "skills", None), "skill_dirs", []) or [])
    registry = get_skill_registry()
    roots = configured or list(default_skill_dirs())
    if rescan:
        registry.discover(roots)
    else:
        registry.ensure_discovered(roots)
    return registry
