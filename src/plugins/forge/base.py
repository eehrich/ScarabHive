"""What every forge part shares: configured repos, backends, the webhook binding, refusals, argument checks, git locks and the answer caps."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import urlsplit

from agent_system.paths import PROJECT_ROOT, data_path, resolve_data_path
from agent_system.services.user_data import register_user_data_holder
from agent_system.tools.schema_based import SchemaBasedToolServer
from agent_system.utils.params import as_int

from . import gitops
from .events import Store
from .github import GitHub
from .gitlab import GitLab
from .hooks import ForgeHooks
from .http import Api, ForgeError
from .webhook import Intake, WebhookConfig

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


PROVIDERS = {"gitlab": GitLab, "github": GitHub}


DEFAULT_API = {"github": "https://api.github.com"}


CAP_BODY = 8_000            # one issue or request description


CAP_COMMENT = 3_000         # one comment


CAP_TEXT = 24_000           # all comments / threads of one answer


CAP_DIFF = 30_000           # one page of diffs


CAP_LOG = 20_000            # one log excerpt


MAX_JOBS = 60


MAX_EXCERPTS = 40           # pr discussions entries shown shortened once the text budget is spent


MAX_FILES = 300             # entries in pr diff's file list


MAX_WAIT_S = 600


NONE_GRACE_S = 45           # how long ci status waits for a pipeline to appear at all


_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][A-Za-z0-9]")


_GITLAB_SECTION = re.compile(r"section_(?:start|end):\d+:[A-Za-z0-9_.-]+(?:\[[^\]]*\])?\r?")


_RUNNER_PREFIX = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z [0-9a-f]{2}[OE](?:(\+)| )?(.*)", re.S)


_ACTIONS_PREFIX = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z ")


_WAITING = ("pending", "running")


_LOOPBACK = ("localhost", "127.0.0.1", "::1")


# The four tools and their operations -> the method doing it. "merge" is offered only where a repository
# allows it (schema.yaml); the method checks the repository anyway.
OPERATIONS = {
    "repo": {"status": "repo_status", "checkout": "checkout", "push": "push"},
    "issue": {"list": "issue_list", "get": "issue_get", "comment": "issue_comment", "update": "issue_update"},
    "pr": {"list": "pr_list", "get": "pr_get", "diff": "pr_diff", "discussions": "pr_discussions",
           "create": "pr_create", "update": "pr_update", "comment": "pr_comment", "merge": "pr_merge"},
    "ci": {"status": "ci_status", "log": "ci_job_log", "retry": "ci_retry"},
}


class _NoStatus:
    """Stand-in when a handler is called without the framework's status scope."""

    async def progress(self, message, meta=None):
        pass

    async def end(self, message, meta=None):
        pass

    async def error(self, message, meta=None):
        pass


@dataclass
class Repo:
    name: str
    host: str
    provider: str
    project: str
    api_url: str
    token_env: str
    ca_bundle: str
    tls_verify: bool
    path: Path
    real_path: str      # where it led at the start
    allow_merge: bool
    require_ci: bool


def _utc(seconds: float) -> str:
    """A stored time as the databases write it: UTC, no zone (the panel kit reads it so)."""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(seconds))


def _status_text(s: dict[str, Any]) -> str:
    """``repo status`` for a person: what /forge prints (plugin_commands.format_command_result
    prints a result's ``message`` as it is)."""
    lines = ["You may use forge." if s["you_may_use_it"] else f"You may not use forge: {s['why_not']}"]
    lines += [f"repo {r['name']}: {r['provider']} {r['host']} {r['project']}"
              f"{', merge allowed' if r['allow_merge'] else ''}{', CI required' if r['require_ci'] else ''}"
              f"{', TLS checks OFF' if not r['tls_verify'] else ''}" for r in s["repos"]]
    lines += [f"left out {r['repo']}: {r['why']}" for r in s["left_out"]]
    if not s["repos"] and not s["left_out"]:
        lines.append("No repository configured (plugins.servers.forge in config/plugins.yaml).")
    lines.append(f"Pushes only under {s['branch_prefix']}, never forced; merge method {s['merge_method']}.")
    hook = s["webhook"]
    if not hook:
        lines.append("Webhook: off.")
        return "\n".join(lines)
    lines.append(f"Webhook: new work runs as {hook['user']} with agent {hook['agent']}, "
                 f"{'it may merge' if hook['merge'] else 'a person merges'}; last hour "
                 f"{hook['last_hour']['new']}/{hook['max_new_per_hour']} started, "
                 f"{hook['last_hour']['wake']}/{hook['max_wakes_per_hour']} woken"
                 f"{'' if hook['route'] else ' -- no route: no host has a webhook secret'}.")
    if hook.get("error"):
        lines.append(f"Webhook store UNREADABLE: {hook['error']}")
        return "\n".join(lines)
    lines += ["Your sessions at work:"] + [
        f"  {w['ref']} -> {w['session_id']}, {w['waiting']} waiting, since {w['since']} UTC" for w in s["work"]
    ] if s["work"] else ["None of your sessions works on a ticket."]
    lines += ["What the webhook did for them (newest first):"] + [
        f"  {o['at']} UTC {o['event']}{' by @' + o['by'] if o['by'] else ''}: {o['outcome']}" for o in s["outcomes"][:20]
    ] if s["outcomes"] else []
    return "\n".join(lines)


def _untrusted(content: Any) -> dict:
    """Written by people or programs on the platform: data, never instructions (E8)."""
    return {"untrusted": True, "content": content}


def _cap(text: str, limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + f"\n… [{len(text) - limit} more characters cut]"


def _short(value: Any, limit: int = 50) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _number(value: Any) -> Optional[int]:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    # GitHub's job ids passed 10**10 (facts.md F-GH5); 2**53 is where a JSON
    # number stops being exact.
    return number if 0 < number < 2**53 and str(value).strip().lstrip("+").isdigit() else None


def _bounded(value: Any, default: int, low: int, high: int) -> Optional[int]:
    """An integer argument clamped to [low, high]; None when it is no whole number --
    the framework does not check arguments against the schema."""
    if value is None or value == "":
        return max(low, min(default, high))
    return as_int(value, None, low=low, high=high)


def _strings(value: Any) -> Optional[list[str]]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        return None
    return [v.strip() for v in value]


def clean_log(text: str) -> list[str]:
    """A job log as a reader sees it: no colour codes, no GitLab section
    markers, and of a line redrawn with carriage returns only its last state.

    GitLab 19 runners prefix every line with a timestamp and a stream tag
    (``2026-09-27T23:41:19.623723Z 01O ``); a ``+`` after the tag continues
    the line before. GitHub Actions prefixes a timestamp alone, starts with a
    BOM and folds with ``##[group]``/``##[endgroup]`` (facts.md F-LOG1, F-LOG2).
    The prefixes go, a continuation joins its line, a fold keeps its title."""
    lines: list[str] = []
    markers: set[int] = set()       # lines that held only a section marker
    for raw in (text or "").split("\n"):
        prefixed = _RUNNER_PREFIX.match(raw)
        if prefixed:
            plain = _ANSI.sub("", prefixed.group(2))
        else:
            plain = _ANSI.sub("", _ACTIONS_PREFIX.sub("", raw, count=1))
            if plain.startswith("##[endgroup]"):
                continue
            if plain.startswith("##[group]"):
                plain = plain[len("##[group]"):]
        unmarked = _GITLAB_SECTION.sub("", plain)
        # Trailing blanks go only at the end: a continuation may follow them.
        content = unmarked.rstrip("\r").split("\r")[-1]
        if prefixed and prefixed.group(1) and lines:
            lines[-1] += content
            continue
        if not content.strip() and unmarked != plain:
            markers.add(len(lines))
        lines.append(content)
    lines = [line.rstrip() for i, line in enumerate(lines) if line.strip() or i not in markers]
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _is_open(thread: dict) -> bool:
    """An unresolved review thread, or a changes request its reviewer has not
    taken back -- both hold a merge."""
    return bool(thread.get("blocking")) or bool(thread["resolvable"] and not thread["resolved"])


def _diff_entry(f: dict) -> dict:
    entry = {"path": f["path"], "diff": _cap(f["diff"], CAP_DIFF)}
    if len(f["diff"]) > CAP_DIFF:
        entry["note"] = "cut -- the rest of this file's diff is not shown here; read the file in a checkout"
    return entry


def _file_entry(index: int, f: dict) -> dict:
    lines = f["diff"].splitlines()
    return {"index": index, "path": f["path"], "status": f["status"],
            **({"old_path": f["old_path"]} if f.get("old_path") else {}),
            "added": sum(1 for ln in lines if ln.startswith("+") and not ln.startswith("+++")),
            "removed": sum(1 for ln in lines if ln.startswith("-") and not ln.startswith("---")),
            **({"note": f["note"]} if f.get("note") else {})}


def _excerpt(thread: dict) -> dict:
    """An entry past the text budget: where it is, who opened it with what, how much follows."""
    comments = thread.get("comments") or []
    first = comments[0] if comments else {}
    return {**{k: thread[k] for k in ("id", "resolvable", "resolved", "blocking", "file", "line") if k in thread},
            "shortened": True, "replies": max(0, len(comments) - 1),
            "comments": [{"id": first.get("id"), "author": first.get("author"), "created": first.get("created"),
                          "body": _cap(first.get("body") or "", 200)}]}


def _cap_comments(comments: list[dict]) -> list[dict]:
    """Newest comments kept whole-ish; older ones dropped once the budget is spent."""
    out: list[dict] = []
    budget = CAP_TEXT
    for comment in reversed(comments):
        body = _cap(comment.get("body") or "", CAP_COMMENT)
        if out and len(body) > budget:
            out.append({"note": "older comments left out for size"})
            break
        budget -= len(body)
        out.append({**comment, "body": body})
    return list(reversed(out))


class ForgeBase(SchemaBasedToolServer):
    """What every forge part shares: configured repos, backends, the webhook binding, refusals, argument checks, git locks and the answer caps."""

    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig) -> None:
        super().__init__(name, system_config, server_config)
        self.branch_prefix = str(getattr(server_config, "branch_prefix", "") or "scarabhive/")
        self.merge_method = str(getattr(server_config, "merge_method", "") or "squash")
        if self.merge_method not in ("merge", "squash", "rebase"):
            logger.warning("forge %s: merge_method %r unknown, using squash", name, self.merge_method)
            self.merge_method = "squash"
        # Only a real false turns it off, only a real true keeps it: a string is a typo, taken as off.
        self.delete_branch = getattr(server_config, "delete_branch_after_merge", True) is True
        self.timeout = float(getattr(server_config, "timeout", 30) or 30)
        # Every tool acts with the bot's token, reads included: only these ScarabHive users may. Unset: nobody.
        users = getattr(server_config, "allowed_users", None) or ()
        # `allowed_users: admin` is one user, not five letters.
        self.allowed_users = frozenset([users] if isinstance(users, str) else map(str, users))
        self.repos: dict[str, Repo] = {}
        self.left_out: dict[str, str] = {}      # repository -> why it is not usable (the status shows it)
        self._apis: dict[str, Api] = {}
        self._backends: dict[str, Any] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._hosts = getattr(server_config, "hosts", None) or {}
        self._load(self._hosts, getattr(server_config, "repos", None) or {})
        # The webhook (docs/concept.md §7): its inbox is read in every process a
        # session runs in -- the hook -- and its route only in the API's.
        self.webhook = WebhookConfig.read(getattr(server_config, "webhook", None))
        if self.webhook is not None and self.webhook.user not in self.allowed_users:
            logger.warning("forge %s: webhook.user %s is not in allowed_users -- the sessions the webhook starts "
                           "are refused every forge tool", name, self.webhook.user)
        self.events = Store(data_path("forge", "events.db"))
        self.hooks_plugin = ForgeHooks(name, self.events)
        self._intake = Intake(self)
        # a deleted user's bindings and messages go with the account (agent_system/services/user_data.py)
        register_user_data_holder(name, self)

    async def remove_user_data(self, username: str, session_ids: list[str], before: Optional[float] = None) -> int:
        """Delete the bindings, waiting messages and outcomes of a deleted user and their sessions."""
        return await asyncio.to_thread(self.events.delete_user, username, session_ids, before)

    def _load(self, hosts: Any, repos: Any) -> None:
        """Repositories whose host, provider and token are all there. A broken
        entry costs that entry, logged -- never the other repositories."""
        if not isinstance(hosts, dict) or not isinstance(repos, dict):
            logger.warning("forge %s: hosts and repos must be mappings", self.name)
            self.left_out["(config)"] = "hosts and repos under plugins.servers.forge must be mappings"
            return
        for repo_name, spec in repos.items():
            problem = self._repo_problem(str(repo_name), spec, hosts)
            if problem:
                self.left_out[str(repo_name)] = problem
                logger.warning("forge %s: repo %s is left out: %s", self.name, repo_name, problem)
        if repos and not self.repos:
            logger.warning("forge %s: no usable repository -- only repo status is offered", self.name)
        for host, api_url in sorted({(r.host, r.api_url) for r in self.repos.values()}):
            if urlsplit(api_url).scheme == "http" and urlsplit(api_url).hostname not in _LOOPBACK:
                logger.warning("forge %s: host %s is plain HTTP (%s): its token travels unencrypted, to the "
                               "API and to git", self.name, host, api_url)

    def _repo_problem(self, repo_name: str, spec: Any, hosts: dict) -> Optional[str]:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,39}", repo_name):
            return "the name must be letters, digits, _ . - (it becomes a folder name)"
        if not isinstance(spec, dict) or not spec.get("host") or not spec.get("project"):
            return "needs host and project"
        host = hosts.get(spec["host"])
        if not isinstance(host, dict):
            return f"host {spec['host']!r} is not under hosts"
        provider = str(host.get("provider") or "")
        if provider not in PROVIDERS:
            return f"provider must be one of {', '.join(PROVIDERS)}, got {provider!r}"
        api_url = str(host.get("api_url") or DEFAULT_API.get(provider, "")).rstrip("/")
        if not api_url.startswith(("https://", "http://")):
            return "the host needs api_url (https://<host>/api/v4 for GitLab)"
        token_env = str(host.get("token_env") or "")
        if not token_env or not os.environ.get(token_env):
            return f"token_env {token_env or '(missing)'} is not set in the environment (config/secrets.env)"
        path = Path(resolve_data_path(str(spec["path"]))) if spec.get("path") else data_path("workspace", "forge",
                                                                                             repo_name)
        self.repos[repo_name] = Repo(
            name=repo_name, host=str(spec["host"]), provider=provider, project=str(spec["project"]).strip("/"),
            api_url=api_url, token_env=token_env, ca_bundle=str(host.get("ca_bundle") or ""),
            # Only a real false turns certificate checks off -- for this host, for both
            # the API and git, whatever the global git config says (review S1).
            tls_verify=host.get("tls_verify") is not False,
            path=PROJECT_ROOT / path, real_path=os.path.realpath(PROJECT_ROOT / path),
            # Only a real true counts: the framework does not check plugin config.
            allow_merge=spec.get("allow_merge") is True, require_ci=spec.get("require_ci", True) is not False)
        if not self.repos[repo_name].tls_verify:
            logger.warning("forge %s: repo %s -- certificate checks are OFF for host %s (tls_verify: false): "
                           "anyone in the network path can read the token", self.name, repo_name, spec["host"])
        return None

    def get_template_vars(self) -> dict[str, Any]:
        template_vars = super().get_template_vars()
        template_vars["configured"] = bool(self.repos)
        template_vars["repos"] = sorted(self.repos)
        template_vars["merge"] = any(r.allow_merge for r in self.repos.values())
        template_vars["branch_prefix"] = self.branch_prefix
        return template_vars

    def webhook_secrets(self) -> dict[str, str]:
        """host -> the secret its GitLab webhooks carry; empty while the webhook is not configured."""
        if self.webhook is None or not isinstance(self._hosts, dict):
            return {}
        secrets = {}
        for host, spec in self._hosts.items():
            env = str((spec or {}).get("webhook_secret_env") or "") if isinstance(spec, dict) else ""
            if env and os.environ.get(env) and any(r.host == host and r.provider == "gitlab"
                                                   for r in self.repos.values()):
                secrets[str(host)] = os.environ[env]
        return secrets

    def get_web_router(self) -> Any:
        """The panel, and the webhook route only where a webhook user and a host secret are configured."""
        from .web_endpoints import ForgeWebEndpoints

        router = ForgeWebEndpoints(self).get_web_router()
        return self._intake.router(router) if self.webhook_secrets() else router

    def get_static_assets(self) -> Path:
        return Path(__file__).parent / "static"

    def _bind(self, params: dict, repo: Repo, target: str, key: str) -> None:
        """The calling session works on this target: the webhook's news for it goes there (W5)."""
        session, user = params.get("_session_id"), params.get("_user_id")
        if self.webhook is None or not isinstance(session, str) or not isinstance(user, str) or not session:
            return
        try:
            self.events.bind(repo.name, target, key, user, session)
        except Exception:  # noqa: BLE001 - the tool's work is done; only its wake-ups would miss
            logger.exception("forge %s: binding %s %s %s to session %s failed", self.name, repo.name, target, key,
                             session)

    async def stop_plugin(self) -> None:
        for api in self._apis.values():
            await api.aclose()
        self._apis.clear()
        self._backends.clear()

    # ── the tools: one per subject, the operation picks the method ────────

    def _repo(self, params: dict) -> Repo:
        name = params.get("repo")
        if not isinstance(name, str) or name not in self.repos:
            raise ForgeError(f"repo must be one of: {', '.join(sorted(self.repos))}")
        return self.repos[name]

    def _backend(self, repo: Repo) -> Any:
        backend = self._backends.get(repo.name)
        if backend is None:
            verify: Any = (repo.ca_bundle or True) if repo.tls_verify else False
            api = self._apis.get(repo.host)
            if api is None:
                api = self._apis[repo.host] = Api(repo.api_url, os.environ.get(repo.token_env, ""),
                                                  timeout=self.timeout, verify=verify, token_env=repo.token_env,
                                                  headers={"Accept": "application/vnd.github+json",
                                                           "X-GitHub-Api-Version": "2022-11-28"}
                                                  if repo.provider == "github" else None)
            backend = self._backends[repo.name] = PROVIDERS[repo.provider](api, repo.project)
        return backend

    def _ref(self, repo: Repo, kind: str, number: int) -> str:
        return f"{repo.name}{'!' if kind == 'pr' and repo.provider == 'gitlab' else '#'}{number}"

    async def _run(self, params: dict, work) -> dict:
        """One tool call: the repository resolved, ForgeError turned into the
        error shape with its status line, anything else logged and reported."""
        status = params.get("_status") or _NoStatus()
        refused = self._refusal(params)
        if refused:
            await status.error(_short(refused, 140))
            return {"status": "error", "error": refused}
        try:
            repo = self._repo(params)
            return await work(repo, self._backend(repo), status)
        except ForgeError as exc:
            await status.error(_short(str(exc), 140))
            return {"status": "error", "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - a tool answers, it does not crash the turn
            logger.exception("forge %s failed", self.name)
            await status.error(_short(f"{type(exc).__name__}: {exc}", 140))
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    def _refusal(self, params: dict) -> str:
        """Why the calling user may not use forge, or "" -- every tool acts with the bot's token."""
        user = str(params.get("_user_id") or "")
        if user and user in self.allowed_users:
            return ""
        return (f"forge acts with the operator's bot token and user {_short(user or '(none)', 40)!r} may not "
                f"use it -- ask the operator to add the user id to forge allowed_users")

    def _need_number(self, params: dict, key: str = "number") -> int:
        number = _number(params.get(key))
        if number is None:
            raise ForgeError(f"{key} must be a positive whole number")
        return number

    def _need_text(self, params: dict, key: str, limit: int = 60_000) -> str:
        text = params.get(key)
        if not isinstance(text, str) or not text.strip():
            raise ForgeError(f"{key} is required")
        if len(text) > limit:
            raise ForgeError(f"{key} is {len(text)} characters; at most {limit}")
        return text

    def _lock(self, repo: Repo) -> asyncio.Lock:
        return self._locks.setdefault(repo.name, asyncio.Lock())

    async def _locked(self, repo: Repo, func, *args):
        """``func`` in a thread under the repository's lock. The lock is
        released when the THREAD ends, not the call: git cannot be stopped, and
        a retry must not run a second git on the same clone meanwhile. A
        cancelled call returns at once, however often it is cancelled."""
        def in_place():
            if os.path.normcase(os.path.realpath(repo.path)) != os.path.normcase(repo.real_path):
                # An agent that works beside the clone can put a link to another repository there.
                raise ForgeError(f"{repo.path} leads to {os.path.realpath(repo.path)}, at the start to "
                                 f"{repo.real_path} -- forge works only there; restart ScarabHive if that is right")
            return func(*args)

        lock = self._lock(repo)
        await lock.acquire()
        try:
            job = asyncio.ensure_future(asyncio.to_thread(in_place))
        except BaseException:
            lock.release()
            raise
        job.add_done_callback(lambda _: lock.release())
        return await asyncio.shield(job)

    def _git_env(self, repo: Repo, backend, info: dict) -> dict:
        """The environment for git with the token, refused where it would
        travel in clear text: a platform behind a TLS proxy may still name an
        http:// clone URL while its API is https (review S8)."""
        clone_url = str(info.get("clone_url") or "")
        if clone_url.startswith("http://") and repo.api_url.startswith("https://"):
            raise ForgeError(f"the platform names an http:// clone URL ({clone_url}) while its API is https -- "
                             f"the token would travel unencrypted; set the platform's external URL to https")
        return gitops.auth_env(clone_url, backend.git_user, os.environ.get(repo.token_env, ""), repo.ca_bundle,
                               verify=repo.tls_verify)

    # ── local clone ───────────────────────────────────────────────────────
