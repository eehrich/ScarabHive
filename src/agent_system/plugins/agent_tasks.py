"""AI tasks of a plugin panel: which work an agent may do, whether a person chose to let it, and starting it.

A plugin names its tasks -- the work an agent can take on, each with a default agent -- and keeps a person's choice
per task in its own SQLite file: ``person`` (the panel offers no agent) or ``ai`` (the panel offers to start the chosen
agent). Work only a person may do is named too (``PersonOnly``), so the panel can say so instead of staying silent.

An agent is started as the chat starts one: a run on ``/run`` in a session of its own, with the cookie or key of the
person who clicked, so every gate of /run applies. It goes on in the background, in the process that started it; the
panel follows it (``AiTaskRoutes``) and hears of it as run events (``agent_system.run_events``). The runs are kept
beside the choices; one that a restart cut off reads as ``interrupted``.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

from agent_system.auth.request_user import admin_of, user_of
from agent_system.chat_actions import last_answer, message_role, message_text, one_line, tool_call_summary, tool_calls_of
from agent_system.llm.model_tiers import START_TIERS, llm_tiers_problem, usable_tiers
from agent_system.llm.tls import httpx_verify
from agent_system.plugins.sqlite_guard import connection
from agent_system.run_events import RunReporter
from agent_system.services.user_data import register_user_data_holder
from agent_system.utils.id import short_id

logger = logging.getLogger(__name__)

MODES = ("person", "ai")
#: Request headers that carry who is asking, and the name the server answers to (auth.trusted_hosts); passed on to
#: the app's own routes, nothing else.
_IDENTITY = ("cookie", "authorization", "x-api-key", "host")
#: The runs started here, each until its end is kept and told (a bare task may be collected while it runs).
_RUNNING: set[asyncio.Task] = set()
#: The sessions a run of this process is working on now, until the run's end is kept.
_LIVE: set[str] = set()
#: The request id of each run of this process at work, by session: what a cancel names (/api/requests/{id}/cancel).
_REQUESTS: dict[str, str] = {}
#: The job of each run of this process at work, by session: cancelled itself when no job of the server knows the id.
_JOBS: dict[str, asyncio.Task] = {}
#: Who asked to cancel a run, by session, until its end is recorded.
_CANCELLED_BY: dict[str, str] = {}
#: This process, as the runs it started name it: a run of another one still marked running was cut off with it.
PROCESS = uuid.uuid4().hex
#: The runs a plugin keeps, the newest; older ones are dropped.
MAX_RUNS = 200
RUN_FIELDS = ("session_id", "task", "agent", "title", "who", "started", "ended", "state", "error", "summary",
              "process", "turns", "target", "place")
#: Bounds on ``target`` and ``place`` (flat JSON object of short texts attached to a run).
MAX_TARGET_CHARS = 100
MAX_PLACE_KEYS = 16
MAX_PLACE_KEY_CHARS = 64
MAX_PLACE_VALUE_CHARS = 200
#: The steps of a run shown at most, the newest; a step's text at most this long.
MAX_STEPS, MAX_TEXT = 200, 4000
#: How long a start waits for a run refused at once, in seconds (tests set it shorter).
START_WAIT = 3.0
#: The headings that end the answer of a run whose work a person checks: the panel shows each part on its own
#: ("what was changed", "what could go wrong", "how it was checked"), so the person can judge it without the code.
REVIEW_SECTIONS = ("### Changed", "### Could go wrong", "### Checked")


def review_note(language: str) -> str:
    """What a review task's text asks at its end: three short sections in plain words, in the panel's language."""
    tongue = "German" if language.lower().startswith("de") else "English"
    return ("\n\nWhen you are done, end your answer with exactly these three sections, in " + tongue + ", each a few "
            "short sentences a person who is not a security expert understands: '" + REVIEW_SECTIONS[0] + "' (what you "
            "recorded or changed, and where it shows), '" + REVIEW_SECTIONS[1] + "' (what could be wrong or break "
            "because of it, and how likely that is), '" + REVIEW_SECTIONS[2] + "' (how you checked it). Keep the "
            "headings in English exactly as written.")


@dataclass(frozen=True)
class AgentTask:
    id: str
    title: str
    what: str            # what the agent does, in one or two sentences
    agent: str           # the default agent
    target: str = ""     # what one run works on, e.g. "finding"; "" when it works on everything at once
    batch: bool = False  # it can also run on everything open at once (the panel offers that in its AI card)
    review: bool = False  # what the agent records waits for a person to check it: its run ends "needs you"


@dataclass(frozen=True)
class PersonOnly:
    id: str
    title: str
    why: str


def llm_profiles(request: Request) -> dict[str, Any]:
    """The LLM profiles a task's agent may run on, as the app runs now (a reload may add one): their names and the
    system's default. Empty where the app has no configuration (a test app): the panel then offers no choice."""
    try:
        live = request.app.state.context.live_config()
        profiles = live.llm_system.profiles or {}
        return {"choices": sorted(profiles, key=str.lower), "default": str(live.llm_system.default_profile or "")}
    except AttributeError:
        return {"choices": [], "default": ""}


def normalize_target(value: Any) -> str:
    """Normalize a run's target string (trimmed, bounded to MAX_TARGET_CHARS)."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"target must be a string, got {type(value).__name__}")
    return value.strip()[:MAX_TARGET_CHARS]


def normalize_place(value: Any) -> dict[str, str]:
    """Validate and normalize a run's ``place``: a flat dict of short strings (keys/values bounded).

    ``None`` or an empty mapping becomes ``{}``; keys whose value is ``None`` are omitted.
    """
    if value is None:
        return {}
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return {}
        try:
            value = json.loads(stripped)
        except ValueError as exc:
            raise ValueError(f"place is not valid JSON: {exc}") from None
    if not isinstance(value, Mapping):
        raise ValueError(f"place must be a flat JSON object of short texts, got {type(value).__name__}")
    clean: dict[str, str] = {}
    for raw_key, raw_val in value.items():
        if raw_val is None:
            continue
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError("place keys must be non-empty strings")
        if not isinstance(raw_val, str):
            raise ValueError(f"place[{raw_key!r}] must be a string, got {type(raw_val).__name__}")
        key = raw_key.strip()[:MAX_PLACE_KEY_CHARS]
        if key not in clean and len(clean) >= MAX_PLACE_KEYS:
            raise ValueError(f"place may have at most {MAX_PLACE_KEYS} keys")
        clean[key] = raw_val.strip()[:MAX_PLACE_VALUE_CHARS]
    return clean


def _encode_place(value: Any) -> str:
    return json.dumps(normalize_place(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _decode_place(raw: Any) -> dict[str, str]:
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): str(v) for k, v in parsed.items() if isinstance(k, str) and isinstance(v, str)}


class AiSettings:
    """A person's choice per task -- mode, agent and the LLM it runs on -- and the runs people started, in tables of
    the plugin's own SQLite file.

    Its owner has to keep the object for as long as the plugin runs: the removal of a deleted user's data reaches the
    runs through it, and knows it by a weak reference only (services/user_data.py).
    """

    def __init__(self, path: Path, tasks: tuple[AgentTask, ...]):
        self.path, self.tasks = path, {task.id: task for task in tasks}
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, connection(path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS ai_tasks (task TEXT PRIMARY KEY, mode TEXT NOT NULL, agent TEXT NOT NULL, "
                       "changed TEXT, changed_by TEXT)")
            # the LLM profile the agent runs on ("" = the agent's own); a table from before it has no column for it
            if "llm" not in {row[1] for row in db.execute("PRAGMA table_info(ai_tasks)")}:
                db.execute("ALTER TABLE ai_tasks ADD COLUMN llm TEXT NOT NULL DEFAULT ''")
            db.execute("CREATE TABLE IF NOT EXISTS ai_runs (session_id TEXT PRIMARY KEY, task TEXT NOT NULL, "
                       "agent TEXT NOT NULL, title TEXT NOT NULL, who TEXT NOT NULL, started TEXT NOT NULL, ended TEXT, "
                       "state TEXT NOT NULL, error TEXT NOT NULL DEFAULT '', summary TEXT NOT NULL DEFAULT '', "
                       "process TEXT NOT NULL, turns INTEGER NOT NULL DEFAULT 1, "
                       "target TEXT NOT NULL DEFAULT '', place TEXT NOT NULL DEFAULT '{}')")
            run_cols = {row[1] for row in db.execute("PRAGMA table_info(ai_runs)")}
            if "target" not in run_cols:
                db.execute("ALTER TABLE ai_runs ADD COLUMN target TEXT NOT NULL DEFAULT ''")
            if "place" not in run_cols:
                db.execute("ALTER TABLE ai_runs ADD COLUMN place TEXT NOT NULL DEFAULT '{}'")
        register_user_data_holder(f"AI runs in {path}", self)

    # ── the runs ──────────────────────────────────────────────────────────────

    def save_run(self, run: dict[str, Any]) -> None:
        """Keep a run as it stands (started, gone on, ended); the oldest beyond MAX_RUNS go."""
        encoded = {
            **run,
            "target": normalize_target(run.get("target")),
            "place": _encode_place(run.get("place")),
        }
        values = tuple(encoded.get(key) if encoded.get(key) is not None else ("" if key in ("error", "summary", "target") else None)
                       for key in RUN_FIELDS)
        with self._lock, connection(self.path) as db:
            db.execute(f"INSERT OR REPLACE INTO ai_runs ({', '.join(RUN_FIELDS)}) VALUES "
                       f"({', '.join('?' for _ in RUN_FIELDS)})", values)
            db.execute("DELETE FROM ai_runs WHERE session_id NOT IN "
                       "(SELECT session_id FROM ai_runs ORDER BY started DESC, rowid DESC LIMIT ?)", (MAX_RUNS,))

    def save_end(self, run: dict[str, Any]) -> None:
        """Keep how a run ended -- one that is gone by now (its user's data was removed) stays gone."""
        with self._lock, connection(self.path) as db:
            db.execute("UPDATE ai_runs SET ended = ?, state = ?, error = ?, summary = ? WHERE session_id = ?",
                       (run["ended"], run["state"], run["error"], run["summary"], run["session_id"]))

    def set_run_context(self, session_id: str, *, target: str | None = None,
                        place: Mapping[str, str] | None = None) -> bool:
        """Update ``target`` and/or ``place`` on an existing run (for one-time migration of older plugin data).

        Returns True when the run existed and was updated, False when no run with *session_id* exists.
        """
        sets: list[str] = []
        params: list[Any] = []
        if target is not None:
            sets.append("target = ?")
            params.append(normalize_target(target))
        if place is not None:
            sets.append("place = ?")
            params.append(_encode_place(place))
        if not sets:
            return self.run(session_id) is not None
        params.append(session_id)
        with self._lock, connection(self.path) as db:
            return db.execute(f"UPDATE ai_runs SET {', '.join(sets)} WHERE session_id = ?", tuple(params)).rowcount > 0

    def backfill_run_context(self, updates: Mapping[str, Mapping[str, Any]]) -> int:
        """Bulk-update ``target`` and/or ``place`` for existing runs in one transaction.

        *updates* maps ``session_id`` -> ``{"target": ..., "place": ...}`` (either key optional).
        Returns the number of existing rows updated.
        """
        prepared: list[tuple[str, list[str], list[Any]]] = []
        for session_id, fields in updates.items():
            if not isinstance(fields, Mapping):
                raise ValueError(f"updates[{session_id!r}] must be a mapping")
            sets: list[str] = []
            params: list[Any] = []
            if "target" in fields and fields["target"] is not None:
                sets.append("target = ?")
                params.append(normalize_target(fields["target"]))
            if "place" in fields and fields["place"] is not None:
                sets.append("place = ?")
                params.append(_encode_place(fields["place"]))
            if sets:
                prepared.append((session_id, sets, params))
        if not prepared:
            return 0
        updated = 0
        with self._lock, connection(self.path) as db:
            for session_id, sets, params in prepared:
                updated += db.execute(
                    f"UPDATE ai_runs SET {', '.join(sets)} WHERE session_id = ?",
                    (*params, session_id),
                ).rowcount
        return updated

    async def remove_user_data(self, username: str, session_ids: list[str], before: float | None = None) -> int:
        """Delete the runs a user started (including target and place), and their name from the choices they made."""
        def remove() -> int:
            until = _stamp(before) if before is not None else "~"      # after every date
            with self._lock, connection(self.path) as db:
                db.execute("UPDATE ai_tasks SET changed_by = NULL WHERE changed_by = ? COLLATE NOCASE AND changed <= ?",
                           (username, until))
                return db.execute("DELETE FROM ai_runs WHERE who = ? COLLATE NOCASE AND COALESCE(ended, started) <= ?",
                                  (username, until)).rowcount
        return await asyncio.to_thread(remove)

    @staticmethod
    def _shown(row: tuple) -> dict[str, Any]:
        run = dict(zip(RUN_FIELDS, row))
        run["target"] = str(run.get("target") or "")
        run["place"] = _decode_place(run.get("place"))
        # still marked running, but not by a run of this process: its process ended under it
        if run["state"] == "running" and (run["process"] != PROCESS or run["session_id"] not in _LIVE):
            run["state"] = "interrupted"
        return run

    def run(self, session_id: str) -> dict[str, Any] | None:
        with self._lock, connection(self.path) as db:
            row = db.execute(f"SELECT {', '.join(RUN_FIELDS)} FROM ai_runs WHERE session_id = ?", (session_id,)).fetchone()
        return self._shown(row) if row else None

    def runs(self, who: str, limit: int = 20, *, task: str | None = None, target: str | None = None,
             place: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
        """The runs ``who`` started, newest first, optionally filtered by ``task``, ``target``, and/or ``place``."""
        clauses = ["who = ?"]
        params: list[Any] = [who]
        if task is not None:
            clauses.append("task = ?")
            params.append(task)
        if target is not None:
            clauses.append("target = ?")
            params.append(normalize_target(target))
        wanted_place = normalize_place(place) if place is not None else {}
        sql = f"SELECT {', '.join(RUN_FIELDS)} FROM ai_runs WHERE {' AND '.join(clauses)} ORDER BY started DESC, rowid DESC"
        if not wanted_place:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock, connection(self.path) as db:
            rows = db.execute(sql, tuple(params)).fetchall()
        shown = [self._shown(row) for row in rows]
        if wanted_place:
            shown = [
                run for run in shown
                if all(run["place"].get(k) == v for k, v in wanted_place.items())
            ][:limit]
        return shown

    def get(self, task_id: str) -> dict[str, Any]:
        task = self.tasks[task_id]
        with self._lock, connection(self.path) as db:
            row = db.execute("SELECT mode, agent, llm, changed, changed_by FROM ai_tasks WHERE task = ?", (task_id,)).fetchone()
        mode, agent, llm, changed, changed_by = row or ("person", task.agent, "", None, None)
        return {**asdict(task), "default_agent": task.agent, "agent": agent, "mode": mode, "llm": llm or "",
                "changed": changed, "changed_by": changed_by}

    def all(self) -> list[dict[str, Any]]:
        return [self.get(task_id) for task_id in self.tasks]

    def set(self, task_id: str, mode: str | None, agent: str | None, now: str, who: str,
            llm: str | None = None) -> dict[str, Any]:
        """A task's mode, agent and LLM profile; None keeps what is set, an empty llm is the agent's own."""
        if task_id not in self.tasks:
            raise HTTPException(status_code=404, detail=f"No AI task {task_id}")
        if mode is not None and mode not in MODES:
            raise HTTPException(status_code=422, detail=f"mode must be one of {', '.join(MODES)}")
        known = self.get(task_id)
        agent = (agent or "").strip() or known["agent"]
        llm = known["llm"] if llm is None else llm.strip()
        with self._lock, connection(self.path) as db:
            db.execute("INSERT INTO ai_tasks (task, mode, agent, llm, changed, changed_by) VALUES (?, ?, ?, ?, ?, ?) "
                       "ON CONFLICT(task) DO UPDATE SET mode = excluded.mode, agent = excluded.agent, llm = excluded.llm, "
                       "changed = excluded.changed, changed_by = excluded.changed_by",
                       (task_id, mode or known["mode"], agent, llm, now, who))
        return self.get(task_id)

    def overview(self, person_only: tuple[PersonOnly, ...] = ()) -> dict[str, Any]:
        return {"tasks": self.all(), "person_only": [asdict(item) for item in person_only]}

    def ready(self, task_id: str) -> dict[str, Any]:
        """The task, refused unless a person chose to let an agent do it."""
        if task_id not in self.tasks:
            raise HTTPException(status_code=404, detail=f"No AI task {task_id}")
        setting = self.get(task_id)
        if setting["mode"] != "ai":
            raise HTTPException(status_code=409, detail=f"{setting['title']} is set to be done by a person; "
                                                        "switch it to AI in the panel first")
        return setting


def _detail(answer: httpx.Response) -> str:
    try:
        return str(answer.json().get("detail", answer.text))
    except (ValueError, AttributeError):
        return answer.text


def _outcome(run: dict[str, Any], done: asyncio.Task) -> None:
    """Record how a run ended: its answer from /run, or the exception that ended it."""
    if done.cancelled():
        run.update(state="cancelled")
    elif done.exception() is not None:
        run.update(state="failed", error=str(done.exception())[:MAX_TEXT])
    elif done.result().status_code >= 400:
        run.update(state="refused", error=_detail(done.result())[:MAX_TEXT])
    else:
        try:
            result = done.result().json()
        except ValueError:
            result = {}
        result = result if isinstance(result, dict) else {}
        errors = [str(e) for e in result.get("errors") or [] if e]
        if result.get("refused"):
            run.update(state="refused", error=(errors[0] if errors else str(result["refused"]))[:MAX_TEXT])
        elif result.get("cancelled"):
            run.update(state="cancelled")
        elif errors and not result.get("summary"):
            run.update(state="failed", error=errors[0][:MAX_TEXT])
        else:
            run.update(state="done", summary=str(result.get("summary") or "")[:MAX_TEXT])
    run["ended"] = _now()


def _stamp(at: float) -> str:
    return datetime.fromtimestamp(at, timezone.utc).isoformat(timespec="seconds")


def _now() -> str:
    return _stamp(time.time())


async def report_end(reporter: RunReporter, run: dict[str, Any], review: bool = False, check_in: str = "") -> None:
    """The run event that ends a run, from how ``_outcome`` recorded its end; a task whose work a person checks
    (``review``) ends waiting for them."""
    state = run.get("state")
    if state == "done" and review:
        await reporter.review_ready(str(run.get("summary") or ""), check_in)
    elif state == "done":
        await reporter.done(str(run.get("summary") or ""))
    elif state == "cancelled":
        await reporter.cancelled(str(run.get("cancelled_by") or ""))
    elif state == "refused":
        await reporter.failed(f"refused: {run.get('error') or 'no reason given'}")
    else:
        await reporter.failed(str(run.get("error") or "the run ended without an answer"))


async def launch(request: Request, agent: str, task: str, title: str, wait: float | None = None, *,
                 store: AiSettings | None = None, task_id: str = "", who: str = "",
                 session_id: str = "", record: dict[str, Any] | None = None, source: str = "",
                 review: bool = False, check_in: str = "", llm_profile: str = "",
                 target: str = "", place: Mapping[str, str] | None = None,
                 llm_tiers: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Start ``agent`` on ``task`` as the person who asked -- in a new session, or going on in ``session_id`` -- and
    answer the session id.

    Waits up to ``wait`` seconds: a run refused at once (no such agent, no permission, no model) is answered as that
    refusal; one still running after that goes on in the background. With a ``store`` the run is kept there as it
    starts and as it ends, for the panel to follow (``record``: the run it goes on with). Either way it says what it
    does as run events (``source``: the plugin that started it); a ``review`` task ends waiting for its person to
    check the work (``check_in``: where); ``llm_profile`` names the LLM it runs on (empty: the agent's own);
    ``target`` and ``place`` record what the run works on.
    ``llm_tiers``: the models chosen for ``worker``, ``normal`` and ``advanced``, each ``{"profile", "thinking_level"}``
    (llm/model_tiers.py, StartTiers): the agent runs on its own model_tier and what is chosen for that, a workflow's
    steps each on theirs. The session keeps them for every later run of it. ``llm_profile`` goes before them; None: the
    agent runs as in a chat, on its llm_profile.
    The run has a request id of its own, so ``cancel_run`` can
    stop it.
    A session a run of this process is still working in is refused (409): one run per session at a time.
    """
    wait = START_WAIT if wait is None else wait
    if session_id and session_id in _LIVE:
        raise HTTPException(status_code=409, detail="the agent is still at work in this session")
    session_id = session_id or short_id()
    record = {**(record or {"session_id": session_id, "task": task_id, "agent": agent, "title": title[:120],
                            "who": who, "started": _now(), "turns": 0,
                            "target": normalize_target(target), "place": normalize_place(place)}),
              "ended": None, "state": "running", "error": "", "summary": "", "process": PROCESS}
    record["turns"] = int(record.get("turns") or 0) + 1
    _LIVE.add(session_id)
    try:
        if store is not None:
            await asyncio.to_thread(store.save_run, record)
    except BaseException:   # the file is locked, or the request was cancelled: no run will end and free the session
        _LIVE.discard(session_id)
        raise
    reporter = RunReporter(session_id, agent, who=str(record.get("who") or who or "local"), title=record["title"],
                           source=source, task=str(record.get("task") or task_id))

    def cut_off(ending: threading.Thread | None) -> None:
        """The request was cancelled meanwhile: the session is free once that end is written, it would end the next
        run as well."""
        def free() -> None:
            if ending is not None:
                ending.join()
            _LIVE.discard(session_id)
        asyncio.get_running_loop().run_in_executor(None, free)

    await reporter.started_in_full(cut_off)
    reporter.keep_alive()
    headers = {name: value for name, value in request.headers.items() if name.lower() in _IDENTITY}
    if review:
        task += review_note(request.headers.get("accept-language", ""))
    request_id = f"panel-{session_id}-{record['turns']}"
    _REQUESTS[session_id] = request_id
    body = {"task": task, "session_id": session_id, "agent_name": agent, "session_title": title[:120],
            "request_id": request_id, **({"llm_profile": llm_profile} if llm_profile else {}),
            **({"start_tiers": dict(llm_tiers)} if llm_tiers is not None else {})}

    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=request.app)
        # In-process (ASGI): no TLS on the way, verify only keeps the client off a context of its own.
        async with httpx.AsyncClient(transport=transport, base_url="http://scarabhive.internal", timeout=None,  # noqa: S113 -- in-process ASGI call; an agent run takes as long as it takes
                                     verify=httpx_verify(True)) as client:
            return await client.post("/run", json=body, headers=headers)

    job = asyncio.create_task(run(), name=f"agent-task-{agent}-{session_id}")
    _JOBS[session_id] = job

    async def follow() -> None:
        """The run's end, kept before it is told: whoever hears of it reads the run at once."""
        try:
            await asyncio.wait({job})
            _outcome(record, job)
            if record["state"] in ("failed", "refused"):
                logger.warning("agent task %s in session %s %s: %s", agent, session_id, record["state"],
                               record["error"][:300])
            if store is not None:
                await asyncio.to_thread(store.save_end, record)
        except Exception:  # the list misses the end; the run events have it
            logger.exception("the end of agent task %s in session %s was not kept", agent, session_id)
        finally:
            del _JOBS[session_id], _REQUESTS[session_id]
            _LIVE.discard(session_id)
        await report_end(reporter, {**record, "cancelled_by": _CANCELLED_BY.pop(session_id, "")}, review=review,
                         check_in=check_in)

    following = asyncio.create_task(follow(), name=f"agent-task-end-{session_id}")
    _RUNNING.add(following)
    following.add_done_callback(_RUNNING.discard)
    if not (await asyncio.wait({following}, timeout=wait))[0]:
        return {"session_id": session_id, "agent": agent, "state": "running"}
    if job.cancelled():
        return {"session_id": session_id, "agent": agent, "state": "cancelled"}
    answer = job.result()
    if answer.status_code >= 400:
        raise HTTPException(status_code=answer.status_code if answer.status_code < 500 else 502,
                            detail=f"{agent} could not start: {_detail(answer)}")
    return {"session_id": session_id, "agent": agent, "state": "done"}


async def cancel_run(session_id: str, who: str) -> bool:
    """Stop the run of this process working in ``session_id``, as the app stops any run (the background job of its
    request id), else its job itself -- or the background run whose sub-session it is, through whoever started it
    (core/background_runs.py), or the turn of an agent that works there (core/turn_runs.py); False when no run of
    this process works there."""
    from agent_system.core import background_runs

    if await background_runs.cancel(session_id):
        return True
    from agent_system.services.background_job_manager import get_background_job_manager

    request_id = _REQUESTS.get(session_id)
    if request_id is None:
        # no panel's task: an agent's turn told as a run (core/turn_runs.py), stopped as the chat stops it --
        # forced after a while, as a panel's task is: a turn stuck in blocking work would never see the token
        from agent_system.core import turn_runs
        turn = turn_runs.request_of(session_id)
        return bool(turn) and bool(await get_background_job_manager().cancel_job(turn, force_timeout=5.0))
    _CANCELLED_BY[session_id] = who

    if await get_background_job_manager().cancel_job(request_id, force_timeout=5.0):
        return True
    job = _JOBS.get(session_id)
    if job is None or job.done():
        _CANCELLED_BY.pop(session_id, None)
        return False
    job.cancel()
    return True


def steps(messages: list[Any]) -> list[dict[str, str]]:
    """What a run's messages show a person: the task, the agent's words, each tool it called and what came back.
    The system prompt stays out; long texts are cut."""
    out: list[dict[str, str]] = []
    for message in messages:
        role, text = message_role(message), message_text(message).strip()
        if role in ("user", "developer") and text:
            # the first is the task the panel gave; every later one a person's answer from the panel or the chat
            asked = any(step["kind"] == "task" for step in out)
            out.append({"kind": "reply" if asked else "task", "text": text[:MAX_TEXT]})
        elif role == "assistant":
            if text:
                out.append({"kind": "text", "text": text[:MAX_TEXT]})
            for call in tool_calls_of(message):
                name, arguments = tool_call_summary(call)
                out.append({"kind": "tool", "name": name, "text": one_line(arguments, 160) if arguments else ""})
        elif role == "tool":
            name = message.get("name") if isinstance(message, dict) else getattr(message, "name", "")
            failed = '"status": "error"' in text or text.lower().startswith("error")
            out.append({"kind": "error" if failed else "result", "name": str(name or ""), "text": one_line(text, 300)})
    return out[-MAX_STEPS:]


async def read_session(request: Request, session_id: str) -> list[Any]:
    """The messages of a session as the asking person may read them -- the live ones while a run holds it; [] while
    it is not saved yet."""
    headers = {name: value for name, value in request.headers.items() if name.lower() in _IDENTITY}
    transport = httpx.ASGITransport(app=request.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://scarabhive.internal", timeout=30,
                                 verify=httpx_verify(True)) as client:
        answer = await client.get(f"/api/sessions/{session_id}", headers=headers)
    if answer.status_code == 404:
        return []
    if answer.status_code >= 400:
        raise HTTPException(status_code=answer.status_code, detail=_detail(answer))
    return list((answer.json() or {}).get("messages") or [])


class AiChange(BaseModel):
    mode: str | None = None
    agent: str | None = Field(default=None, max_length=100)
    llm: str | None = Field(default=None, max_length=100)  # an LLM profile; "" = the agent's own


class AiRun(BaseModel):
    target: str = Field(default="", max_length=100)


class AiReply(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


class AiTaskRoutes:
    """The panel routes of the AI tasks, for a web handler class whose ``server`` has ``ai()`` (its AiSettings),
    ``ai_prompt(task_id, target, agent)`` -> (session title, task text) (raises LookupError for an unknown target),
    optional ``ai_place(task_id, target)`` -> dict[str, str], optional ``ai_llm_tiers(task_id, target)`` -> the models
    of the run by tier (``launch``'s llm_tiers; None: none), ``PERSON_ONLY`` and ``now()``. The plugin's schema.yaml
    names them: GET /ai -> get_ai, POST /ai/{task} -> post_ai, POST /ai/{task}/run -> post_ai_run,
    GET /ai/runs -> get_ai_runs, GET /ai/runs/{session_id} -> get_ai_run, POST /ai/runs/{session_id}/reply ->
    post_ai_reply."""

    server: Any

    async def get_ai(self, request: Request) -> dict[str, Any]:
        overview = await asyncio.to_thread(self.server.ai().overview, self.server.PERSON_ONLY)
        return {**overview, "llms": llm_profiles(request)}

    async def post_ai(self, task: str, body: AiChange, request: Request) -> dict[str, Any]:
        """A task's mode, agent and LLM, for everyone who opens the panel: admins only -- whoever starts the task later
        runs the agent chosen here under their own rights."""
        who = await admin_of(request)
        llm = body.llm.strip() if body.llm is not None else None
        if llm and llm not in llm_profiles(request)["choices"]:
            raise HTTPException(status_code=422, detail=f"No LLM profile {llm!r}")
        return await asyncio.to_thread(self.server.ai().set, task, body.mode, body.agent, self.server.now(), who, llm)

    async def post_ai_run(self, task: str, body: AiRun, request: Request) -> dict[str, Any]:
        setting = await asyncio.to_thread(self.server.ai().ready, task)
        target = body.target.strip()
        if setting["target"] and not target and not setting["batch"]:
            raise HTTPException(status_code=422, detail=f"name the {setting['target']} to work on")
        try:
            title, text = await asyncio.to_thread(self.server.ai_prompt, task, target, setting["agent"])
            raw_place = await self._from_hook("ai_place", task, target)
            raw_tiers = await self._from_hook("ai_llm_tiers", task, target)
        except LookupError as exc:  # from any of them: the target is unknown, or gone since the prompt was made
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        try:
            place = normalize_place(raw_place)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=f"invalid ai_place result: {exc}") from None
        tiers = self._tiers(raw_tiers, request)
        return await launch(request, setting["agent"], text, title, store=self.server.ai(), task_id=task,
                            who=await user_of(request), source=str(getattr(self.server, "name", "") or ""),
                            review=bool(setting.get("review")), check_in=setting["title"],
                            llm_profile=self._llm(setting, request), target=target, place=place, llm_tiers=tiers)

    async def _from_hook(self, name: str, task: str, target: str) -> Any:
        """What the server's optional hook ``name`` says of a run, None without one; it may be a coroutine function."""
        hook = getattr(self.server, name, None)
        if inspect.iscoroutinefunction(hook):
            return await hook(task, target)
        if not callable(hook):
            return None
        answer = await asyncio.to_thread(hook, task, target)
        return await answer if inspect.isawaitable(answer) else answer

    @staticmethod
    def _tiers(asked: Any, request: Request) -> dict[str, Any] | None:
        """The tiers a plugin names for a run. A profile a reload took away is left out, as _llm does: that tier runs
        on the agent's own."""
        if asked is None:
            return None
        problem = llm_tiers_problem(asked, tiers=START_TIERS, name="ai_llm_tiers")
        if problem:
            raise HTTPException(status_code=500, detail=f"invalid ai_llm_tiers result: {problem}")
        usable = usable_tiers(asked, llm_profiles(request)["choices"], tiers=START_TIERS)
        for tier in sorted(set(asked) - set(usable)):
            logger.warning("the %s tier of an agent task names LLM profile %r, which is not configured -- the agent's "
                           "own runs", tier, asked[tier]["profile"])
        return usable

    @staticmethod
    def _llm(setting: dict[str, Any], request: Request) -> str:
        """The LLM profile chosen for a task while the app still has it: one a reload took away runs on the agent's own."""
        chosen = str(setting.get("llm") or "")
        return chosen if chosen and chosen in llm_profiles(request)["choices"] else ""

    async def _own_run(self, session_id: str, request: Request) -> dict[str, Any]:
        run = await asyncio.to_thread(self.server.ai().run, session_id)
        if run is None or run["who"] != await user_of(request):
            raise HTTPException(status_code=404, detail=f"No run {session_id}")
        return run

    async def get_ai_runs(self, request: Request) -> dict[str, Any]:
        """The runs this person started from this plugin's panel, newest first.

        Optional query parameters:
        * ``task``: exact task id
        * ``target``: exact target string
        * ``place``: JSON object of key/value pairs to match (e.g. ``{"project":"alpha"}``)
        * ``place.<key>``: individual place key/value pairs (e.g. ``place.project=alpha&place.phase=review``)
        * ``limit``: maximum runs to return (1..MAX_RUNS, default 20)
        """
        qp = request.query_params
        task_filter = qp["task"] if "task" in qp and qp["task"] else None
        target_filter = qp["target"] if "target" in qp else None
        limit = 20
        if "limit" in qp and qp["limit"].strip():
            try:
                limit = max(1, min(MAX_RUNS, int(qp["limit"])))
            except ValueError:
                raise HTTPException(status_code=422, detail="limit must be an integer") from None
        place_filter: dict[str, str] = {}
        if "place" in qp and qp["place"].strip():
            try:
                place_filter.update(normalize_place(qp["place"]))
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from None
        for key, value in qp.multi_items():
            if key.startswith("place.") and len(key) > 6:
                place_filter[key[6:]] = value
        try:
            normalized_place = normalize_place(place_filter) if place_filter else None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        return {
            "runs": await asyncio.to_thread(
                self.server.ai().runs,
                await user_of(request),
                limit,
                task=task_filter,
                target=target_filter,
                place=normalized_place,
            )
        }

    async def get_ai_run(self, session_id: str, request: Request) -> dict[str, Any]:
        """One run with what its agent said and did so far, and its answer once it is done."""
        run = await self._own_run(session_id, request)
        messages = await read_session(request, session_id)
        answer = last_answer(messages) if run["state"] != "running" else ""
        return {**run, "steps": steps(messages), "answer": (answer or run["summary"])[:MAX_TEXT * 4]}

    async def post_ai_reply(self, session_id: str, body: AiReply, request: Request) -> dict[str, Any]:
        """A person's answer to the agent: the run's session goes on with it, the same agent, as the same person --
        while the task is still one a person lets an agent do."""
        run = await self._own_run(session_id, request)
        if run["state"] == "running":
            raise HTTPException(status_code=409, detail="the agent is still at work; answer once it has stopped")
        setting = await asyncio.to_thread(self.server.ai().ready, run["task"])
        return await launch(request, run["agent"], body.text.strip(), run["title"], store=self.server.ai(),
                            session_id=session_id, record=run, source=str(getattr(self.server, "name", "") or ""),
                            review=bool(setting.get("review")), check_in=setting["title"],
                            llm_profile=self._llm(setting, request))
