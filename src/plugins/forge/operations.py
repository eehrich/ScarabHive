"""The four tools (repo, issue, pr, ci) and their dispatch, plus the repo overview."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from .base import OPERATIONS, ForgeBase, _NoStatus, _short, _status_text, _utc

logger = logging.getLogger(__name__)


class ForgeOperations(ForgeBase):
    """The four tools (repo, issue, pr, ci) and their dispatch, plus the repo overview."""

    async def repo(self, params: dict[str, Any]) -> dict[str, Any]:
        return await self._operation("repo", params)

    async def issue(self, params: dict[str, Any]) -> dict[str, Any]:
        return await self._operation("issue", params)

    async def pr(self, params: dict[str, Any]) -> dict[str, Any]:
        return await self._operation("pr", params)

    async def ci(self, params: dict[str, Any]) -> dict[str, Any]:
        return await self._operation("ci", params)

    async def _operation(self, tool: str, params: dict[str, Any]) -> dict[str, Any]:
        operation = params.get("operation")
        method = OPERATIONS[tool].get(operation) if isinstance(operation, str) else None  # a list is unhashable
        if method is None:
            message = f"operation must be one of: {', '.join(OPERATIONS[tool])}"
            await (params.get("_status") or _NoStatus()).error(message)
            return {"status": "error", "error": message}
        return await getattr(self, method)(params)

    def _overview(self, user_id: Optional[str] = None) -> dict[str, Any]:
        """The repositories (and why one is left out), the policy, and what the
        webhook did -- for ``user_id``'s sessions, or everyone's with None (the
        panel, admins only). Shared by the ``repo status`` operation and the
        panel. Flat lists of flat records with readable UTC times: /forge
        prints them as rows (plugin_commands.format_command_result)."""
        answer: dict[str, Any] = {
            "repos": [{"name": r.name, "provider": r.provider, "host": r.host, "project": r.project,
                       "allow_merge": r.allow_merge, "require_ci": r.require_ci, "tls_verify": r.tls_verify}
                      for r in sorted(self.repos.values(), key=lambda r: r.name)],
            "left_out": [{"repo": name, "why": why} for name, why in sorted(self.left_out.items())],
            "branch_prefix": self.branch_prefix, "merge_method": self.merge_method}
        hook = self.webhook
        if hook is None:
            answer["webhook"] = None
            return answer
        try:
            seen = self.events.overview(user_id)
        except Exception:  # noqa: BLE001 - the store is a view here; the status still answers
            logger.exception("forge %s: reading the webhook store failed", self.name)
            seen = {"work": [], "outcomes": [], "last_hour": {"new": 0, "wake": 0},
                    "error": f"the webhook store {self.events.path} could not be read -- see the log"}
        answer["webhook"] = {"route": bool(self.webhook_secrets()), "user": hook.user, "agent": hook.agent,
                             "merge": hook.merge, "max_new_per_hour": hook.max_new_per_hour,
                             "max_wakes_per_hour": hook.max_wakes_per_hour, "last_hour": seen["last_hour"],
                             **({"error": seen["error"]} if "error" in seen else {})}
        answer["work"] = [{"ref": self._target_ref(w["repo"], w["target"], str(w["key"])), "user_id": w["user_id"],
                           "session_id": w["session_id"], "waiting": w["waiting"], "since": _utc(w["since"])}
                          for w in seen["work"]]
        answer["outcomes"] = [{"at": _utc(o["at"]), "event": f"{o['kind']} {o['repo']} {o['ref']}",
                               "by": o["actor"], "outcome": o["outcome"], "user_id": o["user_id"],
                               "session_id": o["session_id"]} for o in seen["outcomes"]]
        return answer

    def _target_ref(self, repo_name: str, target: str, key: str) -> str:
        repo = self.repos.get(repo_name)
        if target != "branch" and repo is not None and key.isdigit():
            return self._ref(repo, "pr" if target == "mr" else "issue", int(key))
        return f"{repo_name} {key}"

    async def repo_status(self, params: dict[str, Any]) -> dict[str, Any]:
        """Open to anyone who may call the tool: it uses no token, and the
        webhook's part is the caller's own sessions only."""
        status = params.get("_status") or _NoStatus()
        refused = self._refusal(params)
        answer = await asyncio.to_thread(self._overview, str(params.get("_user_id") or ""))
        answer = {"you_may_use_it": not refused, **({"why_not": refused} if refused else {}), **answer}
        hook = answer["webhook"]
        await status.end(_short(f"{len(answer['repos'])} repos, {len(answer['left_out'])} left out, webhook "
                                + ("off" if not hook else "store unreadable" if hook.get("error")
                                   else f"on, {len(answer['work'])} bound"), 140))
        return {"status": "success", "message": _status_text(answer), **answer}

    # ── shared building blocks ────────────────────────────────────────────
