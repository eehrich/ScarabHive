"""Issues: list, read, comment, update."""

from __future__ import annotations

import logging
from typing import Any

from .base import (
    CAP_BODY,
    ForgeBase,
    Repo,
    _bounded,
    _cap,
    _cap_comments,
    _short,
    _strings,
    _untrusted,
)
from .http import ForgeError

logger = logging.getLogger(__name__)


class IssueTools(ForgeBase):
    """Issues: list, read, comment, update."""

    async def issue_list(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            state = params.get("state") or "open"
            scope = params.get("assigned") or "me"
            labels = _strings(params.get("labels"))
            limit = _bounded(params.get("limit"), 20, 1, 100)
            search = params.get("search") or ""
            if state not in ("open", "closed", "all") or scope not in ("me", "any") or labels is None \
                    or limit is None or not isinstance(search, str):
                raise ForgeError("state: open|closed|all, assigned: me|any, labels: list of strings, limit: 1-100")
            issues = await backend.issues(state=state, assigned_to_me=scope == "me", labels=labels,
                                          search=search.strip(), limit=limit)
            await status.end(f"{repo.name}: {len(issues)} {state} issues" + (" assigned to me" if scope == "me" else "")
                             + (f": #{', #'.join(str(i['number']) for i in issues[:6])}" if issues else ""))
            return {"status": "success", "count": len(issues), "issues": _untrusted(issues)}

        return await self._run(params, work)

    async def issue_get(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            number = self._need_number(params)
            comments = _bounded(params.get("comments"), 20, 0, 100)
            if comments is None:
                raise ForgeError("comments: 0-100")
            issue = await backend.issue(number, comments=comments)
            text = {"title": issue.pop("title"), "body": _cap(issue.pop("body"), CAP_BODY),
                    "comments": _cap_comments(issue.pop("comments"))}
            await status.end(f"{self._ref(repo, 'issue', number)} {issue['state']}: {_short(text['title'], 60)} "
                             f"({len(text['comments'])} comments)")
            return {"status": "success", "issue": issue, "text": _untrusted(text)}

        return await self._run(params, work)

    async def issue_comment(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            number = self._need_number(params)
            done = await backend.issue_comment(number, self._need_text(params, "body"))
            self._bind(params, repo, "issue", str(number))
            await status.end(f"{self._ref(repo, 'issue', number)}: comment {done.get('id')} posted")
            return {"status": "success", "comment_id": done.get("id")}

        return await self._run(params, work)

    async def issue_update(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            number = self._need_number(params)
            add, remove = _strings(params.get("add_labels")), _strings(params.get("remove_labels"))
            state = params.get("state") or ""
            if add is None or remove is None or state not in ("", "open", "closed"):
                raise ForgeError("add_labels/remove_labels: lists of strings, state: open|closed")
            if not (add or remove or state):
                raise ForgeError("nothing to change: give add_labels, remove_labels or state")
            issue = await backend.issue_update(number, add_labels=add, remove_labels=remove, state=state)
            await status.end(f"{self._ref(repo, 'issue', number)} {issue['state']}, labels "
                             f"{_short(', '.join(issue['labels']) or 'none', 60)}")
            return {"status": "success", "issue": {k: issue[k] for k in ("number", "state", "labels", "assignees", "url")}}

        return await self._run(params, work)

    # ── merge / pull requests ─────────────────────────────────────────────
