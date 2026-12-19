"""Pull requests: list, read, diff, discussions, create, update, comment, merge."""

from __future__ import annotations

import logging
import re
from typing import Any

from . import gitops
from .base import (
    _WAITING,
    CAP_BODY,
    CAP_DIFF,
    CAP_TEXT,
    MAX_EXCERPTS,
    MAX_FILES,
    ForgeBase,
    Repo,
    _bounded,
    _cap,
    _cap_comments,
    _diff_entry,
    _excerpt,
    _file_entry,
    _is_open,
    _number,
    _short,
    _untrusted,
)
from .http import ForgeError

logger = logging.getLogger(__name__)


class PullTools(ForgeBase):
    """Pull requests: list, read, diff, discussions, create, update, comment, merge."""

    async def pr_list(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            state = params.get("state") or "open"
            limit = _bounded(params.get("limit"), 20, 1, 100)
            source = params.get("source_branch") or ""
            if state not in ("open", "closed", "merged", "all") or limit is None or not isinstance(source, str):
                raise ForgeError("state: open|closed|merged|all, limit: 1-100")
            prs = await backend.prs(state=state, mine=params.get("mine") is True, source_branch=source, limit=limit)
            await status.end(f"{repo.name}: {len(prs)} {state} requests"
                             + (f": {', '.join(str(p['number']) for p in prs[:8])}" if prs else ""))
            return {"status": "success", "count": len(prs), "prs": _untrusted(prs)}

        return await self._run(params, work)

    async def _pr_state(self, backend, number: int) -> dict:
        """A request with what a merge decision needs: CI of the request (on
        GitLab its head_pipeline, the one GitLab itself checks), open threads --
        a changes request counts as one; discussions the backend could not read
        (``left_out``) count as unknown, not as none."""
        pr = await backend.pr(number)
        threads = await backend.threads(number)
        pr["open_threads"] = sum(1 for t in threads if _is_open(t))
        unread = sum(int(t.get("left_out") or 0) for t in threads)
        if unread:
            pr["unread_threads"] = unread
        ci = await backend.ci(pr=number) if pr.get("head_sha") else None
        if ci is not None and ci.get("sha") != pr["head_sha"]:
            # The newest pipeline is an older head's: the head's has not appeared (yet).
            ci = None
        pr["ci"] = {"state": ci["state"], "sha": ci["sha"], "url": ci.get("url"),
                    "failed_jobs": [{"id": j["id"], "name": j["name"]} for j in ci["jobs"]
                                    if j["state"] == "failed" and not j["allow_failure"]][:10],
                    **{k: ci[k] for k in ("pipeline_sha", "note") if ci.get(k)}} \
            if ci else {"state": "none"}
        return pr

    async def pr_get(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            number = self._need_number(params)
            pr = await self._pr_state(backend, number)
            pr.pop("_diff_refs", None)
            text = {"title": pr.pop("title"), "body": _cap(pr.pop("body"), CAP_BODY)}
            await status.end(f"{self._ref(repo, 'pr', number)} {pr['state']}{' draft' if pr['draft'] else ''}, "
                             f"CI {pr['ci']['state']}, {pr['open_threads']} open threads")
            return {"status": "success", "pr": pr, "text": _untrusted(text)}

        return await self._run(params, work)

    async def pr_diff(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            number = self._need_number(params)
            offset = _bounded(params.get("offset"), 0, 0, 10_000)
            wanted = params.get("file") or ""
            if offset is None or not isinstance(wanted, str):
                raise ForgeError("offset: a file index from next_offset, file: a path from the list")
            files = await backend.pr_files(number, limit=3000)
            if wanted:
                match = [f for f in files if f["path"] == wanted or f.get("old_path") == wanted]
                if not match:
                    raise ForgeError(f"{wanted} is not among the {len(files)} changed files")
                diffs = [_diff_entry(match[0])]
                next_offset = None
            else:
                diffs, size, next_offset = [], 0, None
                for i, f in enumerate(files[offset:], start=offset):
                    if diffs and size + len(f["diff"]) > CAP_DIFF:
                        next_offset = i
                        break
                    diffs.append(_diff_entry(f))
                    size += len(f["diff"])
            answer: dict[str, Any] = {"status": "success", "files_total": len(files), "diffs": _untrusted(diffs),
                                      "next_offset": next_offset}
            if not wanted and offset == 0:
                # The file list only on the first page, and bounded: a request
                # touching thousands of files would fill the context with names.
                answer["files"] = [_file_entry(i, f) for i, f in enumerate(files[:MAX_FILES])]
                if len(files) > MAX_FILES:
                    answer["note"] = f"{len(files) - MAX_FILES} more files are not listed; offset pages through all diffs"
            await status.end(f"{self._ref(repo, 'pr', number)}: {len(files)} files, {len(diffs)} diffs shown"
                             + (f", more from offset {next_offset}" if next_offset is not None else ""))
            return answer

        return await self._run(params, work)

    async def pr_discussions(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            number = self._need_number(params)
            wanted = params.get("thread_id") or ""
            if not isinstance(wanted, str):
                raise ForgeError("thread_id: an id from this list")
            threads = await backend.threads(number)
            # What the backend could not read at all comes as a marker with a count.
            unread = sum(int(t.get("left_out") or 0) for t in threads)
            threads = [t for t in threads if not t.get("left_out")]
            open_only = params.get("unresolved_only", True) is not False
            if wanted:
                shown = [t for t in threads if str(t["id"]) == wanted]
                if not shown:
                    raise ForgeError(f"no thread or comment {_short(wanted, 60)!r} on this request")
            else:
                # The default leaves out resolved threads only. A plain comment
                # can never be resolved and may hold what blocks a merge ("wait
                # for the sign-off"): it follows the open threads, newest first
                # (review of the fix round).
                shown = [t for t in threads if _is_open(t)] + sorted(
                    (t for t in threads if not _is_open(t) and not (open_only and t.get("resolved"))),
                    key=lambda t: str((t["comments"][-1] if t["comments"] else {}).get("created") or ""),
                    reverse=True)
            budget, shortened, left_out = CAP_TEXT, 0, unread
            out: list[dict] = []
            for thread in shown:
                capped = {**thread, "comments": _cap_comments(thread["comments"])}
                size = sum(len(c.get("body") or "") for c in capped["comments"])
                if out and size > budget:
                    # Past the budget an entry still says who opened it with
                    # what: a hold must not vanish for size (review of the fix round).
                    if shortened < MAX_EXCERPTS:
                        out.append(_excerpt(thread))
                        shortened += 1
                    else:
                        left_out += 1
                    continue
                budget -= size
                out.append(capped)
            open_count = sum(1 for t in threads if _is_open(t))
            await status.end(f"{self._ref(repo, 'pr', number)}: {len(threads)} threads, {open_count} open, "
                             f"{len(out)} shown" + (f", {left_out} not listed" if left_out else ""))
            answer = {"status": "success", "open": open_count, "threads": _untrusted(out)}
            notes = []
            if shortened:
                notes.append(f"{shortened} entries shortened for size -- read one in full with thread_id")
            if left_out:
                answer["left_out"] = left_out
                notes.append(f"at least {left_out} entries not listed -- a hold among them would go unseen: "
                             f"do not merge on this listing, tell the user")
            if notes:
                answer["note"] = "; ".join(notes)
            return answer

        return await self._run(params, work)

    async def pr_create(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            source = params.get("source_branch")
            if not isinstance(source, str) or not gitops.valid_branch(source):
                raise ForgeError("source_branch: the pushed branch")
            title = self._need_text(params, "title", 250)
            body = params.get("description") or ""
            target = params.get("target_branch") or ""
            closes = params.get("closes_issue")
            if not isinstance(body, str) or not isinstance(target, str):
                raise ForgeError("description and target_branch must be text")
            if len(body) > 60_000:
                raise ForgeError(f"description is {len(body)} characters; at most 60000")
            if closes not in (None, ""):
                number = _number(closes)
                if number is None:
                    raise ForgeError("closes_issue: an issue number")
                # Once only: the model often writes it itself (measured in the E2E run).
                if not re.search(rf"(?i)\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s+#{number}\b", body):
                    body = f"{body.rstrip()}\n\nCloses #{number}".lstrip()
            existing = await backend.prs(state="open", mine=False, source_branch=source, limit=1)
            if existing:
                pr = existing[0]
                self._bind_request(params, repo, pr["number"], source, closes)
                await status.end(f"{self._ref(repo, 'pr', pr['number'])} exists already for {_short(source, 60)}")
                return {"status": "success", "created": False, "pr": pr,
                        "note": "an open request for this branch exists; pr update changes it"}
            if not await backend.branch_exists(source):
                raise ForgeError(f"{source} is not on the platform -- push it first")
            target = target or (await backend.project_info())["default_branch"]
            pr = await backend.pr_create(source=source, target=target, title=title, body=body,
                                         draft=params.get("draft") is True)
            self._bind_request(params, repo, pr["number"], source, closes)
            await status.end(f"{self._ref(repo, 'pr', pr['number'])} created: {_short(source, 40)} -> {target}")
            return {"status": "success", "created": True, "pr": pr}

        return await self._run(params, work)

    def _bind_request(self, params: dict, repo: Repo, number: Any, source: str, closes: Any) -> None:
        self._bind(params, repo, "mr", str(number))
        if source.startswith(self.branch_prefix):
            self._bind(params, repo, "branch", source)
        if _number(closes) is not None:
            self._bind(params, repo, "issue", str(_number(closes)))

    async def pr_update(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            number = self._need_number(params)
            title, body, draft = params.get("title"), params.get("description"), params.get("draft")
            if (title is not None and (not isinstance(title, str) or not title.strip())) or \
                    (body is not None and not isinstance(body, str)) or (draft is not None and not isinstance(draft, bool)):
                raise ForgeError("title: text, description: text, draft: true|false")
            # The limits pr create applies; without them the platform's 422 came back instead.
            if title is not None and len(title) > 250:
                raise ForgeError(f"title is {len(title)} characters; at most 250")
            if body is not None and len(body) > 60_000:
                raise ForgeError(f"description is {len(body)} characters; at most 60000")
            if title is None and body is None and draft is None:
                raise ForgeError("nothing to change: give title, description or draft")
            pr = await backend.pr_update(number, title=title, body=body, draft=draft)
            await status.end(f"{self._ref(repo, 'pr', number)} updated: {'draft' if pr['draft'] else 'ready'}, "
                             f"{_short(pr['title'], 60)}")
            return {"status": "success", "pr": pr}

        return await self._run(params, work)

    async def pr_comment(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            number = self._need_number(params)
            thread = params.get("thread_id") or ""
            resolve = params.get("resolve")
            file, line = params.get("file") or "", params.get("line")
            body = params.get("body")
            if not isinstance(thread, str) or not isinstance(file, str) or (resolve is not None and not isinstance(resolve, bool)):
                raise ForgeError("thread_id and file are text, resolve is true|false")
            if body is not None and (not isinstance(body, str) or len(body) > 60_000):
                raise ForgeError("body: text up to 60000 characters")
            ref = self._ref(repo, "pr", number)
            self._bind(params, repo, "mr", str(number))       # a conversation it takes part in
            if thread:
                if file or line is not None:
                    raise ForgeError("a reply goes into its thread: give thread_id or file+line, not both")
                if not body and resolve is None:
                    raise ForgeError("give body (reply), resolve, or both")
                # Resolve first: it is what can be refused (not a thread), and a
                # refusal must not leave a posted reply that a retry posts again.
                if resolve is not None:
                    await backend.thread_resolve(number, thread, resolve)
                try:
                    done = await backend.thread_reply(number, thread, body) if body else {}
                except ForgeError as exc:
                    if resolve is None:
                        raise
                    raise ForgeError(f"the thread was {'resolved' if resolve else 'reopened'}, but the reply failed: "
                                     f"{exc} -- send the reply alone") from None
                what = " and ".join(w for w in ("replied" if body else "", "resolved" if resolve else
                                                "reopened" if resolve is False else "") if w)
                await status.end(f"{ref}: thread {_short(thread, 30)} {what}")
                return {"status": "success", "thread_id": thread, "comment_id": done.get("id"), "resolved": resolve}
            if resolve is not None:
                raise ForgeError("resolve needs thread_id")
            if not body or not body.strip():
                raise ForgeError("body is required")
            if file or line is not None:
                line_no = _number(line)
                if not file or line_no is None:
                    raise ForgeError("a line comment needs file and line (a line of the new version)")
                pr = await backend.pr(number)
                done = await backend.line_comment(number, path=file, line=line_no, body=body, pr=pr)
                await status.end(f"{ref}: comment on {_short(file, 60)}:{line_no}")
                answer = {"status": "success", "thread_id": done.get("thread_id"), "comment_id": done.get("comment_id")}
                if not done.get("thread_id"):
                    answer["note"] = "its thread id shows in pr discussions"
                return answer
            done = await backend.pr_comment(number, body)
            await status.end(f"{ref}: comment {done.get('id')} posted")
            return {"status": "success", "comment_id": done.get("id")}

        return await self._run(params, work)

    async def pr_merge(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            number = self._need_number(params)
            ref = self._ref(repo, "pr", number)
            if not repo.allow_merge:
                raise ForgeError(f"merging is not enabled for repo {repo.name} (allow_merge) -- leave it to a person")
            expected = params.get("sha")
            method = params.get("method") or self.merge_method
            # The framework does not enforce "required": without the head the
            # caller reviewed, whatever was pushed since would be merged.
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{7,64}", expected):
                raise ForgeError("sha is required: the head commit you reviewed (head_sha from pr get), "
                                 "at least 7 hex digits")
            if method not in ("merge", "squash", "rebase"):
                raise ForgeError("method: merge|squash|rebase")
            pr = await self._pr_state(backend, number)
            refusals = []
            if pr["state"] != "open":
                refusals.append(f"it is {pr['state']}")
            if pr["draft"]:
                refusals.append("it is a draft (pr update draft=false when it is ready)")
            if not str(pr["head_sha"] or "").lower().startswith(expected.lower()):
                refusals.append(f"its head is {str(pr['head_sha'])[:12]}, not the {expected[:12]} you checked")
            if pr["open_threads"]:
                refusals.append(f"{pr['open_threads']} threads are open")
            if pr.get("unread_threads"):
                # Past what the platform lists, a hold or a changes request
                # would go unseen (review of the fix round).
                refusals.append(f"at least {pr['unread_threads']} discussions could not be read -- a person merges")
            ci = pr["ci"]
            if repo.require_ci and ci["state"] != "success":
                refusals.append(f"CI on the head is {ci['state']}" + (" (ci status wait_s waits for it)"
                                                                      if ci["state"] in _WAITING else ""))
            if pr["mergeable"] is None:
                refusals.append("the platform is still checking mergeability -- ask again in a few seconds")
            elif pr["merge_blockers"]:
                refusals.append("the platform says: " + ", ".join(pr["merge_blockers"]))
            if refusals:
                raise ForgeError(f"{ref} not merged: " + "; ".join(refusals))
            # Only forge's own branches go: a long-lived source (develop -> main)
            # is someone's branch, and a squash would leave its commits nowhere.
            delete = self.delete_branch and str(pr.get("source_branch") or "").startswith(self.branch_prefix)
            done = await backend.merge(number, sha=pr["head_sha"], method=method, delete_branch=delete)
            if done["state"] != "merged":
                raise ForgeError(f"{ref}: the platform accepted the merge but reports {done['state']} -- check it")
            await status.end(f"{ref} merged ({method}) at {str(done.get('merge_commit') or '')[:8]}")
            return {"status": "success", "merged": True, "merge_commit": done.get("merge_commit"),
                    "head_sha": pr["head_sha"], "url": pr.get("url")}

        return await self._run(params, work)

    # ── CI ────────────────────────────────────────────────────────────────
