"""CI: status, a job's log, retry."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any

from . import gitops
from .base import (
    _WAITING,
    CAP_LOG,
    MAX_JOBS,
    MAX_WAIT_S,
    NONE_GRACE_S,
    ForgeBase,
    Repo,
    _bounded,
    _number,
    _short,
    _untrusted,
    clean_log,
)
from .http import ForgeError, ForgeNotFound

logger = logging.getLogger(__name__)


class CITools(ForgeBase):
    """CI: status, a job's log, retry."""

    async def ci_status(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            given = {k: params.get(k) for k in ("pr", "branch", "sha") if params.get(k) not in (None, "")}
            wait_s = _bounded(params.get("wait_s"), 0, 0, MAX_WAIT_S)
            if len(given) != 1 or wait_s is None:
                raise ForgeError("give exactly one of pr, branch, sha; wait_s: 0-600")
            kind, value = next(iter(given.items()))
            head = None
            if kind == "pr":
                number = _number(value)
                if number is None:
                    raise ForgeError("pr: a request number")
                # The request's own CI -- on GitLab its head_pipeline, which is
                # what GitLab checks -- held against its head: a pipeline of an
                # older head means the new one has not appeared yet.
                head = (await backend.pr(number))["head_sha"]
                target: dict[str, Any] = {"pr": number}
                what = self._ref(repo, "pr", number)
            elif not isinstance(value, str) or (kind == "branch" and not gitops.valid_branch(value)) or \
                    (kind == "sha" and not re.fullmatch(r"[0-9a-fA-F]{7,64}", value)):
                raise ForgeError(f"{kind} {_short(value)!r} is not valid")
            else:
                target = {"ref": value} if kind == "branch" else {"sha": value}
                what = f"{repo.name} {_short(value, 40)}"
            token = params.get("_cancellation_token")
            started = time.monotonic()
            deadline = started + wait_s
            delay = 5.0
            while True:
                ci = await backend.ci(**target)
                if ci is not None and head and ci.get("sha") != head:
                    ci = None
                state = ci["state"] if ci else "none"
                # Right after a push the pipeline does not exist yet (F-CI1):
                # "none" is waited out for a while, then taken as "no CI".
                appearing = state == "none" and time.monotonic() - started < NONE_GRACE_S
                if (state not in _WAITING and not appearing) or time.monotonic() + delay > deadline:
                    break
                if token and token.is_cancelled:
                    return {"error": "Tool 'ci' (status) was cancelled.", "cancelled": True,
                            "forced": bool(getattr(token, "is_forced", False))}
                await status.progress(f"{what}: CI {state}, waiting")
                await asyncio.sleep(delay)
                delay = min(delay * 1.5, 30.0)
            if ci is None:
                await status.end(f"{what}: no pipeline or checks" + (f" for head {head[:8]}" if head else ""))
                return {"status": "success", "state": "none", **({"sha": head} if head else {}),
                        "note": "no pipeline or check ran for it (yet) -- just pushed? ask again with wait_s"}
            jobs = sorted(ci["jobs"], key=lambda j: (j["state"] != "failed", j["state"] not in _WAITING))
            failed = [j["name"] for j in ci["jobs"] if j["state"] == "failed" and not j["allow_failure"]]
            # pipeline_sha: the commit a GitLab pipeline really ran on (a merged
            # result); note: what the platform does not show (a fork's jobs).
            answer = {"status": "success", **{k: ci[k] for k in ("id", "state", "sha", "ref", "url")},
                      **{k: ci[k] for k in ("pipeline_sha", "note") if ci.get(k)}, "jobs": jobs[:MAX_JOBS]}
            if len(jobs) > MAX_JOBS:
                answer["note"] = "; ".join(filter(None, [answer.get("note"), f"{len(jobs) - MAX_JOBS} more jobs "
                                                         f"left out (failed and running come first)"]))
            if state in _WAITING and wait_s:
                answer["still_waiting"] = f"not finished after {wait_s} s -- ask again with wait_s"
            await status.end(f"{what}: CI {state}, {len(ci['jobs'])} jobs"
                             + (f", failed: {_short(', '.join(failed), 60)}" if failed else ""))
            return answer

        return await self._run(params, work)

    async def ci_job_log(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            job_id = self._need_number(params, "job_id")
            tail = _bounded(params.get("tail_lines"), 150, 10, 2000)
            grep = params.get("grep") or ""
            if tail is None or not isinstance(grep, str):
                raise ForgeError("tail_lines: 10-2000, grep: text")
            try:
                lines = clean_log(await backend.job_log(job_id))
            except ForgeNotFound:
                raise ForgeError(f"job {job_id} has no log here -- a check of another CI system, or a wrong id "
                                 f"(ids come from ci status)") from None
            numbered = [(i + 1, line) for i, line in enumerate(lines)]
            if grep:
                needle = grep.lower()
                numbered = [(n, line) for n, line in numbered if needle in line.lower()]
            shown = numbered[-tail:]
            text = "\n".join(f"{n}: {line}" for n, line in shown)
            if len(text) > CAP_LOG:
                text = "…\n" + text[-CAP_LOG:]
            await status.end(f"{repo.name} job {job_id}: {len(lines)} lines, {len(shown)} shown"
                             + (f" matching {_short(grep, 30)!r}" if grep else ""))
            return {"status": "success", "job_id": job_id, "lines_total": len(lines),
                    "lines_matching": len(numbered) if grep else None, "log": _untrusted(text)}

        return await self._run(params, work)

    async def ci_retry(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            job_id = self._need_number(params, "job_id")
            job = await backend.retry(job_id)
            note = job.pop("note", None) or ("the retry is a new job with a new id" if job["id"] != job_id else None)
            await status.end(f"{repo.name} job {job_id} retried: {_short(job.get('name'), 40)} "
                             + (f"as job {job['id']}" if job["id"] else "as a new attempt"))
            return {"status": "success", "job": job, "note": note}

        return await self._run(params, work)
