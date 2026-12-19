"""Working copies: check a branch out and push it."""

from __future__ import annotations

import logging
from typing import Any

from . import gitops
from .base import ForgeBase, Repo, _short
from .http import ForgeError

logger = logging.getLogger(__name__)


class GitTools(ForgeBase):
    """Working copies: check a branch out and push it."""

    async def checkout(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            branch = params.get("branch") or ""
            base = params.get("base") or ""
            for key, value in (("branch", branch), ("base", base)):
                if value and (not isinstance(value, str) or not gitops.valid_branch(value)):
                    raise ForgeError(f"{key} {_short(value)!r} is no valid branch name")
            info = await backend.project_info()
            env = self._git_env(repo, backend, info)
            answer = await self._locked(repo, self._checkout, repo, info, env, branch, base or info["default_branch"])
            if answer["branch"].startswith(self.branch_prefix):         # its own branches, not one it reviews
                self._bind(params, repo, "branch", answer["branch"])
            await status.end(f"{repo.name}: {'cloned, ' if answer['cloned'] else ''}on {_short(answer['branch'], 50)} "
                             + (f"at {answer['head']}" if answer["head"] else "without commits")
                             + (f", {answer['sync']}" if answer.get("sync") else ""))
            return answer

        return await self._run(params, work)

    def _checkout(self, repo: Repo, info: dict, env: dict, branch: str, base: str) -> dict:
        path = repo.path
        cloned = False
        if not path.exists() or (path.is_dir() and not any(path.iterdir())):
            gitops.clone(info["clone_url"], path, env, info["default_branch"], verify=repo.tls_verify)
            cloned = True
        elif not (path / ".git").exists():
            raise ForgeError(f"{path} exists and is no git clone -- forge never writes into it; set another path "
                             f"for repo {repo.name}")
        else:
            origin = gitops.origin_url(path)
            if not gitops.same_repo(origin, info["clone_url"]):
                raise ForgeError(f"{path} is a clone of {origin or 'no origin'}, not of {info['clone_url']} -- "
                                 f"forge leaves it alone")
            gitops.refuse_rewrites(info["clone_url"], env, path, verify=repo.tls_verify)
            gitops.fetch(path, info["clone_url"], env)
            unborn = gitops.current_branch(path)
            if unborn and not gitops.has_ref(path, "HEAD") and gitops.has_ref(path, f"refs/remotes/origin/{unborn}"):
                # A clone that stopped before its first checkout: finish it (review of the fix round).
                gitops.adopt(path, unborn, env)
        answer: dict[str, Any] = {"status": "success", "repo": repo.name, "path": str(path), "cloned": cloned,
                                  "default_branch": info["default_branch"]}
        current = gitops.current_branch(path)
        if branch and branch != current:
            changed = gitops.dirty(path)
            if changed:
                raise ForgeError(f"{path} has uncommitted changes on {current or 'a detached HEAD'} "
                                 f"({len(changed)} files) -- commit or stash them before switching to {branch}")
            if gitops.has_ref(path, f"refs/heads/{branch}"):
                gitops.switch(path, branch, env=env)
            elif gitops.has_ref(path, f"refs/remotes/origin/{branch}"):
                gitops.switch(path, branch, f"refs/remotes/origin/{branch}", env)
            else:
                if not branch.startswith(self.branch_prefix):
                    raise ForgeError(f"a new branch must start with {self.branch_prefix!r} (forge pushes only "
                                     f"there), e.g. {self.branch_prefix}{branch}")
                if not gitops.has_ref(path, f"refs/remotes/origin/{base}"):
                    raise ForgeError(f"base branch {base!r} does not exist on the platform")
                gitops.switch(path, branch, f"refs/remotes/origin/{base}", env)
                answer["created"] = True
            current = branch
        answer["branch"] = current
        if current and gitops.has_ref(path, f"refs/remotes/origin/{current}") and not gitops.dirty(path):
            answer["sync"] = gitops.sync(path, f"refs/remotes/origin/{current}", env)
            if answer["sync"] == "diverged":
                answer["note"] = (f"{current} and the platform's {current} both have commits the other lacks; "
                                  f"nothing was changed -- merge or rebase origin/{current} yourself")
        if gitops.has_ref(path, "HEAD"):
            answer["head"] = gitops.rev(path, "HEAD")[:12]
        else:
            answer["head"] = None
            answer["note"] = "no commits yet on this branch (an empty project?)"
        uncommitted = gitops.dirty(path)
        if uncommitted:
            answer["uncommitted"] = len(uncommitted)
        return answer

    async def push(self, params: dict[str, Any]) -> dict[str, Any]:
        async def work(repo: Repo, backend, status):
            branch = params.get("branch")
            if not isinstance(branch, str) or not gitops.valid_branch(branch):
                raise ForgeError("branch: the local branch to push")
            remote = params.get("remote_branch") or branch
            if not isinstance(remote, str) or not gitops.valid_branch(remote):
                raise ForgeError(f"remote_branch {_short(remote)!r} is no valid branch name")
            if not remote.startswith(self.branch_prefix):
                raise ForgeError(f"forge pushes only to branches under {self.branch_prefix!r}: pass "
                                 f"remote_branch={self.branch_prefix}{remote.split('/')[-1]} or similar")
            info = await backend.project_info()
            if remote == info["default_branch"]:
                raise ForgeError("never to the default branch: open a merge/pull request instead")
            if not (repo.path / ".git").exists():
                raise ForgeError(f"no clone at {repo.path} -- run checkout first")
            env = self._git_env(repo, backend, info)

            def run() -> tuple[str, list[str]]:
                if not gitops.same_repo(gitops.origin_url(repo.path), info["clone_url"]):
                    raise ForgeError(f"{repo.path} is no clone of {info['clone_url']}")
                if not gitops.has_ref(repo.path, f"refs/heads/{branch}"):
                    raise ForgeError(f"no local branch {branch} in {repo.path}")
                gitops.refuse_rewrites(info["clone_url"], env, repo.path, verify=repo.tls_verify)
                gitops.push(repo.path, info["clone_url"], branch, remote, env)
                uncommitted = gitops.dirty(repo.path) if gitops.current_branch(repo.path) == branch else []
                return gitops.rev(repo.path, f"refs/heads/{branch}"), uncommitted

            sha, uncommitted = await self._locked(repo, run)
            answer: dict[str, Any] = {"status": "success", "remote_branch": remote, "head": sha[:12]}
            if uncommitted:
                answer["note"] = f"{len(uncommitted)} files with uncommitted changes were not pushed"
            try:
                open_prs = await backend.prs(state="open", mine=False, source_branch=remote, limit=1)
            except ForgeError as exc:
                # The push stands; only the look for its request failed.
                answer["pr_lookup"] = f"pushed, but the open request of the branch could not be read: {exc}"
            else:
                if open_prs:
                    answer["pr"] = {k: open_prs[0][k] for k in ("number", "url", "draft")}
                else:
                    answer["next"] = f"pr create with source_branch={remote}"
            await status.end(f"{repo.name}: pushed {_short(branch, 40)} -> {_short(remote, 50)} at {sha[:8]}")
            return answer

        return await self._run(params, work)

    # ── issues ────────────────────────────────────────────────────────────
