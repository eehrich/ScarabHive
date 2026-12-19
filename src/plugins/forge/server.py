"""forge tool server: GitLab and GitHub for the coder, one set of tools for both.

The backend a repository uses is its configuration's business, never the
model's (docs/concept.md E2). This module knows no platform: it checks the
arguments, resolves the repository, lays the policy on top and bounds what
goes back --

* pushes only to branches under ``branch_prefix``, never to the default
  branch, never forced (E6),
* merges only where ``allow_merge`` is set, only an open, non-draft request
  whose CI is green on the head it merges and that has no open thread; the
  checked head goes to the platform as ``sha`` (E4),
* text people or programs wrote -- issues, comments, diffs, logs -- comes back
  marked untrusted (E8), every result capped, one status line per call."""

from __future__ import annotations

from .operations import ForgeOperations
from .tools_ci import CITools
from .tools_git import GitTools
from .tools_issues import IssueTools
from .tools_pulls import PullTools


class ForgeServer(ForgeOperations, GitTools, IssueTools, PullTools, CITools):
    """The forge tools. Offered only when at least one repository is usable."""
