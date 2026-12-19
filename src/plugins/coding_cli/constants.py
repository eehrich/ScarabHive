"""coding_cli's limits and fixed values. Tests set some of them (DATA_ROOT, POLL_S, ...): code reads
those as ``constants.<NAME>``, so a test's value reaches every reader.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# Runs, their streams and the worktrees: DATA_ROOT (tests set a tmp dir), else
# $CODING_CLI_DATA_ROOT, else data/coding_cli. Every started instance sweeps
# its root -- adopts the runs whose owner is gone, rings their wakes -- so a
# second process on the machine (an app a test starts) needs a root of its
# own, or it takes over the operator's runs and uses up their wakes.
DATA_ROOT: Optional[Path] = None


DATA_ROOT_ENV = "CODING_CLI_DATA_ROOT"


MAX_TASK_CHARS = 20_000


#: The most max_task_chars may be. A task goes in on stdin, so no command line bounds it; the real bound is
#: the model's context window (some 3.5 characters a token in prose, so 1M characters is about 290k tokens).
#: The cap only catches a runaway task; an instance sets its own limit below it.
MAX_TASK_CHARS_CAP = 1_000_000


# A json_schema as it stands on the command line, Windows quoting included (an
# escaped quote counts up to four times): the rest of the line stays far below
# Windows' 32,767 characters.
MAX_SCHEMA_CHARS = 20_000


#: The most tokens an agy task may have, estimated as agent_system's token_utils does. agy hands its model only
#: some 60k tokens of a task and cuts the MIDDLE out of a longer one, silently -- the run answers, without what
#: stood there (measured on a server: 241 of 697 runs of one caller over 200 kB, their first model input capped near
#: 60k; the estimate puts 150-200 kB at 46-59k, agy counted the same). A longer task is refused: its caller falls
#: back. An instance may set a lower bound (max_task_tokens), never a higher one. Claude Code takes the whole task.
AGY_MAX_TASK_TOKENS = 55_000


#: Below this much available memory (the machine's, or the room under the service's own cgroup limit) no run starts: max_parallel counts one instance's runs, nothing counts their
#: sum, and a run holds about 300 MB; out of memory, the kernel would kill the API and every run with it. Refused
#: as busy, with the memory available beside it (memory_mb): a model call waits for room (llm_coding_cli) instead
#: of moving its chain on -- measured on a server, a host short of memory for a night sent every refused run to
#: the next link, a paid API.
MIN_AVAILABLE_MEMORY_MB = 3_000


CAP_RESULT = 12_000


MAX_RESULT_CHARS_CAP = 200_000


CAP_STDERR = 600


CAP_HIDDEN = 50


LAST_ACTIONS = 12


POLL_S = 1.0


# How many tasks of a room a new one may begin with (_task_blocks): a verify pass follows its run within minutes.
RECENT_TASKS = 32


# How long a CLI may stay silent after its result event (counted from its last event) before it is ended: the
# answer is on disk. agy 1.4.10-1.4.11 (2026-10-29/30): 75 of 257 new conversations did not exit after their
# result, no resumed one (0 of 227); 74 of the 75 had no title stored, against 5 of 182 that exited -- it seems
# to wait at its exit for a title that never came. The rest exited within 1.4 s (99 %), at most 12.5 s; Claude
# Code's 34 runs within 1.5 s.
RESULT_GRACE_S = 20.0


# Finalizing takes a few git calls; a claim this old belongs to a dead process.
STALE_CLAIM_S = 300


# How long a watcher that lost the claim waits for the winner's end.
CLAIM_WAIT_S = 30


# A ring lease is written right after it is created; one still unreadable this
# long after was left by a process that died in between.
STALE_LEASE_S = 10


# How often a started instance looks for runs whose owner is gone and for rings that were lost.
SWEEP_S = 30


SAVE_ATTEMPTS = 40


# A refused run never reports, and only reports and this question write quota.json: a window that reset early kept
# refusing until its old reset (measured: the file far above what the subscription reported, the reset moved). A state
# older than this is asked anew (cli_quota.probe_quota) -- by run_task when it would refuse, by the quota tool in any case
# -- at most once in that time across processes and instances (an answer moves quota.json, a question that got
# none marks quota.asked).
QUOTA_FRESH_S = 300


PROBE_TIMEOUT_S = 60


# Claude Code's --effort levels; agy takes the same (cli_agy.py, build_agy_command).
EFFORTS = ("low", "medium", "high", "xhigh", "max")


CLIS = ("claude", "antigravity")


# Run ids are made here; anything else the model passes never becomes a path.
_RUN_ID = re.compile(r"[0-9a-f]{12}")


_SESSION = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


# ScarabHive session ids name read marks.
_SESSION_KEY = re.compile(r"[A-Za-z0-9_-]{1,80}")


FINAL_STATES = ("done", "failed", "cancelled")


#: What a refusal of run_task is, for a caller that decides by it (the answer's ``code``, beside its words):
#: the run it was to resume cannot go on (start a fresh one), the instance is full or short of memory (later it
#: may start), the task is longer than the instance or its CLI takes (a shorter one may), the budget (``limit``
#: says which window and when it resets). The words beside a code stay as they are while callers written before
#: the codes still read them ("N run(s) still going").
CODE_RESUME, CODE_BUSY, CODE_TASK, CODE_LIMIT = "resume_refused", "busy", "task_too_long", "limit"


# What a grant holds beyond the run's limit: the run's end (commit, finalize) still reads nothing through it.
GRANT_SLACK_S = 300.0
