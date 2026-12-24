"""Starting and ending the processes of an eval: agent runs, setups, checks.

Output goes to a file, never a pipe: a pipe keeps ``subprocess.run`` waiting past its timeout for as long as any
grandchild holds it -- an agent that left a sleeper behind would hang the runner. A timeout ends what the process
started too (utils/proctree).
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Union

from agent_system.utils.proctree import end_tree, popen

#: A group of its own, and no console window (on Windows a console program started from a process without a console
#: opens one per start).
GROUP = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name == "nt"
         else {"start_new_session": True})


def run_bounded(args: Union[str, List[str]], *, cwd: Path, log: Path, timeout: float,
                env: Optional[Dict[str, str]] = None, shell: bool = False,
                errors: Optional[Path] = None) -> Optional[int]:
    """Run *args* with its output in *log* (its error output too, unless *errors* names a file of its own); its
    exit code, or None when it was killed at *timeout*."""
    with (open(log, "w", encoding="utf-8", errors="replace") as out,
          open(errors or os.devnull, "w", encoding="utf-8", errors="replace") as err):
        proc = popen(args, cwd=cwd, env=env, shell=shell, stdout=out,
                     stderr=err if errors else subprocess.STDOUT, stdin=subprocess.DEVNULL, **GROUP)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            end_tree(proc)
            return None
        except BaseException:  # a Ctrl+C at the runner: it does not reach a group of its own
            end_tree(proc)
            raise


def tail(log: Path, chars: int = 2000) -> str:
    try:
        return log.read_text(encoding="utf-8", errors="replace")[-chars:]
    except OSError:
        return ""
