"""A process and all it started, ended together: run_bounded, end_tree, kill_tree."""
import asyncio
import contextvars
import os
import subprocess
import sys
import threading
import time
from unittest.mock import Mock

import psutil
import pytest

from agent_system import own_console, process_limits
from agent_system.utils import proctree
from agent_system.utils.proctree import ThreadCall, in_thread, run_bounded, uninterrupted

CHILD_THAT_STARTS_A_GRANDCHILD = (
    "import subprocess, sys, time\n"
    "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
    "print(g.pid, flush=True)\n"
    "time.sleep(60)\n")


def orphaning(pid_file) -> str:
    """A program that leaves a process whose own parent has ended, with its pipes, and works on."""
    parent = ("import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
              f"open({str(pid_file)!r}, 'w').write(str(p.pid))")
    return ("import subprocess, sys, time\n"
            f"subprocess.run([sys.executable, '-c', {parent!r}])\n"
            "print('left behind', flush=True)\n"
            "time.sleep(60)\n")


def gone(pid: int, wait_s: float = 5) -> bool:
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.05)
    return False


def written(file) -> int:
    deadline = time.monotonic() + 30
    while not (file.exists() and file.read_text()):
        assert time.monotonic() < deadline, "fixture: the program left no process"
        time.sleep(0.05)
    return int(file.read_text())


def test_a_timeout_kills_the_grandchild_too(tmp_path):
    out = tmp_path / "pid"
    script = CHILD_THAT_STARTS_A_GRANDCHILD.replace(
        "print(g.pid, flush=True)", f"open({str(out)!r}, 'w').write(str(g.pid))")
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_bounded([sys.executable, "-c", script], timeout=2)
    assert time.monotonic() - started < 30
    grandchild = int(out.read_text())
    assert not psutil.pid_exists(grandchild) or \
        psutil.Process(grandchild).status() == psutil.STATUS_ZOMBIE


def test_a_timeout_ends_what_has_lost_its_parent_and_keeps_the_output(tmp_path):
    """No walk over the children finds it, and it holds the pipes: the output came only once it had ended."""
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        run_bounded([sys.executable, "-c", orphaning(tmp_path / "pid")], timeout=6)
    assert gone(written(tmp_path / "pid")), "it runs on"
    assert (raised.value.stdout or "").strip() == "left behind"


def test_a_run_meant_to_outlive_the_server_is_stopped_with_what_has_lost_its_parent(tmp_path):
    """A coding run: started by popen_outliving, stopped by the pid its record names."""
    run = own_console.popen_outliving([sys.executable, "-c", orphaning(tmp_path / "pid")],
                                      stdout=subprocess.DEVNULL, **proctree.SPAWN_OPTIONS)
    left = written(tmp_path / "pid")
    proctree.kill_tree(run.pid, proctree.process_start(run.pid))
    assert gone(run.pid) and gone(left)


@pytest.mark.skipif(os.name == "nt", reason="on Windows the job dies with the process that made it")
def test_a_run_of_an_earlier_process_is_stopped_with_its_group(tmp_path):
    run = subprocess.Popen([sys.executable, "-c", orphaning(tmp_path / "pid")], stdout=subprocess.DEVNULL,
                           **proctree.SPAWN_OPTIONS)
    left = written(tmp_path / "pid")
    proctree.kill_tree(run.pid, proctree.process_start(run.pid))
    assert gone(run.pid) and gone(left)


def test_an_interrupted_wait_ends_the_program(tmp_path, monkeypatch):
    """A Ctrl+C reaches the one who waits, not a program in a session of its own."""
    started, popen = [], proctree.popen

    def interrupted(*args, **options):
        process = popen(*args, **options)
        started.append(process.pid)
        process.communicate = Mock(side_effect=KeyboardInterrupt)
        return process

    monkeypatch.setattr(proctree, "popen", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_bounded([sys.executable, "-c", "import time; time.sleep(60)"], timeout=50)
    assert started and gone(started[0])


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS enforces no memory limit")
def test_the_program_is_held_to_the_memory_limit(monkeypatch):
    limit = 512 * 1024 * 1024
    allocate = f"import time; time.sleep(1); bytearray({2 * limit}); print('allocated')"
    assert "allocated" in run_bounded([sys.executable, "-c", allocate], timeout=60).stdout, "fixture: not enough memory"
    monkeypatch.setattr(process_limits, "memory_limit_bytes", lambda: limit)
    done = run_bounded([sys.executable, "-c", allocate], timeout=60)
    assert done.returncode != 0 and "MemoryError" in done.stderr


def test_a_program_that_ended_leaves_no_entry_behind():
    """An entry holds a job handle, and its pid may be another process's one day."""
    before = set(proctree._trees)
    run_bounded([sys.executable, "-c", "pass"], timeout=30)
    assert set(proctree._trees) <= before


def test_the_tree_kill_reaps_through_the_popen():
    """psutil's wait would reap the root behind the Popen's back (POSIX): its
    returncode stayed None and the reaped-process guard no longer held."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
    proctree.end_tree(proc)
    assert proc.returncode is not None


def test_the_tree_kill_leaves_a_reaped_process_alone(monkeypatch):
    """Once reaped, the pid may belong to someone else (POSIX reuses it)."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    touched = []
    monkeypatch.setattr(psutil, "Process", lambda pid: touched.append(pid))
    monkeypatch.setattr(os, "killpg", lambda pid, sig: touched.append(pid), raising=False)
    proctree.end_tree(proc)
    assert not touched


async def test_a_cancelled_call_ends_what_its_thread_waits_for(tmp_path):
    """The thread cannot be cancelled: without an end it waits for the program until its timeout."""
    ran = []

    def work():
        try:
            run_bounded([sys.executable, "-c", orphaning(tmp_path / "pid")], timeout=50)
        except OSError as error:
            ran.append(error)
        with uninterrupted():  # its clean-up
            ran.append(run_bounded([sys.executable, "-c", "print('tidied')"], timeout=30).stdout.strip())
        run_bounded([str(tmp_path / "no-program")], timeout=30)  # not tried: it would be a FileNotFoundError

    call = ThreadCall(work)
    waiting = asyncio.ensure_future(call.result())
    left = await asyncio.to_thread(written, tmp_path / "pid")
    waiting.cancel()
    began = time.monotonic()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert time.monotonic() - began < 5 and gone(left)
    await asyncio.wait([call.future], timeout=30)
    assert isinstance(ran[0], InterruptedError) and ran[1:] == ["tidied"], ran
    assert isinstance(call.future.exception(), InterruptedError)


async def test_what_must_not_stop_half_way_outlives_the_cancelled_call(tmp_path):
    def work():
        with uninterrupted():
            run_bounded([sys.executable, "-c", f"import time; open({str(tmp_path / 'begun')!r}, 'w').write('1'); "
                         f"time.sleep(2); open({str(tmp_path / 'done')!r}, 'w')"], timeout=30)

    call = ThreadCall(work)
    waiting = asyncio.ensure_future(call.result())
    await asyncio.to_thread(written, tmp_path / "begun")
    waiting.cancel()
    await asyncio.wait([waiting])
    assert not call.future.done(), "the future says when the thread is done"
    await asyncio.wait([call.future], timeout=30)
    assert (tmp_path / "done").exists()


async def test_a_cancel_while_the_program_starts_ends_it_too(monkeypatch):
    """It is no process of the call yet when the call ends."""
    contain, starting, go_on = proctree.contain, threading.Event(), threading.Event()

    def held(process):
        contain(process)
        starting.set()
        go_on.wait(20)

    monkeypatch.setattr(proctree, "contain", held)
    call = ThreadCall(run_bounded, [sys.executable, "-c", "import time; time.sleep(60)"], timeout=50)
    await asyncio.to_thread(starting.wait, 20)
    call.end()
    go_on.set()
    await asyncio.wait([call.future], timeout=20)
    assert call.future.done() and isinstance(call.future.exception(), InterruptedError)


async def test_a_call_cancelled_before_its_thread_runs_does_nothing():
    ran, call = [], None
    pool = asyncio.get_running_loop()
    from concurrent.futures import ThreadPoolExecutor
    pool.set_default_executor(ThreadPoolExecutor(max_workers=1))
    busy = threading.Event()
    first = asyncio.ensure_future(asyncio.to_thread(busy.wait, 20))
    await asyncio.sleep(0.05)
    call = ThreadCall(ran.append, 1)
    call.end()
    busy.set()
    await asyncio.wait([first, call.future])
    assert ran == [] and isinstance(call.future.exception(), InterruptedError)


async def test_in_thread_gives_back_and_carries_over_what_to_thread_does():
    carried = contextvars.ContextVar("carried")
    carried.set("over")
    assert await in_thread(lambda *a, **kw: (carried.get(), a, kw), 1, b=2) == ("over", (1,), {"b": 2})
    with pytest.raises(ZeroDivisionError):
        await in_thread(lambda: 1 / 0)
    assert run_bounded([sys.executable, "-c", "print(1)"], timeout=30).stdout.strip() == "1"


def test_output_and_input():
    done = run_bounded([sys.executable, "-c", "import sys; print(sys.stdin.read().upper())"],
                       timeout=30, input="abc")
    assert done.returncode == 0 and done.stdout.strip() == "ABC"


def test_contain_finalizer_does_not_drop_reused_pid_tree(monkeypatch):
    import gc
    from types import SimpleNamespace

    monkeypatch.setattr(proctree, "ProcessTree", lambda pid: SimpleNamespace(pid=pid))

    class FakeProc:
        def __init__(self, pid):
            self.pid = pid

    pid = 99999991
    old = FakeProc(pid)
    proctree.contain(old)
    old_tree = proctree._trees[pid]

    new = FakeProc(pid)
    proctree.contain(new)
    new_tree = proctree._trees[pid]
    assert new_tree is not old_tree

    del old
    gc.collect()
    assert proctree._trees.get(pid) is new_tree

    del new
    gc.collect()
    assert pid not in proctree._trees


async def test_thread_call_prunes_finished_processes_promptly():
    def run_two():
        call = proctree._thread_call()
        assert call is not None
        run_bounded([sys.executable, "-c", "print(1)"], timeout=30)
        assert call._processes == [], "finished process stayed pinned in ThreadCall._processes"
        run_bounded([sys.executable, "-c", "print(2)"], timeout=30)
        assert call._processes == []
        return "ok"

    assert await in_thread(run_two) == "ok"


REPLACED_SERVER = """
import subprocess, sys
from agent_system.utils import proctree
regular = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(proctree.OUTLIVING_ENV in __import__("os").environ, proctree._is_outliving(int(sys.argv[1])))
regular.kill()
"""


def test_a_server_that_replaces_itself_still_spares_the_outliving(monkeypatch):
    """os.execv keeps the pid and the children, not the memory: the next program learns of them by its environment."""
    monkeypatch.setenv(proctree.OUTLIVING_ENV, "")  # restored afterwards
    outliving = own_console.popen_outliving([sys.executable, "-c", "import time; time.sleep(60)"],
                                            **proctree.SPAWN_OPTIONS)
    try:
        proctree.hand_on_outliving()
        done = subprocess.run([sys.executable, "-c", REPLACED_SERVER, str(outliving.pid)], capture_output=True, text=True)
        assert done.stdout.split() == ["False", "True"], done.stdout + done.stderr  # taken out, and known

        monkeypatch.setattr(proctree, "_outliving", {})
        monkeypatch.setattr(proctree, "_outliving", proctree._handed_on())
        proctree.end_remaining_children(wait_s=2.0)
        assert outliving.poll() is None
    finally:
        proctree.kill_tree(outliving.pid, proctree.process_start(outliving.pid))
        outliving.wait(timeout=5)


@pytest.mark.parametrize("left", ["", "no json", "[1]", '{"x": 1}', '{"1": null}'])
def test_an_unreadable_list_of_outliving_processes_counts_as_none(monkeypatch, left):
    monkeypatch.setenv(proctree.OUTLIVING_ENV, left)
    assert proctree._handed_on() == {}


def test_end_remaining_children_terminates_regular_children_and_spares_outliving(tmp_path):
    """Post-shutdown reaper ends lingering children and their grandchildren, while sparing outliving runs."""
    grandchild_file = tmp_path / "grandchild.pid"
    regular_script = CHILD_THAT_STARTS_A_GRANDCHILD.replace(
        "print(g.pid, flush=True)", f"open({str(grandchild_file)!r}, 'w').write(str(g.pid))"
    )
    regular = subprocess.Popen([sys.executable, "-c", regular_script])
    outliving = own_console.popen_outliving(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        **proctree.SPAWN_OPTIONS,
    )
    try:
        grandchild_pid = written(grandchild_file)
        ended = proctree.end_remaining_children(wait_s=2.0)
        assert gone(regular.pid) and gone(grandchild_pid)
        assert any(f"pid={regular.pid}" in desc for desc in ended), ended
        assert not any(f"pid={outliving.pid}" in desc for desc in ended), ended
        assert outliving.poll() is None, "outliving child must not be terminated on server shutdown"
    finally:
        proctree.kill_tree(outliving.pid, proctree.process_start(outliving.pid))
        with pytest.MonkeyPatch.context():
            try:
                regular.wait(timeout=2)
            except subprocess.TimeoutExpired:
                regular.kill()
                regular.wait(timeout=2)
        try:
            outliving.wait(timeout=5)
        except subprocess.TimeoutExpired:
            outliving.kill()
            outliving.wait(timeout=2)
