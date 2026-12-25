"""Log lines are kept logging.retention_days at most (utils/log_retention.py): a file holding a line older than a
day is rotated by its own handler, rotated files last written before the retention are deleted."""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime
from logging.handlers import RotatingFileHandler

import pytest
from concurrent_log_handler import ConcurrentRotatingFileHandler

from agent_system.utils import log_retention

DAY = 86400


def line(at: float, text: str = "INFO agent started") -> str:
    return f"{datetime.fromtimestamp(at).strftime('%Y-%m-%d %H:%M:%S')},123 {text}\n"


def aged(path, days: float, now: float, content: str = "old\n"):
    path.write_text(content, encoding="utf-8")
    os.utime(path, (now - days * DAY, now - days * DAY))
    return path


@pytest.fixture(params=["concurrent", "stdlib"])
def handler(request, tmp_path):
    active = tmp_path / "api.log"
    kind = ConcurrentRotatingFileHandler if request.param == "concurrent" else RotatingFileHandler
    made = kind(str(active), maxBytes=10_000_000, backupCount=1, encoding="utf-8")
    made.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    yield made
    made.close()


def test_a_file_with_a_day_old_line_is_rotated_and_rotated_files_past_the_retention_go(handler, tmp_path):
    now = time.time()
    active = tmp_path / "api.log"
    active.write_text(line(now - 2 * DAY) + line(now - 60), encoding="utf-8")
    aged(tmp_path / "api.log.1", 3, now)
    aged(tmp_path / "api.log.2", 10, now)
    other_old = aged(tmp_path / "cli.log.4", 10, now)
    other_young = aged(tmp_path / "cli.log.1", 2, now)
    other_active = aged(tmp_path / "cli.log", 30, now, line(now - 30 * DAY))  # another process's: not rotated here

    result = log_retention.keep_logs_within(7, now=now, handlers=[handler])

    assert result == {"rotated": 1, "removed": 2}
    assert (tmp_path / "api.log.1").read_text(encoding="utf-8").startswith(line(now - 2 * DAY))
    assert (tmp_path / "api.log.2").read_text(encoding="utf-8") == "old\n"  # the three-day-old one, moved on
    assert not (tmp_path / "api.log.3").exists()                             # the ten-day-old one, gone
    assert not other_old.exists() and other_young.exists() and other_active.exists()

    handler.emit(logging.LogRecord("x", logging.INFO, __file__, 1, "after", None, None))
    handler.flush()
    assert "after" in active.read_text(encoding="utf-8")


def test_a_rotation_by_size_after_the_daily_ones_takes_no_day_out_of_the_middle(handler, tmp_path):
    """More copies than the configured count are there then, and a rollover moves only as many as that count."""
    now = time.time()
    active = tmp_path / "api.log"
    for days in (5, 4, 3, 2):
        active.write_text(line(now - days * DAY, f"day-{days}"), encoding="utf-8")
        os.utime(active, (now - days * DAY,) * 2)
        log_retention.keep_logs_within(30, now=now, handlers=[handler])
    log_retention.keep_logs_within(30, now=now, handlers=[handler])  # the next hour's round

    handler.maxBytes = 200
    for text in ("today " + "x" * 200, "later"):
        handler.emit(logging.LogRecord("x", logging.INFO, __file__, 1, text, None, None))

    days = [path.read_text(encoding="utf-8").split()[-1] for path in
            sorted(log_retention.rotated_files(active), key=lambda path: int(path.suffix[1:]))]
    assert days[1:] == ["day-2", "day-3", "day-4"], days


def test_the_first_round_of_a_process_knows_the_copies_of_the_ones_before(handler, tmp_path):
    now = time.time()
    for number in (1, 2, 3):
        aged(tmp_path / f"api.log.{number}", number, now, f"day-{number}\n")
    handler.emit(logging.LogRecord("x", logging.INFO, __file__, 1, "today", None, None))
    log_retention.keep_logs_within(30, now=now, handlers=[handler])
    handler.maxBytes = 10
    handler.emit(logging.LogRecord("x", logging.INFO, __file__, 1, "now", None, None))
    assert (tmp_path / "api.log.2").read_text(encoding="utf-8") == "day-1\n"
    assert (tmp_path / "api.log.3").read_text(encoding="utf-8") == "day-2\n", "a day from the middle was deleted"


def test_the_profiling_log_rotates_and_is_kept_as_long_as_the_others(tmp_path, monkeypatch):
    from agent_system.utils import profiling

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(profiling, "profiling_logger", logging.getLogger("test.profiling"))
    asyncio_logger = logging.getLogger("asyncio")
    before, propagated = list(asyncio_logger.handlers), asyncio_logger.propagate
    try:
        profiling.setup_profiling_logger()
        profiling.setup_profiling_logger()  # again: not a second copy of every line
        [made] = profiling.profiling_logger.handlers
        assert [one for one in asyncio_logger.handlers if one not in before] == [made]
        assert made in log_retention.rotating_handlers()
        profiling.profiling_logger.warning("GET /plugins/x/callback/the-key slow")
        text = (tmp_path / "logs" / "profiling.log").read_text(encoding="utf-8")
        assert text.count("slow") == 1 and "the-key" not in text
    finally:
        for made in list(profiling.profiling_logger.handlers):
            profiling.profiling_logger.removeHandler(made)
            asyncio_logger.removeHandler(made)
            made.close()
        asyncio_logger.propagate = propagated


def test_a_young_file_is_not_rotated_and_no_retention_touches_nothing(handler, tmp_path):
    now = time.time()
    active = tmp_path / "api.log"
    active.write_text(line(now - 3600), encoding="utf-8")
    old = aged(tmp_path / "api.log.1", 30, now)

    assert log_retention.keep_logs_within(7, now=now, handlers=[handler]) == {"rotated": 0, "removed": 1}
    assert active.read_text(encoding="utf-8") == line(now - 3600)

    kept = aged(tmp_path / "api.log.2", 30, now)
    assert log_retention.keep_logs_within(0, now=now, handlers=[handler]) == {"rotated": 0, "removed": 0}
    assert kept.exists() and not old.exists()


def test_a_line_without_a_time_in_front_is_left_alone(tmp_path):
    path = tmp_path / "x.log"
    path.write_text("Traceback (most recent call last):\n", encoding="utf-8")
    assert log_retention.first_line_time(path) is None
    assert log_retention.first_line_time(tmp_path / "missing.log") is None


def test_only_numbered_copies_count_as_rotated(tmp_path):
    for name in ("api.log.1", "api.log.2.gz", "api.log.bak", "api.log.1.txt", "api.logx.1"):
        (tmp_path / name).write_text("", encoding="utf-8")
    assert sorted(path.name for path in log_retention.rotated_files(tmp_path / "api.log")) == ["api.log.1",
                                                                                                  "api.log.2.gz"]


def test_the_shipped_configuration_keeps_logs_as_rotation_does():
    from agent_system.config.settings import load_settings
    assert load_settings().logging.retention_days == 0
