"""What runs cost, read from their journal: a run's own cost and output tokens, and its spend by state with
or without the runs it started."""

from __future__ import annotations

import sqlite3
import threading
from typing import Any, Iterable, Optional

from .journal_schema import _REWOUND_KEY, _loads


class RunSpend:
    """The cost queries of RunStore, over its connection and lock."""

    _lock: threading.RLock

    def _db(self) -> sqlite3.Connection:  # RunStore's: it opens runs.db
        raise NotImplementedError

    def run_cost(self, run_id: str) -> Optional[float]:
        """What the run's own activities cost, as its limits.max_cost counts it (RunContext.spent): ``meta.cost`` over
        every activity row -- outcomes, a fork's copied ones, an attempt a stop cut (its ``started`` row), the rows
        a resume set aside. One row per activity: an outcome takes over what its ``started`` row carried. Never the
        runs it started. None without activity rows (none ran, or retention dropped them): ``spend`` answers then."""
        with self._lock:
            count, cost = self._db().execute(
                "SELECT COUNT(*), TOTAL(json_extract(data, '$.meta.cost'))"
                " FROM journal WHERE run_id = ? AND kind = 'activity'", (run_id,)).fetchone()
        return cost if count else None

    def run_output_tokens(self, run_id: str) -> Optional[int]:
        """The same for its LLM output (``meta.tokens.completion``), as limits.max_output_tokens counts it. None
        without activity rows."""
        with self._lock:
            count, tokens = self._db().execute(
                "SELECT COUNT(*), TOTAL(json_extract(data, '$.meta.tokens.completion'))"
                " FROM journal WHERE run_id = ? AND kind = 'activity'", (run_id,)).fetchone()
        return int(tokens) if count else None

    def spend(self, run_id: str, *, children: bool = False, _seen: Optional[set[str]] = None
              ) -> Optional[dict[str, Any]]:
        """What the run's agent and decide activities cost, its submachines' included: the sum of their
        ``meta`` (backend_calls._Spend), read from the journal itself -- so a resume, which replays rows instead of
        running them, counts nothing twice, and nothing has to be kept beside it. Rows a fork copied from its
        source are the source's spend. ``children=True``: with what the runs it started from its call activities spent
        (service.start_run; their spend stays their own too) -- under the state of the calling activity; off by
        default, so a sum over a run and its children (a caller's report, a caller's cap) counts each once. A compacted run (retention) answers what it had spent. None while nothing
        reported any (mock-only, tools only)."""
        seen = (_seen or set()) | {run_id}
        sql = ("SELECT COUNT(json_extract(data, '$.meta.cost')), TOTAL(json_extract(data, '$.meta.cost')),"
               " TOTAL(json_extract(data, '$.meta.tokens.prompt')), TOTAL(json_extract(data, '$.meta.tokens.completion')),"
               " TOTAL(json_extract(data, '$.meta.tokens.cached')), MAX(json_extract(data, '$.meta.cost_is_estimate')),"
               " TOTAL(json_extract(data, '$.meta.cost_unpriced_calls'))"
               " FROM journal WHERE run_id = ? AND kind = 'activity'"
               " AND json_extract(data, '$.meta.copied_from') IS NULL")
        with self._lock:
            db = self._db()
            priced, cost, prompt, completion, cached, estimated, unpriced = db.execute(sql, (run_id,)).fetchone()
            kept = db.execute("SELECT json_extract(data, '$.spend') FROM journal WHERE run_id = ? AND kind ="
                              " 'lifecycle' AND status = 'compacted' ORDER BY seq DESC LIMIT 1", (run_id,)).fetchone()
            calls = (db.execute("SELECT id, caller_request FROM runs WHERE caller_run = ?", (run_id,)).fetchall()
                     if children else [])
        compacted = _loads(kept[0]) if kept and kept[0] else None
        own_by_state: Optional[list[dict[str, Any]]] = None
        if not priced and not unpriced and isinstance(compacted, dict):  # its journal is gone: what it kept
            tokens = compacted.get("tokens") or {}
            priced, cost, unpriced = compacted.get("activities", 0), compacted.get("cost", 0.0), \
                compacted.get("cost_unpriced_calls", 0)
            prompt, completion, cached = tokens.get("prompt", 0), tokens.get("completion", 0), tokens.get("cached", 0)
            estimated = compacted.get("cost_is_estimate")
            own_by_state = list(compacted.get("by_state") or [])
        extra = []  # each child's spend, under the activity that started it
        for child_id, request in calls:
            if child_id in seen:
                continue
            spent = self.spend(child_id, children=True, _seen=seen)
            if not spent:
                continue
            priced += spent["activities"]
            cost += spent["cost"]
            prompt += spent["tokens"]["prompt"]
            completion += spent["tokens"]["completion"]
            cached += spent["tokens"].get("cached", 0)
            unpriced += spent.get("cost_unpriced_calls", 0)
            estimated = estimated or spent.get("cost_is_estimate")
            extra.append((request, spent))
        if not priced and not unpriced:
            return None
        by_state = own_by_state if own_by_state is not None else self._spend_by_state(run_id, extra)
        return {"cost": round(cost, 6), "activities": priced,
                "tokens": {"prompt": int(prompt), "completion": int(completion), "cached": int(cached)},
                "cost_is_estimate": bool(estimated), "cost_unpriced_calls": int(unpriced),
                **({"by_state": by_state} if len(by_state) > 1 else {})}  # one state: the total says it all

    def _spend_by_state(self, run_id: str, extra: Iterable[tuple[Optional[str], dict[str, Any]]] = ()
                        ) -> list[dict[str, Any]]:
        """The spend per state, by its path through the submachines (``phase/deeper/wait``): an activity counts to
        the state it ran in -- a parallel's or a sequence's children to theirs -- and a state that runs a submachine
        holds what that machine's states cost: the cost of a phase. ``extra``: a child run's spend, counted to the
        state of the activity whose request id started it (none while that call runs: its row names the id only
        once it ended). Ordered as the paths sort, a state above its children."""
        sql = ("SELECT key, json_extract(data, '$.state'), json_extract(data, '$.meta.cost'),"
               " json_extract(data, '$.meta.tokens.prompt'), json_extract(data, '$.meta.tokens.completion'),"
               " json_extract(data, '$.meta.cost_unpriced_calls'), json_extract(data, '$.meta.cost_is_estimate')"
               " FROM journal WHERE run_id = ? AND kind = 'activity'"
               " AND json_extract(data, '$.meta.copied_from') IS NULL"
               " AND (json_extract(data, '$.meta.cost') IS NOT NULL"
               " OR json_extract(data, '$.meta.cost_unpriced_calls') IS NOT NULL)")
        with self._lock:
            db = self._db()
            rows = [(*row, 1) for row in db.execute(sql, (run_id,)).fetchall()]
            frames = dict(db.execute("SELECT prefix, path FROM frames WHERE run_id = ?", (run_id,)).fetchall())
            for request, spent in extra:
                caller = db.execute(
                    "SELECT journal.key, json_extract(journal.data, '$.state') FROM journal,"
                    " json_each(journal.data, '$.meta.request_ids') AS ids WHERE journal.run_id = ?"
                    " AND journal.kind = 'activity' AND ids.value = ? LIMIT 1", (run_id, request)).fetchone() \
                    if request else None
                rows.append((caller[0] if caller else "", caller[1] if caller else None, spent["cost"],
                             spent["tokens"]["prompt"], spent["tokens"]["completion"],
                             spent.get("cost_unpriced_calls"), spent.get("cost_is_estimate"), spent["activities"]))
        totals: dict[str, dict[str, Any]] = {}
        for key, state, cost, prompt, completion, unpriced, estimated, count in rows:
            key = _REWOUND_KEY.sub("", key, count=1)  # a row a resume set aside costs where it ran (run_history.REWOUND)
            prefix = key[:key.rfind("/m/") + 3] if "/m/" in key else ""  # the frame the activity ran in
            where = frames.get(prefix) or ""
            parts = [part for part in f"{where}/{state or '?'}".split("/") if part]
            for depth in range(1, len(parts) + 1):  # the state and every state above it
                entry = totals.setdefault("/".join(parts[:depth]), {"cost": 0.0, "prompt": 0, "completion": 0,
                                                                   "activities": 0, "unpriced": 0,
                                                                   "estimated": False})
                entry["cost"] += cost or 0.0
                entry["prompt"] += int(prompt or 0)
                entry["completion"] += int(completion or 0)
                entry["activities"] += count
                entry["unpriced"] += int(unpriced or 0)
                entry["estimated"] = entry["estimated"] or bool(estimated)
        return [{"path": path, "cost": round(e["cost"], 6), "activities": e["activities"],
                 "tokens": {"prompt": e["prompt"], "completion": e["completion"]},
                 **({"cost_is_estimate": True} if e["estimated"] else {}),
                 **({"cost_unpriced_calls": e["unpriced"]} if e["unpriced"] else {})}
                for path, e in sorted(totals.items())]
