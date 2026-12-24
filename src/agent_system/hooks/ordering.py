"""
Hook execution order: resolve ``order.before`` / ``order.after`` references
(full hook names, categories, the virtual ``begin`` / ``end`` nodes) and sort
the hooks of one type topologically.
"""

from __future__ import annotations

import graphlib
import heapq
import logging
from collections import defaultdict
from typing import Any, Dict, Iterable, Iterator, List, Set

from .exceptions import CircularDependencyError
from .plugin_hook import PluginHook

logger = logging.getLogger(__name__)

BEGIN = "begin"
END = "end"
_VIRTUAL = (BEGIN, END)

#: A registered hook: full name, instance, order spec (before, after), metadata (enabled, timeout, category, ...)
HookEntry = tuple[str, PluginHook, Dict[str, List[str]], Dict[str, Any]]
#: The same in execution order, which has used up the order spec
OrderedHook = tuple[str, PluginHook, Dict[str, Any]]


def _reachable(graph: Dict[str, Set[str]], start: str) -> Set[str]:
    """Every node reachable from ``start`` along ``graph`` (``start`` excluded)."""
    seen: Set[str] = set()
    stack = list(graph.get(start, ()))
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            stack.extend(graph.get(node, ()))
    return seen


def _reverse(graph: Dict[str, Set[str]]) -> Dict[str, Set[str]]:
    reverse: Dict[str, Set[str]] = defaultdict(set)
    for first, thens in graph.items():
        for then in thens:
            reverse[then].add(first)
    return reverse


def _explicit_order(entries: Dict[str, HookEntry]) -> Dict[str, Set[str]]:
    """What the order specs ask for: per hook or virtual node, everything that has to run after it."""
    by_category: Dict[str, List[str]] = defaultdict(list)
    for name, _, _, metadata in entries.values():
        if metadata.get("category"):
            by_category[metadata["category"]].append(name)

    def named(hook_name: str, clause: str) -> Iterator[str]:
        for reference in map(str, entries[hook_name][2].get(clause, [])):
            if reference in entries or reference in _VIRTUAL:
                names = [reference]
            else:
                names = by_category.get(reference, [])
            if not names:  # nothing wrong with it: what an order names is often switched off
                logger.debug(f"Hook '{hook_name}' references inactive hook/category '{reference}' in '{clause}'; "
                             f"ignored")
            # Itself, by name or as a member of a category it names, says nothing about the others
            yield from (name for name in names if name != hook_name)

    graph: Dict[str, Set[str]] = defaultdict(set)
    for hook_name in entries:
        for first in named(hook_name, "after"):
            graph[first].add(hook_name)
        graph[hook_name].update(named(hook_name, "before"))
    return graph


def topological_sort(hooks_list: Iterable[HookEntry]) -> List[OrderedHook]:
    """The hooks in the order they run in: what their order specs ask for, alphabetical by full name where that
    leaves it open.

    ``begin`` and ``end`` anchor the chain: every hook runs after ``begin`` and before ``end`` unless its order says
    otherwise -- a hook with ``before: [begin]`` (or ordered before such a hook) runs ahead of all others, one with
    ``after: [end]`` (or ordered after such a hook) behind all others.

    Raises CircularDependencyError when the specs contradict each other.
    """
    entries = {entry[0]: entry for entry in hooks_list}
    graph = _explicit_order(entries)
    ahead_of_begin = _reachable(_reverse(graph), BEGIN)
    behind_end = _reachable(graph, END)
    for name in entries:
        if name not in ahead_of_begin:
            graph[BEGIN].add(name)
        if name not in behind_end:
            graph[name].add(END)

    sorter = graphlib.TopologicalSorter(_reverse(graph))
    try:
        sorter.prepare()
    except graphlib.CycleError as e:
        raise CircularDependencyError(f"Circular dependency detected in hooks: {' -> '.join(e.args[1])}") from e

    order: List[OrderedHook] = []
    ready: List[str] = []
    while sorter.is_active():
        for node in sorter.get_ready():
            heapq.heappush(ready, node)
        node = heapq.heappop(ready)
        sorter.done(node)
        if node in entries:
            name, hook, _, metadata = entries[node]
            order.append((name, hook, metadata))
    return order
