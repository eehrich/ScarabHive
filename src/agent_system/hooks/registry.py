"""The registry of the hooks: keeps them per HookType, orders them and runs the chain of one type."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import logging
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional

from ..utils.deep_copy import deep_copy
from .config import agent_hook_config
from .exceptions import CircularDependencyError
from .ordering import HookEntry, OrderedHook, topological_sort
from .plugin_hook import HookContext, HookResult, HookType, PluginHook

logger = logging.getLogger(__name__)

#: What a hook may change in the context. Whose call it is, the agent and the step stay the caller's, also for a
#: hook that returns a context it built itself and left them out.
_CHANGEABLE = ("messages", "llm_response", "tool_call", "tool_result", "metadata")

_global_hook_registry: Optional[HookRegistry] = None


def get_hook_registry() -> HookRegistry:
    """The process-wide registry."""
    global _global_hook_registry
    if _global_hook_registry is None:
        _global_hook_registry = HookRegistry()
    return _global_hook_registry


class HookRegistry:
    """The hooks of a process, per type, with their settings and statistics.

    A chain runs one hook after the other in the order their specs ask for. A hook that fails is logged and counted
    and leaves the context as it was.
    """

    def __init__(self, default_timeout: float = 30.0):
        """``default_timeout``: seconds for a hook that is registered without a timeout."""
        self.default_timeout = default_timeout

        self._hooks: Dict[HookType, List[HookEntry]] = defaultdict(list)
        # The last execution order per hook type, with the entries it was sorted from (_ordered)
        self._order: Dict[HookType, tuple[tuple[HookEntry, ...], List[OrderedHook]]] = {}

        self._stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            "executions": 0,
            "successes": 0,
            "failures": 0,
            "total_time": 0.0,
            "avg_time": 0.0,
        })

    async def register_hook(
        self,
        hook_type: HookType,
        hook_name: str,
        hook: PluginHook,
        order_spec: Optional[Dict[str, List[str]]] = None,
        enabled: bool = True,
        timeout: Optional[float] = None,
        description: str = "",
        category: Optional[str] = None,
        **extra_metadata
    ) -> None:
        """Register a hook for one type.

        Args:
            hook_type: When it runs
            hook_name: Its full name, unique within the type; for a plugin's hook ``<instance>.<hook>``
            hook: Has the ``on_<type>`` method
            order_spec: ``{"before": [...], "after": [...]}``; None takes the hook's own (get_order_spec)
            enabled: The default that a hook_filter is told and may overrule
            timeout: Seconds; None takes the registry's default
            description: For listings
            category: A name that the order specs of other hooks may use for all hooks that carry it
            **extra_metadata: Kept with the hook, for listings and on_failure

        Raises:
            ValueError: The type has a hook of this name already
        """
        if any(name == hook_name for name, _, _, _ in self._hooks[hook_type]):
            raise ValueError(f"Hook '{hook_name}' already registered for {hook_type.value}")

        if order_spec is None:
            order_spec = hook.get_order_spec()
        order_spec = {"before": [], "after": [], **order_spec}
        metadata = {
            "enabled": enabled,
            "timeout": timeout if timeout is not None else self.default_timeout,
            "description": description,
            "category": category,
            **extra_metadata,
        }
        self._hooks[hook_type].append((hook_name, hook, order_spec, metadata))
        logger.debug(
            f"Registered hook '{hook_name}' for {hook_type.value} (category={category}, "
            f"before={order_spec['before']}, after={order_spec['after']}), enabled={enabled}"
        )

    async def unregister_hook(self, hook_type: HookType, hook_name: str) -> bool:
        """Take a hook out again. False if the type has none of this name."""
        hooks_list = self._hooks[hook_type]
        for i, (name, _, _, _) in enumerate(hooks_list):
            if name == hook_name:
                hooks_list.pop(i)
                logger.debug(f"Unregistered hook '{hook_name}' from {hook_type.value}")
                return True
        return False

    async def execute_hooks(
        self,
        hook_type: HookType,
        context: HookContext,
        timeout: Optional[float] = None,
        hook_filter: Optional[Callable[[str, bool], bool]] = None,
        stop_when: Optional[Callable[[HookContext], bool]] = None,
        on_failure: Optional[Callable[[str, Dict[str, Any], HookContext, str], None]] = None,
    ) -> HookContext:
        """Run the hooks of a type one after the other; each gets the context the one before it left.

        Args:
            hook_type: The hooks to run
            context: What the first one gets; of itself only its metadata may change
            timeout: Seconds for every hook of this run, instead of its own
            hook_filter: ``(hook_name, default_enabled) -> bool``, whether a hook
                runs; if it raises, the hook's default applies. A function that
                takes the name only works too
            stop_when: Asked about the context after every hook that succeeded; true ends the
                chain there and no later hook runs (a blocked tool call is final --
                no later hook may lift it)
            on_failure: ``(hook_name, hook metadata, context, reason)`` for a hook
                that failed (timeout, exception, invalid result, success=False); it
                may change the context, and stop_when is asked again afterwards

        Returns:
            The context the last hook left
        """
        ordered_hooks = self._ordered(hook_type)
        if not ordered_hooks:
            logger.debug(f"No hooks registered for {hook_type.value}")
            return context
        logger.debug(
            f"Executing {len(ordered_hooks)} hooks for {hook_type.value}: "
            f"{[name for name, _, _ in ordered_hooks]}"
        )

        runs = self._decision(hook_filter)
        for hook_name, hook, metadata in ordered_hooks:
            if not runs(hook_name, metadata.get("enabled", True)):
                continue
            hook_timeout = timeout if timeout is not None else metadata.get("timeout", self.default_timeout)
            context, failure = await self._run_one(hook_type, hook_name, hook, context, hook_timeout)
            if failure is not None:
                if on_failure is None:
                    continue
                on_failure(hook_name, metadata, context, failure)
            if stop_when is not None and stop_when(context):
                logger.debug(f"Hook '{hook_name}' ended the {hook_type.value} chain")
                break
        return context

    def _ordered(self, hook_type: HookType) -> List[OrderedHook]:
        """The hooks of a type in execution order, sorted again only when a hook came or went: every hook call of
        every step asks for it.

        The entries are compared by identity and kept with the order, so none can be freed and its id reused while
        the order stands; an entry's name, order spec and metadata are fixed at registration.
        """
        entries = self._hooks[hook_type]
        known, order = self._order.get(hook_type, ((), []))
        if len(known) != len(entries) or any(kept is not entry for kept, entry in zip(known, entries)):
            try:
                order = topological_sort(entries)
            except CircularDependencyError as e:
                logger.error(f"Circular dependency in hooks for {hook_type.value}: {e}")
                order = [(name, hook, metadata) for name, hook, _, metadata in entries]  # as registered
            self._order[hook_type] = (tuple(entries), order)
        return order

    @staticmethod
    def _decision(hook_filter: Optional[Callable[..., bool]]) -> Callable[[str, bool], bool]:
        """Whether a hook runs, asked with its name and its default: ``hook_filter`` says so, and the default where
        there is no filter or it raises."""
        if hook_filter is None:
            return lambda hook_name, default: default
        try:
            takes_default = len(inspect.signature(hook_filter).parameters) >= 2  # the older signature: (hook_name)
        except (TypeError, ValueError):  # a callable without a readable signature
            takes_default = True

        def decide(hook_name: str, default: bool) -> bool:
            try:
                return hook_filter(hook_name, default) if takes_default else hook_filter(hook_name)
            except Exception as e:
                logger.warning(f"hook_filter failed for '{hook_name}': {e}; using its default (enabled={default})")
                return default

        return decide

    async def _run_one(
        self, hook_type: HookType, hook_name: str, hook: PluginHook, context: HookContext, timeout: Optional[float],
    ) -> tuple[HookContext, Optional[str]]:
        """Run one hook on a copy of the context.

        Returns the context it leaves and why it failed (None: it did not). A failed hook is logged and counted
        here and changes nothing.
        """
        extra = {"hook_name": hook_name, "hook_type": hook_type.value}
        failure: Optional[str] = None
        limit: Optional[asyncio.Timeout] = None
        started = time.perf_counter()
        try:
            own = self._deep_copy_context(context)
            own.hook_config = agent_hook_config(context.agent, hook_name)
            own.target_hook_name = hook_name.rsplit(".", 1)[-1]  # the short name: SchemaBasedPluginHook goes by it
            started = time.perf_counter()
            async with asyncio.timeout(timeout) as limit:  # only here: the copy above is not the hook's time
                result = await getattr(hook, f"on_{hook_type.value}")(own)
            invalid = self._validate_hook_result(result)
            if invalid is not None:
                failure = "returned an invalid result"
                logger.error(f"Hook '{hook_name}' {failure}: {invalid}", extra=extra)
            elif not result.success:
                failure = f"reported a failure: {result.error}"
                logger.warning(f"Hook '{hook_name}' {failure}", extra=extra)
            else:
                context = self._after(hook_type, hook_name, context, result)
        except (Exception, asyncio.CancelledError) as e:
            # A stop of the run ends the chain: its task cancelled, or its token, which a model call of the hook
            # raises on. Without one the hook awaited a task that somebody cancelled, which is an error of the hook
            # like any other -- as is a TimeoutError of its own (its HTTP call, say).
            if isinstance(e, asyncio.CancelledError) and (
                    asyncio.current_task().cancelling() or getattr(context.cancellation_token, "is_cancelled", False)):
                raise
            if isinstance(e, TimeoutError) and limit is not None and limit.expired():
                failure = f"timed out after {timeout}s"
                logger.error(f"Hook '{hook_name}' {failure}", extra={**extra, "timeout": timeout})
            else:
                failure = f"raised {type(e).__name__}"
                logger.error(f"Hook '{hook_name}' {failure}: {e}", exc_info=True, extra=extra)
        self._update_stats(hook_name, success=failure is None, exec_time=time.perf_counter() - started)
        return context, failure

    def _after(self, hook_type: HookType, hook_name: str, context: HookContext, result: HookResult) -> HookContext:
        """The context a hook that succeeded leaves for the next one and for the caller."""
        if result.modified:
            before = context
            context = dataclasses.replace(before, **{name: getattr(result.context, name) for name in _CHANGEABLE})
            context.metadata = context.metadata or {}
            self._audit_log_modification(hook_type, hook_name, before, context)
        if result.metadata:
            context.metadata.update(result.metadata)
        return context

    def _deep_copy_context(self, context: HookContext) -> HookContext:
        """The context a hook gets: its own copy of everything a hook could change in place.

        What is not named here goes along by reference: agent, llm, cancellation_token and tools_schema, which are not a
        hook's to change, and values that cannot change.
        """
        return dataclasses.replace(
            context,
            messages=deep_copy(context.messages) if context.messages else None,
            llm_response=deep_copy(context.llm_response) if context.llm_response else None,
            tool_call=deep_copy(context.tool_call) if context.tool_call else None,
            tool_result=deep_copy(context.tool_result) if context.tool_result else None,
            metadata=deep_copy(context.metadata),
            llm_request_payload=deep_copy(context.llm_request_payload) if context.llm_request_payload else None,
            llm_response_data=deep_copy(context.llm_response_data) if context.llm_response_data else None,
            llm_usage=deep_copy(context.llm_usage) if context.llm_usage else None,
        )

    @staticmethod
    def _validate_hook_result(result: Any) -> Optional[str]:
        """What is wrong with what a hook returned; None if nothing is."""
        if not isinstance(result, HookResult):
            return f"Result must be HookResult instance, got {type(result).__name__}"
        if not isinstance(result.success, bool):
            return f"Result 'success' must be bool, got {type(result.success).__name__}"
        if result.modified and result.context is None:
            return "Result has modified=True but no context provided"
        if result.context is not None and not isinstance(result.context, HookContext):
            return f"Result context must be HookContext, got {type(result.context).__name__}"
        if result.metadata is not None and not isinstance(result.metadata, dict):
            return f"Result metadata must be dict, got {type(result.metadata).__name__}"
        return None

    @staticmethod
    def _audit_log_modification(hook_type: HookType, hook_name: str, before: HookContext, after: HookContext) -> None:
        """Log what a hook changed, at DEBUG level only: comparing two whole histories takes its time."""
        if not logger.isEnabledFor(logging.DEBUG):
            return
        modifications: Dict[str, Any] = {
            name: True for name in _CHANGEABLE if getattr(before, name) != getattr(after, name)}
        if "messages" in modifications:
            modifications["messages"] = {"original_count": len(before.messages or []),
                                         "modified_count": len(after.messages or [])}
        logger.debug(
            f"Hook modification audit: {hook_name}",
            extra={
                "audit_type": "hook_modification",
                "hook_name": hook_name,
                "hook_type": hook_type.value,
                "modifications": modifications,
                "request_id": before.request_id,
                "session_id": before.session_id
            }
        )

    def _update_stats(self, hook_name: str, success: bool, exec_time: float) -> None:
        """Count one execution of a hook."""
        stats = self._stats[hook_name]
        stats["executions"] += 1
        if success:
            stats["successes"] += 1
        else:
            stats["failures"] += 1
        stats["total_time"] += exec_time
        stats["avg_time"] = stats["total_time"] / stats["executions"]

    def get_stats(self, hook_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Execution statistics, of one hook or per hook name.

        For a named hook: ``{}`` if it is registered and never ran, None if there is no such hook -- the callers answer
        "not found" on None.
        """
        if hook_name:
            if hook_name in self._stats:
                return dict(self._stats[hook_name])
            if any(hook_name == name
                   for hooks in self._hooks.values()
                   for name, _, _, _ in hooks):
                return {}
            return None
        return {name: dict(stats) for name, stats in self._stats.items()}

    def list_hooks(self, hook_type: Optional[HookType] = None) -> Dict[str, List[str]]:
        """Hook names per type (its value), in the order they were registered."""
        result = {}
        if hook_type:
            result[hook_type.value] = [name for name, _, _, _ in self._hooks[hook_type]]
        else:
            for htype, hooks_list in self._hooks.items():
                result[htype.value] = [name for name, _, _, _ in hooks_list]
        return result

    def get_hook_info(self, hook_name: str) -> Optional[Dict[str, Any]]:
        """A hook's settings, class and statistics, or None. For a name registered under several types: the first."""
        for hook_type, hooks_list in self._hooks.items():
            for name, hook, order_spec, metadata in hooks_list:
                if name == hook_name:
                    return {
                        "name": name,
                        "type": hook_type.value,
                        "enabled": metadata.get("enabled", True),
                        "timeout": metadata.get("timeout", self.default_timeout),
                        "description": metadata.get("description", ""),
                        "order": order_spec,
                        "metadata": metadata,
                        "class": hook.__class__.__name__,
                        "module": hook.__class__.__module__,
                        "stats": self.get_stats(hook_name),
                    }
        return None
