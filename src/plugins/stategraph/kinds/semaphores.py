"""acquire and release: a slot of a semaphore the installation configures, held across states."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from pydantic import Field, field_validator

from plugins.stategraph.model.spec import check_name

from .base import ActivityError, ActivityKind, KindSpec, register

if TYPE_CHECKING:
    from plugins.stategraph.engine.activity import ActivityRun


# ------------------------------------------------------------------ semaphores
# A slot of a semaphore shared by every run of the instance (FEAT-2): acquire takes one -- waiting while all are
# held -- and the frame that took it holds it until a release or its own end (done, failed, cancelled). An activity
# pair rather than a state key: a slot usually spans several states (take a render server, render, upload), and
# the frame bound releases it on every way out, as resources close.

class AcquireSpec(KindSpec):
    acquire: str = Field(description="the semaphore: a name in the instance's semaphores setting (a literal)")
    key: Optional[str] = Field(None, description="template: the capacity counts per key (one run per ticket)")

    @field_validator("acquire")
    @classmethod
    def _name(cls, value: str) -> str:
        return check_name(value, "semaphore")


@register
class AcquireKind(ActivityKind):
    key = "acquire"
    spec_model = AcquireSpec
    template_fields = ("key",)
    waits = True
    external = True  # the slots are shared with every run of the runs.db: a mock-only run mocks it (out = an index)
    title = "Acquire slot"
    icon = "lock"
    summary = ("Take a slot of a semaphore all runs of the instance share (its semaphores setting: name -> "
               "capacity); while every slot is held the run waits (status waiting, no running time); out = the slot "
               "index, 0 up to capacity - 1. Held until release, or until the frame that took it ends")

    def label(self, spec: AcquireSpec) -> str:
        return f"slot of {spec.acquire}"

    def references(self, spec: AcquireSpec) -> dict[str, str]:
        return {"semaphore": spec.acquire}

    def replayed(self, spec: AcquireSpec, act: "ActivityRun", out: Any) -> None:
        # the slot the replayed prefix chose by: a fork's -- or a resume's whose hold was released -- claimed as
        # the oldest holder, so one holding it now keeps it and the run waits for it as it goes live
        if isinstance(out, int):
            act.run.claimed(act.run.store.claim_slot(spec.acquire, out, act.run_id, act.key, act.frame.prefix,
                                                     _semaphore_key(spec, act) or ""))

    def replayed_below(self, key: str, data: dict[str, Any], act: "ActivityRun") -> None:
        inputs, out = data.get("inputs") or {}, data.get("out")
        if isinstance(out, int) and inputs.get("acquire"):
            act.run.claimed(act.run.store.claim_slot(inputs["acquire"], out, act.run_id, key, act.frame.prefix,
                                                     _recorded_key(inputs) or ""))

    async def run(self, spec: AcquireSpec, act: "ActivityRun") -> Any:
        return await act.run.take_slot(act, spec.acquire, _semaphore_key(spec, act) or "")


def _semaphore_key(spec: AcquireSpec | ReleaseSpec, act: "ActivityRun") -> Optional[str]:
    """The acquire's or release's key rendered now (params, ctx); None without one. Rendered before the outcome
    is journaled and part of the input hash, so a replay renders the same key."""
    if spec.key is None:
        return None
    value = act.render(spec.key, "key")
    if isinstance(value, bool) or not isinstance(value, (str, int, float)) or str(value) == "":
        raise ActivityError("template_failed", f"{act.path}.key: a semaphore key must be a non-empty string or "
                                               f"number, not {value!r}")
    return str(value)


def _recorded_key(inputs: dict[str, Any]) -> Optional[str]:
    """The semaphore key a journaled acquire or release rendered (its ``inputs``), as ``_semaphore_key`` gave it."""
    value = inputs.get("key")
    return None if value is None else str(value)


class ReleaseSpec(KindSpec):
    release: str = Field(description="the semaphore whose slot this frame gives back (a literal)")
    key: Optional[str] = Field(None, description="template: only this key's slot (default: every one it holds)")

    @field_validator("release")
    @classmethod
    def _name(cls, value: str) -> str:
        return check_name(value, "semaphore")


@register
class ReleaseKind(ActivityKind):
    key = "release"
    spec_model = ReleaseSpec
    template_fields = ("key",)
    title = "Release slot"
    icon = "unlock"
    summary = ("Give back the slot of a semaphore this frame took (acquire) before the frame ends; out = the slot "
               "index, or null when the frame held none")

    def label(self, spec: ReleaseSpec) -> str:
        return f"slot of {spec.release}"

    def references(self, spec: ReleaseSpec) -> dict[str, str]:
        return {"semaphore": spec.release}

    def replayed(self, spec: ReleaseSpec, act: "ActivityRun", out: Any) -> None:
        act.run.store.release_slots(act.run_id, act.frame.prefix, spec.release,  # what the replay claimed before
                                    sem_key=_semaphore_key(spec, act))

    def replayed_below(self, key: str, data: dict[str, Any], act: "ActivityRun") -> None:
        inputs = data.get("inputs") or {}
        if inputs.get("release"):
            act.run.store.release_slots(act.run_id, act.frame.prefix, inputs["release"],
                                        sem_key=_recorded_key(inputs))

    async def run(self, spec: ReleaseSpec, act: "ActivityRun") -> Any:
        released = act.run.store.release_slots(act.run_id, act.frame.prefix, spec.release,
                                               sem_key=_semaphore_key(spec, act))
        return released[0]["slot"] if released else None
