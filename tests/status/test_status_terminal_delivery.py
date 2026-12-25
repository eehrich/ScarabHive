import asyncio
import pytest

from agent_system.tools import status


async def _collect_events(queue, timeout=2):
    events = []
    try:
        while True:
            ev = await asyncio.wait_for(queue.get(), timeout=timeout)
            events.append(ev)
            if ev.phase in (status.StatusPhase.END, status.StatusPhase.ERROR):
                break
    except asyncio.TimeoutError:
        pass
    return events



@pytest.mark.asyncio
async def test_the_end_arrives_after_a_burst_of_progress():
    q = await status.status_bus.subscribe(request_id="tid-test")

    async def publisher():
        for i in range(10):
            await status.publish_status("testsrv", f"p{i}", request_id="tid-test", phase=status.StatusPhase.PROGRESS)
        await status.publish_status("testsrv", "terminal", request_id="tid-test", phase=status.StatusPhase.END)

    pub_task = asyncio.create_task(publisher())
    events = await _collect_events(q, timeout=5)
    await pub_task

    assert [e.message for e in events] == [f"p{i}" for i in range(10)] + ["terminal"]
    assert events[-1].phase is status.StatusPhase.END
