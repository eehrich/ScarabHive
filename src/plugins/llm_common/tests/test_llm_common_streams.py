"""Reading a streamed answer: where a line ends, what ends the reading, what counts as a sign of life."""
from __future__ import annotations

import asyncio
import contextlib
import json
from types import SimpleNamespace

import httpx
import pytest

from agent_system.core.cancellation import CancellationToken
from plugins.llm_common import streams
from plugins.llm_common.streams import StreamWatch, open_stream, read_events, read_lines


async def _silence():
    await asyncio.Event().wait()


class _Body(httpx.AsyncByteStream):
    """Each part is sent as one network chunk; a function is called in between."""

    def __init__(self, parts):
        self.parts = parts

    async def __aiter__(self):
        for part in self.parts:
            if isinstance(part, bytes):
                yield part
            elif (waiting := part()) is not None:
                await waiting


@pytest.fixture
def clock(monkeypatch):
    """The reader's clock; ``pass_`` makes a function that moves it on."""
    now = [0.0]

    def pass_(seconds):
        return lambda: now.__setitem__(0, now[0] + seconds)

    monkeypatch.setattr(streams, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return SimpleNamespace(pass_=pass_)


@contextlib.asynccontextmanager
async def _answer(*parts):
    body = _Body(parts)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=body))
    async with httpx.AsyncClient(transport=transport) as client:
        async with client.stream("POST", "http://provider.test/") as response:
            yield response


async def _read(reader, *parts, **kwargs):
    async with _answer(*parts) as response:
        return [line async for line in reader(response, **kwargs)]


async def test_an_event_ends_at_a_line_feed_and_at_no_other_separator():
    text = "a\u2028b\u2029c\u0085d\x0be"
    event = b"data: " + json.dumps({"t": text}, ensure_ascii=False).replace("\\u000b", "\x0b").encode() + b"\r\n\r\n"
    assert text.splitlines() != [text], "fixture: nothing httpx would cut at"
    received = await _read(read_events, event)
    assert [json.loads(data, strict=False)["t"] for data in received] == [text]


async def test_a_character_and_a_line_cut_by_the_network_are_put_together():
    raw = "data: ä€😀\ndata: two\n".encode()
    for cut in range(1, len(raw)):
        assert await _read(read_events, raw[:cut], raw[cut:]) == ["ä€😀", "two"], cut


async def test_the_space_after_the_field_name_is_optional_and_comments_are_no_events():
    assert await _read(read_events, b": keep-alive\n\nevent: x\ndata:{}\ndata: [DONE]\n") == ["{}", "[DONE]"]


async def test_an_unterminated_last_line_counts():
    assert await _read(read_events, b"data: one\n\ndata: two") == ["one", "two"]
    assert await _read(read_lines, b'{"a": 1}\r\n{"b": 2}') == ['{"a": 1}', '{"b": 2}']


@pytest.mark.parametrize("reader", [read_lines, read_events])
async def test_a_cancel_ends_the_wait_for_a_silent_provider(reader):
    token = CancellationToken("request")
    seen = []

    async def consume():
        async with _answer(b"data: one\n", _silence) as response:
            async for line in reader(response, token):
                seen.append(line)

    reading = asyncio.create_task(consume())
    while not seen:
        await asyncio.sleep(0.01)
    token.cancel()
    with pytest.raises(asyncio.CancelledError, match="cancelled by user"):
        await asyncio.wait_for(reading, 5)


async def test_a_cancel_between_two_lines_of_one_chunk_keeps_the_second_back():
    token = CancellationToken("request")
    seen = []
    async with _answer(b"data: one\ndata: two\n") as response:
        with pytest.raises(asyncio.CancelledError):
            async for data in read_events(response, token):
                seen.append(data)
                token.cancel()
    assert seen == ["one"]


async def test_a_token_that_can_only_be_asked_is_asked_before_every_part():
    class Asked:
        is_cancelled = False

    token = Asked()
    async with _answer(b"data: one\n", b"data: two\n") as response:
        with pytest.raises(asyncio.CancelledError):
            async for _ in read_events(response, token):
                token.is_cancelled = True


async def test_silence_longer_than_the_read_timeout_ends_the_stream():
    seen = []
    async with _answer(b"data: one\n", _silence) as response:
        with pytest.raises(httpx.ReadTimeout, match="no data for 0.05s"):
            async for data in read_events(response, read_timeout=0.05):
                seen.append(data)
    assert seen == ["one"]


@pytest.mark.parametrize("line", [b": working\n\n", b": working\n", b"\n"])
async def test_keep_alives_alone_end_the_stream_at_the_silence_limit(clock, line):
    keep_alives = [line, clock.pass_(4)] * 100
    seen = []
    async with _answer(b"data: x\n", *keep_alives) as response:
        with pytest.raises(httpx.ReadTimeout, match="no event for 10s, only keep-alives"):
            async for data in read_events(response, silence_limit=10):
                seen.append(data)
    assert seen == ["x"]


async def test_an_event_without_data_is_none_and_no_life_either(clock):
    assert await _read(read_events, b"data:\n\ndata: \r\n\r\ndata: x\n\n") == ["x"]
    for idle in (b"data:\n\n", b"data: \n"):
        with pytest.raises(httpx.ReadTimeout, match="no event for 10s"):
            await _read(read_events, b"data: x\n", *[idle, clock.pass_(4)] * 100, silence_limit=10)


async def test_events_reset_the_silence_limit_and_a_slow_reader_is_no_silence(clock):
    busy = [b"data: x\n", clock.pass_(6), b": working\n"] * 4
    assert await _read(read_events, *busy, silence_limit=10) == ["x"] * 4

    seen = []
    async with _answer(b"data: x\n", b": working\n", b"data: y\n") as response:
        async for data in read_events(response, silence_limit=10):
            seen.append(data)
            clock.pass_(60)()
    assert seen == ["x", "y"]


async def test_an_event_that_comes_after_a_pause_is_no_silence(clock):
    """Its first line names it, the data follows."""
    late = [b"data: x\n\n", clock.pass_(11), b"event: message\ndata: y\n\n"]
    assert await _read(read_events, *late, silence_limit=10) == ["x", "y"]


async def test_the_watch_leaves_no_task_behind():
    before = asyncio.all_tasks()
    token = CancellationToken("request")

    async def forever():
        yield 1
        await asyncio.Event().wait()

    parts = forever()
    with StreamWatch(token) as watch:
        assert await watch.next(parts) == 1
        with pytest.raises(httpx.ReadTimeout):
            await watch.next(parts, 0.01)
    await asyncio.sleep(0)
    assert asyncio.all_tasks() == before
    with StreamWatch(None) as watch:
        with pytest.raises(StopAsyncIteration):
            await watch.next(parts)


async def test_a_cancelled_run_asks_a_steady_stream_for_nothing_more():
    async def steady():
        while True:
            yield "part"

    token = CancellationToken("run")
    with StreamWatch(token) as watch:
        parts = steady()
        assert await watch.next(parts) == "part"
        token.cancel()
        with pytest.raises(asyncio.CancelledError):
            await watch.next(parts)


async def test_a_body_that_holds_no_event_is_given_whole():
    assert await _read(read_events, b'{\n  "error": "busy"\n}\n') == ['{\n  "error": "busy"\n}']
    assert await _read(read_events, b": ping\n\nevent: x\nid: 1\n") == []


async def test_what_stands_beside_events_is_no_body():
    assert await _read(read_events, b"junk\ndata: 1\nmore\n") == ["1"]


async def test_a_byte_order_mark_is_no_part_of_the_first_line():
    assert await _read(read_events, b"\xef\xbb\xbfdata: 1\n\ndata: 2\n\n") == ["1", "2"]


async def test_events_without_an_empty_line_between_them_are_events_of_their_own():
    assert await _read(read_events, b"data: 1\ndata: 2\n") == ["1", "2"]


async def test_a_stream_is_closed_when_its_reader_leaves():
    class Body(_Body):
        closed = False

        async def aclose(self):
            self.closed = True

    body = Body([b"one\n", _silence])
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=body))
    async with httpx.AsyncClient(transport=transport) as client:
        async with open_stream(client, "POST", "http://provider.test/") as response:
            async for _ in response.aiter_bytes():
                break
            assert not body.closed
        assert body.closed
