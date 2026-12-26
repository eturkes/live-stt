"""Regression locks for CodexTranslator's degradation contract (D-009, D-011).

The happy-path live turn needs a real `codex app-server` + auth and stays a
user smoke (L-004). What is locked here is the failure surface a refactor can
silently break: three-strike disable, backlog eviction, the `_read_loop`
dispatch/EOF branches plus its oversized-line/broken-transport guard (the sole
non-local input boundary, T6-hardened), the transcript marker + named cause that
make a degrade diagnosable afterwards, M13.1's degeneracy screen, and the
bounded recovery of a disabled leg — respawn when the app-server exited
(M14.2), probe when it outlived the turns (M14.3). All in memory — fake stdio over an
asyncio.StreamReader, `asyncio.run` per test, no subprocess, no mic, no new
dependency.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from pathlib import Path

import pytest

import live_stt
import session_report

TESTS = Path(__file__).resolve().parent


class _FakeStdin:
    """Captures the JSON-RPC the translator writes; `close()` for graceful shutdown."""

    def __init__(self):
        self.writes: list[bytes] = []
        self.closed = False

    def write(self, data: bytes):
        self.writes.append(data)

    def close(self):
        self.closed = True


# A server that isolated the thread says so; anything else opens no thread for a caption.
_ISOLATED = {"isolatedDynamicTools": True}


class _FakeProc:
    """Minimal asyncio.subprocess.Process stand-in: a real StreamReader stdout
    feeds `_read_loop`; `wait`/`kill` let `close()` run its shutdown path."""

    def __init__(self, stdout: asyncio.StreamReader):
        self.stdout = stdout
        self.stdin = _FakeStdin()
        self.returncode: int | None = None

    async def wait(self):
        self.returncode = 0
        return 0

    def kill(self):
        self.returncode = -9


def _rpc_result(rid: int, result: dict) -> bytes:
    """A JSON-RPC response line, framed as _read_loop expects (one line, \\n)."""
    return (json.dumps({"id": rid, "result": result}) + "\n").encode()


# turn/completed carries the turn and its required status.
_COMPLETED = {"turn": {"status": "completed"}}


def _rpc_note(method: str, params: dict) -> bytes:
    """A JSON-RPC notification line (no id) -> lands in _notes."""
    return (json.dumps({"method": method, "params": params}) + "\n").encode()


async def _await_pending(t: live_stt.CodexTranslator, rid: int, spins: int = 1000):
    """Yield until request `rid` is registered in _pending (issued and awaiting a
    response). Lets a feeder answer requests the production way -- through
    _read_loop -- instead of reaching past it with set_result."""
    for _ in range(spins):
        await asyncio.sleep(0)
        if rid in t._pending:
            return
    raise AssertionError(f"request id {rid} was never issued")


def test_consecutive_failures_disable_then_reset():
    # D-009 hard requirement: transient turn failures degrade per-block, but
    # TRANSLATE_MAX_FAILURES in a row must flip the session to source-only; a single
    # success must reset the streak. A regression that never disables hangs every
    # block; one that never resets disables a healthy leg after a transient blip.
    async def scenario():
        t = live_stt.CodexTranslator()
        t.enabled = True
        t._proc = None  # _abort_turn early-returns -> no interrupt write needed

        async def boom(_ja):
            raise RuntimeError("turn failed")

        t._turn = boom  # type: ignore[assignment]
        n = live_stt.TRANSLATE_MAX_FAILURES
        for i in range(1, n + 1):
            assert await t._translate(f"x{i}") == ""
            assert t._failures == i
            assert t.enabled is (i < n)  # still enabled until the nth failure

        t.enabled = True  # operator-independent re-enable for the reset check

        async def ok(_ja):
            return "hello"

        t._turn = ok  # type: ignore[assignment]
        assert await t._translate("y") == "hello"
        assert t._failures == 0

    asyncio.run(scenario())


def test_submit_evicts_oldest_and_counts():
    # Backlog overflow drops the STALEST caption (newest beats oldest) and bumps
    # the eviction counter the meter surfaces as tdrop= (T8.5). An inverted
    # eviction would silently drop the freshest caption.
    async def scenario():
        t = live_stt.CodexTranslator()
        t.enabled = True
        cap = live_stt.TRANSLATE_QUEUE_MAX
        for i in range(cap):
            t.submit(i, f"ja{i}")
        assert t.queue.qsize() == cap
        assert t.dropped_translations == 0

        t.submit(cap, f"ja{cap}")  # one past full
        assert t.queue.qsize() == cap  # still capped
        assert t.dropped_translations == 1

        seqs = []
        while not t.queue.empty():
            seq, _, _, _ = t.queue.get_nowait()
            seqs.append(seq)
        assert 0 not in seqs  # oldest evicted
        assert cap in seqs  # newest survived
        assert len(seqs) == cap

    asyncio.run(scenario())


def test_submit_sentinel_lands_on_full_queue():
    # Shutdown must enqueue the None sentinel even when the backlog is full,
    # evicting to make room (mirrors the audio-side T8.1 idiom) — a blocking put
    # would hang shutdown.
    async def scenario():
        t = live_stt.CodexTranslator()
        t.enabled = True
        cap = live_stt.TRANSLATE_QUEUE_MAX
        for i in range(cap):
            t.submit(i, f"ja{i}")
        assert t.queue.qsize() == cap

        t.submit_sentinel()
        assert t.queue.qsize() == cap  # still capped, room made by eviction
        items = [t.queue.get_nowait() for _ in range(cap)]
        assert items.count(None) == 1  # exactly one sentinel landed

    asyncio.run(scenario())


def test_read_loop_dispatch_and_eof():
    # The one non-local input boundary (T6). Lock each dispatch branch and the
    # EOF cleanup: malformed line skipped; server request auto-denied; id+result
    # resolves a pending future; a notification lands in _notes; EOF flips
    # enabled off, fails remaining pending futures, and (T8.3) enqueues the wake
    # sentinel after the real notes.
    async def scenario():
        reader = asyncio.StreamReader()
        proc = _FakeProc(reader)
        t = live_stt.CodexTranslator()
        t._proc = proc  # type: ignore[assignment]
        t.enabled = True

        loop = asyncio.get_running_loop()
        resolved = loop.create_future()
        t._pending[7] = resolved

        reader.feed_data(b"not json\n")  # skipped
        reader.feed_data(
            json.dumps({"id": 99, "method": "applyPatchApproval", "params": {}}).encode() + b"\n"
        )  # server request -> auto-deny
        reader.feed_data(json.dumps({"id": 7, "result": {"ok": 1}}).encode() + b"\n")
        reader.feed_data(
            json.dumps({"method": "item/agentMessage/delta", "params": {"delta": "x"}}).encode()
            + b"\n"
        )  # notification -> _notes

        orphan = loop.create_future()
        t._pending[8] = orphan  # no response arrives; EOF must fail it
        reader.feed_eof()
        await t._read_loop()

        assert resolved.result() == {"ok": 1}
        assert any(b'"denied"' in w for w in proc.stdin.writes)
        first = t._notes.get_nowait()
        assert first["method"] == "item/agentMessage/delta"
        sentinel = t._notes.get_nowait()  # T8.3 wake sentinel, after the real note
        assert sentinel["method"] == "error"
        assert t.enabled is False
        assert orphan.done() and isinstance(orphan.exception(), RuntimeError)

    asyncio.run(scenario())


@pytest.mark.parametrize("trigger", ["oversized", "broken"])
def test_read_loop_input_boundary_degrades(trigger):
    # T6 hardening (the sole non-local input boundary): an oversized line
    # (ValueError from the 64 KiB readline limit) or a broken transport (OSError)
    # must route into the SAME post-loop cleanup as EOF -> source-only, not crash the
    # reader task. Locks the `except (ValueError, OSError)` guard -- dropping
    # either type lets the exception escape and strands the degrade. EOF entry is
    # covered by test_read_loop_dispatch_and_eof.
    async def scenario():
        stdout = asyncio.StreamReader()  # default 64 KiB limit
        if trigger == "oversized":
            stdout.feed_data(b"x" * (2**16 + 16))  # no newline -> readline() raises ValueError
        else:

            async def _broken(*_a, **_k):
                raise OSError("transport closed")

            stdout.readline = _broken  # type: ignore[assignment]
        t = live_stt.CodexTranslator()
        t._proc = _FakeProc(stdout)  # type: ignore[assignment]
        t.enabled = True
        orphan = asyncio.get_running_loop().create_future()
        t._pending[1] = orphan  # the shared cleanup must fail it

        await t._read_loop()  # returns (degrades), does not raise

        assert t.enabled is False  # session degraded to source-only
        assert orphan.done() and isinstance(orphan.exception(), RuntimeError)
        assert t._notes.get_nowait()["method"] == "error"  # T8.3 wake sentinel enqueued

    asyncio.run(scenario())


def _inert_line(rng: random.Random, rid: int) -> bytes:
    """One line the reader must skip, aimed at pending request `rid` where its shape allows."""
    answer = json.dumps({"id": rid, "result": {"stolen": True}}).encode()
    deep = rng.randrange(1, 8000)
    scalars: list = [None, True, rid, -1.5, "", "id result", '{"id": 1}', [], ["id", "result"]]
    not_an_id: list = [True, 1.0, float(rid), str(rid), None, [], [rid], {}, {"id": rid}]
    names_nothing: list = [
        {},
        {"id": rid},
        {"params": {}},
        {"method": rng.choice([None, 3, [], {}]), "params": {}},
        {"method": "turn/completed", "params": rng.choice([None, 3, "x", []])},
    ]
    return rng.choice(
        [
            b"",
            b"\xff" + rng.randbytes(rng.randrange(40)).replace(b"\n", b""),
            answer[: rng.randrange(1, len(answer))],
            answer.replace(b"stolen", b"\xffstolen"),
            answer.replace(b"true", b"9" * 4301),  # past CPython's int-digit limit
            json.dumps(rng.choice(scalars)).encode(),
            b"[" * deep + b"]" * deep,
            json.dumps(
                {"id": rng.choice(not_an_id), rng.choice(["result", "error"]): {"stolen": True}}
            ).encode(),
            json.dumps(rng.choice(names_nothing)).encode(),
        ]
    )


def test_any_line_leaves_the_reader_dispatching():
    """Arbitrary lines through the one non-local input boundary, then EOF.

    A line that raises ends the reader without its cleanup: each pending request waits out its
    timeout and the leg stays enabled over a dead reader. The expected effect of every line comes
    from the generator that drew it, never from parsing it back.
    """
    rng = random.Random(20261224)  # noqa: S311 -- a fixed seed, not a secret

    async def scenario():
        reader = asyncio.StreamReader()
        proc = _FakeProc(reader)
        t = live_stt.CodexTranslator()
        t._proc = proc  # type: ignore[assignment]
        t.enabled = True
        t._legs["ja"].thread_id = "thread"
        loop = asyncio.get_running_loop()
        ids = rng.sample(range(1, 40), 6)
        pending = {rid: loop.create_future() for rid in ids}
        t._pending.update(pending)
        answers: dict[int, tuple[str, object]] = {}
        notes: list[dict] = []
        denied: list[object] = []
        deep = 0
        for _ in range(20):
            kind = rng.choice(["inert", "inert", "inert", "answer", "unknown", "request", "note"])
            rid = rng.choice(ids[:-1])  # the last request is never answered
            deep = rng.randrange(1, 8000)
            nested = json.loads("[" * deep + "]" * deep)
            if kind == "inert":
                reader.feed_data(_inert_line(rng, rng.choice(ids)) + b"\n")
                continue
            if kind == "answer":
                key = rng.choice(["result", "error"])
                value = rng.choice([None, 0, {"turn": {"id": "t"}}, nested])
                message: dict = {"id": rid, key: value}
                answers.setdefault(rid, (key, value))
            elif kind == "unknown":
                message = {"id": rng.randrange(40, 99), "result": {}}
            elif kind == "request":
                message = {"id": rng.choice([rid, "a", None, [1]]), "method": "approve"}
                denied.append(message["id"])
            else:
                message = {"method": "x", "params": {"n": rng.random(), "nested": nested}}
                if rng.random() < 0.2:
                    del message["params"]
                notes.append(message)
            reader.feed_data(json.dumps(message).encode() + b"\n")
        reader.feed_eof()
        await t._read_loop()

        for rid, fut in pending.items():
            key, value = answers.get(rid, ("error", None))
            if key == "result":
                assert fut.result() == value
            else:
                cause = json.dumps(value)[:300] if rid in answers else "codex app-server exited"
                assert str(fut.exception()) == cause
        assert [json.loads(w)["id"] for w in proc.stdin.writes] == denied
        assert [t._notes.get_nowait() for _ in range(t._notes.qsize())] == [
            *notes,
            {"method": "error", "params": {}},
        ]
        assert t._pending == {} and t.enabled is False and t._legs["ja"].thread_id is None
        return len(answers), len(notes), len(denied)

    counts = [asyncio.run(scenario()) for _ in range(200)]
    assert all(sum(column) > 200 for column in zip(*counts, strict=True))


@pytest.mark.parametrize(
    "note",
    [
        {"method": "turn/completed", "params": {"turn": 3}},
        {"method": "turn/completed", "params": {"turn": {"status": ["completed"]}}},
        {"method": "item/started", "params": {"item": 3}},
        {"method": "item/completed", "params": {"item": ["agentMessage"]}},
        {"method": "item/agentMessage/delta", "params": {"delta": 3}},
        {"method": "error", "params": {"error": [[]]}},
    ],
)
def test_a_note_malformed_inside_its_params_costs_one_strike(monkeypatch, note):
    """The reader checks a note's envelope alone; what its params hold fails closed in the turn."""

    async def no_abort(*_a):
        return None

    async def scenario():
        reader = asyncio.StreamReader()
        t = live_stt.CodexTranslator()
        t._proc = _FakeProc(reader)  # type: ignore[assignment]
        t.enabled = True
        t._legs["ja"].thread_id = "thread"
        monkeypatch.setattr(t, "_abort_turn", no_abort)
        task = asyncio.create_task(t._read_loop())
        turn = asyncio.create_task(t._translate("こんにちは"))
        await _await_pending(t, 1)
        reader.feed_data(
            _rpc_result(1, {})
            + json.dumps(note).encode()
            + b"\n"
            # The rest of a healthy turn: the malformed note alone decides the outcome.
            + _rpc_note("turn/completed", _COMPLETED)
        )
        assert await asyncio.wait_for(turn, 10) == ""
        assert t._failures == 1 and t.enabled and not task.done()
        task.cancel()

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["timeout", "write"])
def test_failed_control_requests_release_their_pending_slots(monkeypatch, failure):
    async def scenario():
        reader = asyncio.StreamReader()
        proc = _FakeProc(reader)
        t = live_stt.CodexTranslator()
        t._proc = proc  # type: ignore[assignment]
        t._reader_task = asyncio.create_task(t._read_loop())

        def broken_write(_data):
            raise OSError("closed pipe")

        try:
            for _ in range(3):
                if failure == "timeout":
                    rid = t._next_id + 1
                    request = asyncio.create_task(t._new_thread())
                    await _await_pending(t, rid)
                    with pytest.raises(TimeoutError):
                        await asyncio.wait_for(request, 0)
                else:
                    with monkeypatch.context() as patch:
                        patch.setattr(proc.stdin, "write", broken_write)
                        with pytest.raises(OSError, match="closed pipe"):
                            await t._new_thread()
            # Unanswered requests must not survive independent successful traffic.
            fresh = asyncio.create_task(t._new_thread())
            await _await_pending(t, 4)
            reader.feed_data(
                _rpc_result(
                    4,
                    {
                        "thread": {"id": "fresh"},
                        "serviceTier": live_stt.TRANSLATE_SERVICE_TIER,
                        "isolatedDynamicTools": True,
                    },
                )
            )
            assert await asyncio.wait_for(fresh, 30) == "fresh"
            assert t._pending == {}, "failed RPC futures remain retained after later success"
        finally:
            await t.close()

    asyncio.run(scenario())


def test_turn_wakes_on_eof_under_timeout():
    # T8.3: codex dies after turn/start resolves but before turn/completed, so
    # the turn is parked on _notes.get() with no pending request to fail. The
    # EOF sentinel must wake it; without it the collect loop blocks until the
    # outer TRANSLATE_TIMEOUT_S (15 s). A 2 s bound proves "prompt".
    async def scenario():
        reader = asyncio.StreamReader()
        t = live_stt.CodexTranslator()
        t._proc = _FakeProc(reader)  # type: ignore[assignment]
        t._legs["ja"].thread_id = "thread-1"
        t.enabled = True

        reader_task = asyncio.create_task(t._read_loop())
        turn_task = asyncio.create_task(t._turn("テスト"))

        for _ in range(50):  # let _turn issue turn/start
            await asyncio.sleep(0)
            if t._pending:
                break
        assert t._pending, "turn/start was never issued"
        next(iter(t._pending.values())).set_result({})  # advance into collect loop

        reader.feed_eof()  # codex dies mid-turn
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(turn_task, timeout=30.0)
        assert t.enabled is False
        await reader_task

    asyncio.run(scenario())


def test_translate_degrades_to_ja_only_on_eof_under_timeout():
    # End-to-end of T8.3 (the wake test above stops at _turn raising). Drive the
    # public _translate: resolve turn/start through _read_loop the production
    # way, then kill the server mid-turn. _translate must catch, degrade the
    # block to "" (source-only), bump _failures, and flip the session off -- all well
    # under TRANSLATE_TIMEOUT_S (15 s). A 2 s bound proves "prompt".
    async def scenario():
        reader = asyncio.StreamReader()
        proc = _FakeProc(reader)
        t = live_stt.CodexTranslator()
        t._proc = proc  # type: ignore[assignment]
        t._legs["ja"].thread_id = "thread-1"
        t.enabled = True

        reader_task = asyncio.create_task(t._read_loop())
        translate_task = asyncio.create_task(t._translate("テスト"))

        await _await_pending(t, 1)  # turn/start is the first request id
        reader.feed_data(_rpc_result(1, {}))  # resolve via the reader, not set_result
        proc.returncode = 0  # server is dead -> _abort_turn early-returns
        reader.feed_eof()  # codex dies mid-turn

        en = await asyncio.wait_for(translate_task, timeout=10.0)
        assert en == ""  # source-only block, not a hang
        assert t.enabled is False  # session degraded
        assert t._failures == 1
        await reader_task

    asyncio.run(scenario())


def test_graceful_close_enqueues_no_sentinel():
    # The flip side of T8.3: close() cancels _reader_task mid-readline, raising
    # CancelledError that escapes the (ValueError, OSError) catch -> EOF cleanup
    # is never reached, so a clean shutdown enqueues no spurious wake sentinel.
    async def scenario():
        reader = asyncio.StreamReader()
        t = live_stt.CodexTranslator()
        t._proc = _FakeProc(reader)  # type: ignore[assignment]
        t.enabled = True
        t._reader_task = asyncio.create_task(t._read_loop())
        for _ in range(10):  # let the read loop park on readline()
            await asyncio.sleep(0)

        await t.close()
        try:
            await t._reader_task
        except asyncio.CancelledError:
            pass
        assert t._reader_task.cancelled()
        assert t._notes.empty()

    asyncio.run(scenario())


def test_eof_logs_once_and_disables(caplog):
    # T8.5: an idle-gap EOF must log exactly one enabled->disabled transition.
    async def scenario():
        reader = asyncio.StreamReader()
        t = live_stt.CodexTranslator()
        t._proc = _FakeProc(reader)  # type: ignore[assignment]
        t.enabled = True
        reader.feed_eof()
        with caplog.at_level(logging.ERROR, logger="live_stt"):
            await t._read_loop()
        assert t.enabled is False
        errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert len(errors) == 1
        assert "source-only" in errors[0].getMessage()

    asyncio.run(scenario())


# --- P-015: the saved transcript must name a degrade, not just lack EN lines --


def _marker_lines(path: Path) -> list[str]:
    """Transcript lines that are neither JA nor EN, i.e. the degrade markers."""
    return [ln for ln in path.read_text(encoding="utf-8").splitlines() if " -- " in ln]


def test_the_three_strike_degrade_marks_the_transcript_once(tmp_path):
    # Session 1 went source-only at n=194 and ran 47 more turns with no TGT line and no
    # recorded cause; which of the two paths fired was recovered only by reading
    # the JA text. The marker must name the path, land once, and never repeat
    # afterwards — a marker per later caption would bury the transcript it saves.
    async def scenario():
        transcript = live_stt.TranscriptFile(tmp_path / "session.txt")
        t = live_stt.CodexTranslator(output_file=transcript)
        t.enabled = True
        t._proc = None  # _abort_turn early-returns -> no interrupt write needed

        async def timeout(_ja):
            raise TimeoutError  # what asyncio.wait_for raises around a stalled turn

        t._turn = timeout  # type: ignore[assignment]
        for _ in range(live_stt.TRANSLATE_MAX_FAILURES):
            assert await t._translate("テスト") == ""
        assert t.enabled is False
        for _ in range(3):  # every later caption after the flip
            assert await t._translate("テスト") == ""
        transcript.close()

    asyncio.run(scenario())
    markers = _marker_lines(tmp_path / "session.txt")
    assert len(markers) == 1
    assert markers[0].startswith("[")  # same timestamped shape as a SRC/TGT line
    assert "] -- translation disabled: " in markers[0]  # but outside their grammar
    assert f"{live_stt.TRANSLATE_MAX_FAILURES} consecutive failures" in markers[0]
    assert "TimeoutError" in markers[0]  # which path AND what failed


def test_the_eof_degrade_marks_the_transcript_once(tmp_path):
    # EOF disables an idle leg too. Feeding EOF twice proves the marker tracks
    # the enabled->disabled TRANSITION rather than the
    # event, so a second cleanup pass cannot re-mark a session already degraded.
    async def scenario():
        transcript = live_stt.TranscriptFile(tmp_path / "session.txt")
        t = live_stt.CodexTranslator(output_file=transcript)
        t.enabled = True
        for _ in range(2):
            reader = asyncio.StreamReader()
            reader.feed_eof()
            t._proc = _FakeProc(reader)  # type: ignore[assignment]
            await t._read_loop()
        assert t.enabled is False
        transcript.close()

    asyncio.run(scenario())
    markers = _marker_lines(tmp_path / "session.txt")
    assert len(markers) == 1
    assert "translation disabled: codex app-server exited" in markers[0]


def test_a_timed_out_turn_logs_the_cause_it_used_to_swallow(caplog, monkeypatch):
    # Session 2's entire stderr record of a lost EN line was `translation failed
    # ()`: TimeoutError carries no message, so %s formatted the cause away and not
    # even the word "timeout" survived. A real wait_for timeout here, so the test
    # locks the rendering of the exception production actually raises.
    async def scenario():
        t = live_stt.CodexTranslator()
        t.enabled = True
        t._proc = None

        async def hang(_ja):
            await asyncio.sleep(3600)

        t._turn = hang  # type: ignore[assignment]
        monkeypatch.setattr(live_stt, "TRANSLATE_TIMEOUT_S", 0.01)
        with caplog.at_level(logging.WARNING, logger="live_stt"):
            assert await t._translate("テスト") == ""
        assert t.enabled is True  # one block lost, the session survives

    asyncio.run(scenario())
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "TimeoutError" in warnings[0].getMessage()


def test_the_app_server_is_spawned_detached_from_the_terminal(monkeypatch):
    # Ctrl+C delivers SIGINT to the terminal's whole FOREGROUND PROCESS GROUP.
    # A same-group app-server dies on it, and it dies before run()'s drain
    # reaches the last caption -- so the final EN line is lost. Four of seven
    # saved sessions ended exactly that way, the last of them logging
    # `codex app-server exited` two seconds after its final JA. Measured on a
    # real app-server: child returncode -2 in-group against alive detached.
    # Without start_new_session=True this records None.
    recorded: dict = {}

    async def scenario():
        reader = asyncio.StreamReader()
        reader.feed_eof()  # handshake fails at once; the spawn already happened

        async def fake_exec(*_a, **kw):
            recorded.update(kw)
            return _FakeProc(reader)

        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", fake_exec)
        started = await asyncio.wait_for(live_stt.CodexTranslator().start(), timeout=9.0)
        assert started is False

    asyncio.run(scenario())
    assert recorded.get("start_new_session") is True


def test_start_refuses_dead_server_after_warmup(monkeypatch):
    # T8.6: the warm-up turn completes, then the server dies before start()
    # enables (its turn/completed is consumed, the next readline hits EOF). The
    # EOF cleanup runs with enabled still False, so nothing logs and the only
    # trace is a finished reader task. start() must NOT enable over that corpse
    # -- doing so strands every later turn on a turn/start no one resolves until
    # TRANSLATE_TIMEOUT_S. Without the liveness guard this returns True.
    async def scenario():
        reader = asyncio.StreamReader()
        proc = _FakeProc(reader)

        async def fake_exec(*_a, **_k):
            return proc

        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", fake_exec)
        t = live_stt.CodexTranslator()

        async def feeder():
            await _await_pending(t, 1)  # initialize
            reader.feed_data(_rpc_result(1, {}))
            await _await_pending(t, 2)  # thread/start
            reader.feed_data(_rpc_result(2, {"thread": {"id": "th-1"}, **_ISOLATED}))
            await _await_pending(t, 3)  # warm-up turn/start
            # Complete the warm-up turn, then die -- all buffered before the read
            # loop drains, so EOF is processed before start() reaches the guard.
            reader.feed_data(_rpc_result(3, {}))
            reader.feed_data(_rpc_note("item/agentMessage/delta", {"delta": "hi"}))
            reader.feed_data(_rpc_note("turn/completed", _COMPLETED))
            reader.feed_eof()

        feeder_task = asyncio.create_task(feeder())
        ok = await asyncio.wait_for(t.start(), timeout=9.0)
        await feeder_task

        assert ok is False  # refused to enable a dead server
        assert t.enabled is False

    asyncio.run(scenario())


def test_new_thread_requests_service_tier_and_warns_when_not_applied(caplog):
    # Every GPT call rides the thread thread/start opens -- warm-up, each caption,
    # and each ~100-turn rotation -- so the tier is set once, here. Two ways this
    # silently reverts to the account default: the param stops being sent, or the
    # server drops an unrecognized tier (it answers null, never an error). Lock
    # the outgoing request AND the echo check that makes the drop visible.
    async def scenario():
        reader = asyncio.StreamReader()
        t = live_stt.CodexTranslator()
        t._proc = _FakeProc(reader)  # type: ignore[assignment]
        reader_task = asyncio.create_task(t._read_loop())

        async def open_thread(rid: int, echo: dict) -> str:
            async def feeder():
                await _await_pending(t, rid)
                reader.feed_data(_rpc_result(rid, {"thread": {"id": "th-1"}, **_ISOLATED, **echo}))

            feeder_task = asyncio.create_task(feeder())
            tid = await asyncio.wait_for(t._new_thread(), timeout=30.0)
            await feeder_task
            return tid

        with caplog.at_level(logging.WARNING, logger="live_stt"):
            # Applied: the server echoes the tier back -> no warning.
            assert await open_thread(1, {"serviceTier": live_stt.TRANSLATE_SERVICE_TIER}) == "th-1"
            sent = json.loads(t._proc.stdin.writes[0])  # type: ignore[union-attr]
            assert sent["method"] == "thread/start"
            assert sent["params"]["serviceTier"] == live_stt.TRANSLATE_SERVICE_TIER
            assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

            # Dropped: the server reports null -> one warning names the miss.
            assert await open_thread(2, {"serviceTier": None}) == "th-1"

        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1
        assert "service tier" in warnings[0].getMessage()

        reader.feed_eof()
        await reader_task

    asyncio.run(scenario())


def test_glossary_rides_developer_instructions_not_the_turn_text():
    # The turn text is declared translatable input, so a glossary sent there comes
    # back translated instead of obeyed. developerInstructions outranks it.
    ctx = live_stt.SessionContext("神経内科の申し送り")
    for _ in range(live_stt.CONTEXT_TERM_SUPPORT):
        ctx.observe_ja("プレドニンを投与しました")
    t = live_stt.CodexTranslator(ctx)
    instructions = t._instructions()
    assert instructions.startswith(live_stt.TRANSLATOR_INSTRUCTIONS)
    assert "プレドニン" in instructions and "神経内科" in instructions
    assert t._legs["ja"].brief == ""  # rendering is not a successful thread/start


def test_instructions_are_unchanged_without_context():
    t = live_stt.CodexTranslator()
    assert t._instructions() == live_stt.TRANSLATOR_INSTRUCTIONS
    assert t._legs["ja"].brief == ""


def test_new_terms_rotate_the_thread_so_the_glossary_reaches_the_model():
    # Thread scope: a term learned at turn 5 must not wait out TRANSLATE_ROTATE_TURNS.
    async def scenario():
        ctx = live_stt.SessionContext()
        t = live_stt.CodexTranslator(ctx)
        t.enabled = True
        t._legs["ja"].thread_id = "th-1"
        rotations = []

        async def fake_new_thread():
            rotations.append(t._instructions())
            t._legs["ja"].thread_id, t._legs["ja"].brief = "th-2", ctx.translator_brief()
            return "th-2"

        async def fake_turn(ja):
            return "ok"

        t._new_thread = fake_new_thread  # type: ignore[method-assign]
        t._turn = fake_turn  # type: ignore[method-assign]

        assert await t._translate("こんにちは") == "ok"
        assert rotations == []  # empty glossary, nothing to refresh

        for _ in range(live_stt.CONTEXT_TERM_SUPPORT):
            ctx.observe_ja("プレドニンを投与しました")
        assert await t._translate("プレドニンです") == "ok"
        assert len(rotations) == 1 and "プレドニン" in rotations[0]

        assert await t._translate("もう一度") == "ok"
        assert len(rotations) == 1  # unchanged glossary does not rotate again

    asyncio.run(scenario())


# --- M13.1: decline a degenerate caption before it reaches the translator ----


def _runaway(unit: str, span: int) -> str:
    """One leading あ, then `unit` repeated to `span` — the measured shape."""
    return ("あ" + unit * (span // len(unit) + 1))[:span]


def _real_japanese() -> list[str]:
    """Every real Japanese committed in tree: 215 NPU captions, each golden text,
    and the Aozora reference — 10.7 K characters no accelerator can change."""
    trace = json.loads((TESTS / "caption_trace.json").read_text(encoding="utf-8"))
    texts = [c["text"] for c in trace["captions"]]
    goldens = json.loads((TESTS / "replay_goldens.json").read_text(encoding="utf-8"))
    for clips in goldens.values():
        for row in clips.values():
            texts += [seg["text"] for seg in row["segments"]] + [row["ja_ref"]]
    long_form = json.loads((TESTS / "long_form.json").read_text(encoding="utf-8"))
    return texts + [s["reference"]["text"] for s in long_form["sections"].values()]


def test_a_degenerate_caption_never_reaches_a_turn():
    # The screen sits in submit(), BEFORE the queue, so a declined caption cannot
    # reach _turn and cannot touch _failures — that placement is the whole unit.
    # Locked with it: the JA-side learner never keys a rendering on a runaway
    # (observe_en runs only on a translated block), and the eviction counter the
    # meter reads as backpressure stays untouched by a content decision.
    async def scenario():
        ctx = live_stt.SessionContext()
        t = live_stt.CodexTranslator(ctx)
        t.enabled = True
        t._legs["ja"].thread_id = "th-1"
        turns, paired = [], []

        async def fake_turn(ja):
            turns.append(ja)
            return "Gon set out for Hyoju's house."

        t._turn = fake_turn  # type: ignore[assignment]
        ctx.observe_en = lambda ja, en: paired.append(ja)  # type: ignore[method-assign]

        real = "ごんは兵十のうちへ出かけました。"
        t.submit(1, real)
        t.submit(2, _runaway("は", 480))

        assert t.queue.qsize() == 1  # only the ordinary caption was enqueued
        assert t.degenerate_captions == 1
        assert t.dropped_translations == 0  # a content decision, never backpressure

        t.submit_sentinel()
        await t.run()

        assert turns == [real]  # the runaway never entered a turn
        assert paired == [real]  # nor observe_en (D-015)

    asyncio.run(scenario())


def test_a_runaway_streak_leaves_the_translation_leg_alive():
    # What killed session 1: n=195/196/197 were three consecutive runaways, so
    # three consecutive TimeoutErrors hit TRANSLATE_MAX_FAILURES and the last 47
    # turns of a 41-minute session were source-only. Declining ahead of the queue
    # means a streak of any length costs no strike at all.
    t = live_stt.CodexTranslator()
    t.enabled = True
    streak = live_stt.TRANSLATE_MAX_FAILURES + 1

    for seq in range(streak):
        t.submit(seq, _runaway("次は、", 444))

    assert t.queue.empty()
    assert t.enabled is True
    assert t._failures == 0
    assert t.degenerate_captions == streak


def test_a_declined_caption_names_its_reason_once(caplog):
    # The JA line still prints and is still saved (the caption is evidence of what
    # was heard), so the missing EN needs a reason on stderr — session 2's whole
    # stderr was one `translation failed ()`, an empty TimeoutError str().
    t = live_stt.CodexTranslator()
    t.enabled = True

    with caplog.at_level(logging.WARNING, logger="live_stt"):
        t.submit(43, _runaway("は", 890))

    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "43" in message  # which caption lost its EN line
    assert "889 of 890" in message  # and how much of it was one repeated unit


@pytest.mark.parametrize(
    "unit,span",
    [
        ("は", 120),  # smallest measured stall: 30 s bound, fresh thread per turn
        ("は", 240),
        ("は", 480),
        ("中央の", 480),
        ("クラブの", 480),
        ("アーメンの", 480),
        ("は", 890),  # session 2 n=43, the observed maximum caption
        ("次は、", 444),  # session 1 n=196, first of the three that killed the leg
        ("中央の", 333),  # session 2 n=22
        # The three the 8-character bound let through, each measured live and
        # each an escape only because its unit is longer than the old bound.
        ("いい音があるので、", 664),  # session 6 n=263, x68 — reached the translator
        ("キーパーソースになります", 53),  # session 5 n=114, x4 — the shortest true loop
        ("、彼女の人にとってもらえず", 443),  # session 1 n=227, x33 — hit max_length
    ],
)
def test_every_caption_measured_to_stall_the_translator_is_declined(unit, span):
    assert live_stt.repeat_span(_runaway(unit, span)) >= live_stt.CAPTION_REPEAT_MAX_CHARS


def test_the_screen_flags_no_real_caption():
    # The false-positive side, hardware-free and rerunnable from committed state.
    # Widening the unit bound to 13 raises the longest surviving repetition in
    # tree from 8 (ポンポンポンポン, an onomatopoeia the story itself uses) to 18 —
    # a speaker saying a 9-character phrase twice, which is what the bound now
    # reaches. It survives with better than a 2x margin, and nothing else moves.
    spans = {text: live_stt.repeat_span(text) for text in _real_japanese()}
    longest = max(spans, key=lambda t: spans[t])

    assert spans[longest] == 18
    assert "、うなぎが食べたい、うなぎが食べたい" in longest  # said twice, not looped
    assert not [t for t, s in spans.items() if s >= live_stt.CAPTION_REPEAT_MAX_CHARS]


def test_the_threshold_is_a_boundary_and_the_unit_bound_is_real():
    # Two constants decide every verdict above, so pin each at its own edge.
    # A unit longer than CAPTION_REPEAT_UNIT_CHARS is a repeated PHRASE — a
    # speaker saying the same thing twice — while a decode loop repeats something
    # short, so the bound is what keeps a person out of the screen.
    limit = live_stt.CAPTION_REPEAT_MAX_CHARS
    unit = live_stt.CAPTION_REPEAT_UNIT_CHARS
    distinct = "あいうえおかきくけこさしすせそ"  # >unit characters, none repeating
    assert len(distinct) > unit

    assert live_stt.repeat_span("ごんは兵十のうちへ出かけました。") == 0  # a span, not a length
    assert live_stt.repeat_span("あ" * (limit - 1)) == limit - 1
    assert live_stt.repeat_span("あ" * limit) == limit
    assert live_stt.repeat_span(distinct[:unit] * 4) >= limit
    assert live_stt.repeat_span(distinct[: unit + 1] * 4) == 0  # one character wider, invisible


def test_a_phrase_said_three_times_survives_at_every_size_the_screen_scans():
    # What the bound is FOR, stated as the invariant rather than as a number: a
    # drop needs ceil(limit/size) repeats, so the widest unit must still take
    # four. 13 is the last bound that does (3x13=39), which is why widening
    # stopped there — at 14 a tripled phrase drops, and a live caption shows the
    # shape (完全にどころから…x2 followed by a unique third sentence).
    # This also FLOORS CAPTION_REPEAT_MAX_CHARS at 40 and is what closed the
    # false-negative row: adjudicating 1409 live captions put the admissible
    # band at 31..36, which this invariant excludes whole (asr-pipeline.md).
    unit = live_stt.CAPTION_REPEAT_UNIT_CHARS

    assert unit * 3 < live_stt.CAPTION_REPEAT_MAX_CHARS
    for size in range(1, unit + 1):
        phrase = ("あいうえおかきくけこさしすせそたちつてと" * 2)[:size]
        assert live_stt.repeat_span(phrase * 3) < live_stt.CAPTION_REPEAT_MAX_CHARS


def test_both_screens_read_one_bound(caplog):
    # The publication screen and the translator backstop are two sites deciding
    # one question, so they share repeat_span rather than each carrying a copy —
    # a caption caught at publication must also be declined if it ever reaches
    # the queue by another route.
    escape = _runaway("いい音があるので、", 612)  # session 6 n=263
    t = live_stt.CodexTranslator()
    t.enabled = True

    with caplog.at_level(logging.WARNING, logger="live_stt"):
        t.submit(263, escape)

    assert live_stt.caption_defect(escape)
    assert t.degenerate_captions == 1
    assert t.queue.empty()


# --- M14.2: respawn the EN leg after the app-server exits --------------------


class _Codex:
    """A `codex app-server` factory for create_subprocess_exec: one fresh
    _FakeProc per spawn, so a test can count spawns and script each server."""

    def __init__(self, missing: bool = False):
        self.procs: list[_FakeProc] = []
        self.missing = missing

    async def exec(self, *_a, **_k):
        if self.missing:
            raise FileNotFoundError("codex")
        self.procs.append(_FakeProc(asyncio.StreamReader()))
        return self.procs[-1]


async def _await_spawn(codex: _Codex, n: int, spins: int = 4000) -> _FakeProc:
    """Yield until spawn `n` (1-based) exists and return its process."""
    for _ in range(spins):
        await asyncio.sleep(0)
        if len(codex.procs) >= n:
            return codex.procs[n - 1]
    raise AssertionError(f"spawn {n} never happened ({len(codex.procs)} so far)")


async def _answer(t: live_stt.CodexTranslator, reader, result: dict, after: int) -> int:
    """Answer the next request issued after id `after`, through _read_loop.

    Ids keep incrementing across a respawn, so tests chain on the returned id
    rather than naming ids that shift the moment a handshake gains a step.
    """
    for _ in range(4000):
        await asyncio.sleep(0)
        new = [r for r in t._pending if r > after]
        if new:
            rid = min(new)
            reader.feed_data(_rpc_result(rid, result))
            return rid
    raise AssertionError(f"no request was issued after id {after}")


async def _serve_start(t: live_stt.CodexTranslator, proc: _FakeProc, warmup: bool = True) -> int:
    """Answer the three requests start() issues; `warmup=False` fails the turn."""
    reader = proc.stdout
    rid = await _answer(t, reader, {}, 0)  # initialize
    tier = live_stt.TRANSLATE_SERVICE_TIER
    thread = {"thread": {"id": f"th-{rid}"}, "serviceTier": tier, **_ISOLATED}
    rid = await _answer(t, reader, thread, rid)
    rid = await _answer(t, reader, {}, rid)  # warm-up turn/start
    reader.feed_data(_rpc_note("turn/completed" if warmup else "error", _COMPLETED))
    return rid


async def _live_leg(t: live_stt.CodexTranslator, codex: _Codex) -> _FakeProc:
    """Bring the leg up against spawn 1 and return its process."""
    starter = asyncio.create_task(t.start())
    await _serve_start(t, await _await_spawn(codex, 1))
    assert await asyncio.wait_for(starter, timeout=30.0) is True
    return codex.procs[0]


@pytest.mark.parametrize("cancel_at", [1, 2, 3])
def test_cancelling_start_reaps_its_detached_process(monkeypatch, cancel_at):
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        starter = asyncio.create_task(t.start())
        proc = await _await_spawn(codex, 1)
        await _await_pending(t, 1)
        if cancel_at >= 2:
            proc.stdout.feed_data(_rpc_result(1, {}))
            await _await_pending(t, 2)
        if cancel_at == 3:
            proc.stdout.feed_data(_rpc_result(2, {"thread": {"id": "thread-1"}, **_ISOLATED}))
            await _await_pending(t, 3)
        starter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await starter
        try:
            assert proc.stdin.closed, "cancelled start left detached app-server stdin open"
            assert proc.returncode is not None
            assert t._reader_task is not None and t._reader_task.done()
            assert not t.enabled
            assert not t._closing  # startup cleanup must not consume the shutdown latch
        finally:
            await t.close()

    asyncio.run(scenario())


async def _kill(t: live_stt.CodexTranslator, proc: _FakeProc):
    """The session-6 death: the app-server exits, leaving nothing to probe."""
    proc.stdout.feed_eof()
    assert t._reader_task is not None
    await t._reader_task
    assert t.enabled is False


def test_an_exited_app_server_is_respawned_and_the_leg_re_enables(tmp_path, monkeypatch):
    # M14.2(a)+(e). Session 6 lost translation at 14:38:49 on `codex app-server
    # exited` and ran source-only to the end; the process is gone, so a re-probe has
    # nothing to talk to and only a new subprocess recovers. The transcript must
    # record the recovery too -- one carrying the disable marker alone reads as
    # source-only from that point while TGT lines resume below it.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        transcript = live_stt.TranscriptFile(tmp_path / "session.txt")
        t = live_stt.CodexTranslator(output_file=transcript)
        await _kill(t, await _live_leg(t, codex))

        run_task = asyncio.create_task(t.run())
        t.submit(7, "こんにちは。")  # the caption that finds the leg dead
        second = await _await_spawn(codex, 2)
        rid = await _serve_start(t, second)
        rid = await _answer(t, second.stdout, {}, rid)  # the caption's own turn
        item = {"item": {"type": "agentMessage", "text": "Hello."}}
        second.stdout.feed_data(_rpc_note("item/completed", item))
        second.stdout.feed_data(_rpc_note("turn/completed", _COMPLETED))

        t.submit_sentinel()
        await asyncio.wait_for(run_task, timeout=30.0)
        assert t.enabled is True  # the leg is back, not merely alive
        assert len(codex.procs) == 2  # exactly one respawn
        transcript.close()

    asyncio.run(scenario())
    body = (tmp_path / "session.txt").read_text(encoding="utf-8").splitlines()
    events = [ln.split("] ", 1)[1] for ln in body]
    assert events[0] == "-- translation disabled: codex app-server exited"
    assert events[1].startswith("-- translation restored: ")
    assert events[2] == "TGT 7: Hello."  # the caption that paid for the respawn


def test_a_leg_that_did_not_start_translates_once_codex_answers(tmp_path, monkeypatch):
    # The network that comes up a minute after live-stt does: startup's handshake fails,
    # the first caption finds the leg down, the second finds codex answering.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        transcript = live_stt.TranscriptFile(tmp_path / "session.txt")
        t = live_stt.CodexTranslator(output_file=transcript)
        starter = asyncio.create_task(t.start())
        await _serve_start(t, await _await_spawn(codex, 1), warmup=False)
        assert await asyncio.wait_for(starter, timeout=3.0) is False
        assert not (tmp_path / "session.txt").exists()  # a silent session leaves no file

        run_task = asyncio.create_task(t.run())
        live_stt.publish_source(1, "一です。", "ja", False, transcript, t)
        await _serve_start(t, await _await_spawn(codex, 2), warmup=False)
        async with asyncio.timeout(30):
            while t._recover_at == 0.0:
                await asyncio.sleep(0)
        t._recover_at = 0.0  # the backoff itself is locked separately
        live_stt.publish_source(2, "二です。", "ja", False, transcript, t)
        third = await _await_spawn(codex, 3)
        await _answer(t, third.stdout, {}, await _serve_start(t, third))
        item = {"item": {"type": "agentMessage", "text": "Two."}}
        third.stdout.feed_data(_rpc_note("item/completed", item))
        third.stdout.feed_data(_rpc_note("turn/completed", _COMPLETED))
        t.submit_sentinel()
        await asyncio.wait_for(run_task, timeout=3.0)
        transcript.close()
        await t.close()

    asyncio.run(scenario())
    path = tmp_path / "session.txt"
    lines = [ln.split("] ", 1)[1] for ln in path.read_text(encoding="utf-8").splitlines()]
    assert lines == [
        "SRC 1: 一です。",
        "-- translation disabled: it did not start",
        "SRC 2: 二です。",
        "-- translation restored: codex app-server respawned (attempt 2)",
        "TGT 2: Two.",
    ]
    # The report reads whole seconds, so the run above is spread over its real ones.
    path.write_text(
        "".join(
            f"[2026-12-25T09:32:{s}+09:00] {ln}\n"
            for s, ln in zip((29, 29, 35, 39, 42), lines, strict=True)
        ),
        encoding="utf-8",
    )
    (row,) = session_report.explain_missing(session_report.read_session(path))
    assert (row["n"], row["why"]) == (1, session_report.DISABLED)


def test_the_respawned_thread_carries_the_glossary_learned_before_the_death(monkeypatch):
    # M14.2(b). A term learned mid-session reaches the model through ONE channel,
    # the thread's developerInstructions, and the thread died with the process.
    # A respawn that did not re-run _instructions would silently un-learn the
    # session while looking healthy.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        ctx = live_stt.SessionContext()
        t = live_stt.CodexTranslator(ctx)
        first = await _live_leg(t, codex)

        def opened(proc: _FakeProc) -> list[dict]:
            sent = [json.loads(w) for w in proc.stdin.writes]
            return [m for m in sent if m.get("method") == "thread/start"]

        # 標柱 is absent from TRANSLATOR_INSTRUCTIONS, so its presence below can
        # only come from the glossary (プレドニン rides the fixed drug-name line).
        assert "標柱" not in opened(first)[0]["params"]["developerInstructions"]

        for _ in range(live_stt.CONTEXT_TERM_SUPPORT):  # learned while the leg was up
            ctx.observe_ja("標柱が見えました")
        await _kill(t, first)

        respawn = asyncio.create_task(t._recover())
        second = await _await_spawn(codex, 2)
        await _serve_start(t, second)
        assert await asyncio.wait_for(respawn, timeout=30.0) is True

        assert len(opened(second)) == 1
        assert "標柱" in opened(second)[0]["params"]["developerInstructions"]
        assert t._legs["ja"].brief == ctx.translator_brief()  # and the rotation check agrees

    asyncio.run(scenario())


def test_a_stale_wake_sentinel_cannot_fail_the_respawn(monkeypatch):
    # The EOF cleanup enqueues one {method:error} wake sentinel (T8.3) and it is
    # still in _notes when recovery starts, so the respawn's warm-up turn collects
    # THAT instead of its own turn/completed and raises. Measured against a real
    # codex app-server: `init failed (RuntimeError: {})` in 0.41 s, a healthy
    # server thrown away. _notes must be drained before the handshake.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        await _kill(t, await _live_leg(t, codex))
        assert t._notes.qsize() == 1  # the stale sentinel is the whole hazard

        respawn = asyncio.create_task(t._recover())
        await _serve_start(t, await _await_spawn(codex, 2))
        assert await asyncio.wait_for(respawn, timeout=30.0) is True
        assert t.enabled is True

    asyncio.run(scenario())


def test_a_codex_that_keeps_failing_is_still_respawned(monkeypatch):
    # User ruling 12-24: a leg is retried for the whole session, since the outage that
    # keeps it down has no known length. Ten dead handshakes in a row, then a good one.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        await _kill(t, await _live_leg(t, codex))

        for attempt in range(1, 11):
            t._recover_at = 0.0  # the backoff itself is locked separately
            respawn = asyncio.create_task(t._recover())
            await _serve_start(t, await _await_spawn(codex, attempt + 1), warmup=False)
            assert await asyncio.wait_for(respawn, timeout=9.0) is False
            assert t._recoverable() is True

        t.submit(1, "こんにちは。")  # captions still queue: they are what drives the retry
        assert t.queue.qsize() == 1

        t._recover_at = 0.0
        respawn = asyncio.create_task(t._recover())
        await _serve_start(t, await _await_spawn(codex, 12))
        assert await asyncio.wait_for(respawn, timeout=30.0) is True
        assert t.enabled is True

    asyncio.run(scenario())


def test_a_failed_respawn_backs_off_before_the_next(monkeypatch):
    # M14.2(c), the other half: without a cooldown every caption arriving behind a
    # dead codex pays a full handshake, so a broken leg would cost more latency
    # than the degrade it is repairing. The wait doubles, so a leg that stays down
    # is probed logarithmically rather than per caption.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        await _kill(t, await _live_leg(t, codex))
        assert t._recover_at == 0.0  # the first attempt is immediate

        respawn = asyncio.create_task(t._recover())
        await _serve_start(t, await _await_spawn(codex, 2), warmup=False)
        assert await asyncio.wait_for(respawn, timeout=9.0) is False

        assert t._recover_at > time.monotonic()  # a deadline, not a free retry
        assert t._recover_wait == live_stt.TRANSLATE_RECOVERY_WAIT_S * 2
        assert await t._recover() is False  # inside the cooldown
        assert len(codex.procs) == 2  # and it spawned nothing
        assert t._recoveries == 1  # a skipped attempt is no attempt

    asyncio.run(scenario())


def test_a_missing_codex_binary_ends_recovery_after_one_attempt(monkeypatch, caplog):
    # M14.2(d). codex uninstalled or upgraded out from under a live session is not
    # a transient: there is nothing to come back to, so it must not be rediscovered
    # every minute of the session. start() assigns _proc only once the exec
    # succeeds, which is what separates a missing binary from a failed handshake.
    async def scenario():
        codex = _Codex(missing=True)
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        t._proc = _FakeProc(asyncio.StreamReader())  # type: ignore[assignment]
        with caplog.at_level(logging.ERROR, logger="live_stt"):
            assert await t._recover() is False
            assert t._recoverable() is False  # permanent, unlike every other failure
            t._recover_at = 0.0
            assert await t._recover() is False

    asyncio.run(scenario())
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1 and "codex" in errors[0].getMessage()


def test_the_shutdown_sentinel_stops_recovery(monkeypatch):
    # M14.2(f). The drain window between submit_sentinel() and close() is the one
    # place run() is alive with recovery armed: a caption queued just before the
    # Ctrl+C would spend a full handshake on a session that is ending, and close()
    # would then kill the process it had just started.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        await _kill(t, await _live_leg(t, codex))

        t.submit(1, "こんにちは。")  # queued while recovery was still armed
        assert t.queue.qsize() == 1
        t.submit_sentinel()  # Ctrl+C / SIGHUP: no more captions are coming
        await asyncio.wait_for(t.run(), timeout=30.0)
        assert len(codex.procs) == 1  # the queued caption started no respawn

    asyncio.run(scenario())


def test_close_stops_recovery(monkeypatch):
    # M14.2(f), the other latch, proved on its own: close() is the teardown
    # primitive and a caller that reaches it without the sentinel -- any path but
    # run_session's -- must still leave nothing able to spawn codex afterwards.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        await _kill(t, await _live_leg(t, codex))
        assert t._recoverable() is True  # armed right up to the close

        await t.close()

        assert t._recoverable() is False
        t._recover_at = 0.0
        assert await t._recover() is False
        assert len(codex.procs) == 1

    asyncio.run(scenario())


def test_the_respawned_leg_starts_with_a_clean_strike_count(monkeypatch):
    # Carrying strikes makes a recovered leg one failure from disabling again;
    # a carried turn count rotates the fresh
    # thread before it has served TRANSLATE_ROTATE_TURNS turns. A new process and
    # a new thread start their own counters.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        await _kill(t, await _live_leg(t, codex))
        t._failures = live_stt.TRANSLATE_MAX_FAILURES - 1
        t._legs["ja"].turns = live_stt.TRANSLATE_ROTATE_TURNS - 3

        respawn = asyncio.create_task(t._recover())
        await _serve_start(t, await _await_spawn(codex, 2))
        assert await asyncio.wait_for(respawn, timeout=30.0) is True
        assert t._failures == 0
        assert t._legs["ja"].turns == 0

    asyncio.run(scenario())


# --- M14.3: re-probe the EN leg after a transient-failure disable ------------


def _sent(proc: _FakeProc, method: str) -> list[dict]:
    """Every JSON-RPC message of one method the translator wrote to this proc."""
    return [m for m in (json.loads(w) for w in proc.stdin.writes) if m.get("method") == method]


async def _strike_out(t: live_stt.CodexTranslator, proc: _FakeProc):
    """The session-1 death: TRANSLATE_MAX_FAILURES turn failures take the leg
    down while the app-server itself keeps running -- the state a probe is for.

    Driven through the real _translate/_turn/error-note path, with _abort_turn
    stubbed to its no-op shape: its 1 s drain wait is real time in a fast suite,
    and what it drains is locked by the tests above.
    """

    async def no_wait():
        return

    t._abort_turn = no_wait  # type: ignore[assignment]
    for _ in range(live_stt.TRANSLATE_MAX_FAILURES):
        turn = asyncio.create_task(t._translate("失敗する。"))
        await _answer(t, proc.stdout, {}, 0)  # turn/start; nothing else is pending
        proc.stdout.feed_data(_rpc_note("error", {}))
        assert await asyncio.wait_for(turn, timeout=10.0) == ""
    assert t.enabled is False
    assert t._alive()  # the server outlived the turns: this is not the EOF path


async def _serve_probe(t: live_stt.CodexTranslator, proc: _FakeProc, healthy: bool = True) -> int:
    """Answer the two requests a probe issues; `healthy=False` fails its turn."""
    tier = live_stt.TRANSLATE_SERVICE_TIER
    thread = {"thread": {"id": "th-probe"}, "serviceTier": tier, **_ISOLATED}
    rid = await _answer(t, proc.stdout, thread, 0)  # nothing else is pending
    rid = await _answer(t, proc.stdout, {}, rid)  # the probe turn/start
    proc.stdout.feed_data(_rpc_note("turn/completed" if healthy else "error", _COMPLETED))
    return rid


def test_a_three_strike_disable_is_probed_on_the_surviving_server(tmp_path, monkeypatch):
    # M14.3(a)+(b)+(e). Session 1 lost translation at n=194 to three consecutive
    # runaway captions, yet single runaways at n=130 and n=138 translated fine --
    # so what disabled the leg was transient and the app-server is still there.
    # Recovery must therefore re-qualify THAT server: respawning would spend
    # 4.8 s throwing away a healthy one. The transcript records the re-enable in
    # order, or a saved session reads source-only while TGT lines resume below it.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        transcript = live_stt.TranscriptFile(tmp_path / "session.txt")
        t = live_stt.CodexTranslator(output_file=transcript)
        proc = await _live_leg(t, codex)
        await _strike_out(t, proc)

        run_task = asyncio.create_task(t.run())
        t.submit(9, "こんにちは。")  # the caption that finds the leg disabled
        rid = await _serve_probe(t, proc)
        rid = await _answer(t, proc.stdout, {}, rid)  # the caption's own turn
        item = {"item": {"type": "agentMessage", "text": "Hello."}}
        proc.stdout.feed_data(_rpc_note("item/completed", item))
        proc.stdout.feed_data(_rpc_note("turn/completed", _COMPLETED))

        t.submit_sentinel()
        await asyncio.wait_for(run_task, timeout=30.0)
        assert t.enabled is True
        assert len(codex.procs) == 1  # the healthy app-server was not replaced
        transcript.close()

    asyncio.run(scenario())
    body = (tmp_path / "session.txt").read_text(encoding="utf-8").splitlines()
    events = [ln.split("] ", 1)[1] for ln in body]
    assert events[0] == "-- translation disabled: 3 consecutive failures (RuntimeError: {})"
    assert events[1].startswith("-- translation restored: codex app-server probed")
    assert events[2] == "TGT 9: Hello."  # the caption that paid for the probe


def test_recovery_routes_on_the_surviving_process_not_on_the_trigger(monkeypatch):
    # M14.3(b). One entry point, two arms, and _alive() is the whole
    # discriminator -- which is what keeps the second trigger from growing a
    # second mechanism with its own backoff and markers to keep in step.
    # Preserve the usable pair on the probe arm. An unusable pair must be retired
    # before respawn replaces either handle; abandoning a reader lets its later
    # EOF disable the replacement leg.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        proc = await _live_leg(t, codex)
        reader = t._reader_task
        await _strike_out(t, proc)

        probe = asyncio.create_task(t._recover())
        await _serve_probe(t, proc)
        assert await asyncio.wait_for(probe, timeout=30.0) is True
        assert len(codex.procs) == 1  # alive -> probed
        assert t._proc is proc and t._reader_task is reader  # kept, not abandoned

        await _kill(t, proc)
        t._recover_at = 0.0
        respawn = asyncio.create_task(t._recover())
        await _serve_start(t, await _await_spawn(codex, 2))
        assert await asyncio.wait_for(respawn, timeout=30.0) is True
        assert len(codex.procs) == 2  # dead -> respawned

        assert t._recoveries == 2  # and both arms count on one attempt number

    asyncio.run(scenario())


def test_the_probe_opens_a_fresh_thread_carrying_the_current_glossary(monkeypatch):
    # A turn/start on a thread whose turn still runs is steered into it, so a
    # probe reusing the thread the strikes left busy would measure that turn and
    # report a healthy server dead (L-026's "poisoned thread", behind an
    # interrupt that lacked its turnId). The fresh thread is also what re-carries
    # the terms learned since startup, since the glossary rides only there.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        ctx = live_stt.SessionContext()
        t = live_stt.CodexTranslator(ctx)
        proc = await _live_leg(t, codex)
        wedged = t._legs["ja"].thread_id
        await _strike_out(t, proc)
        for _ in range(live_stt.CONTEXT_TERM_SUPPORT):  # captions keep learning
            ctx.observe_ja("標柱が見えました")

        probe = asyncio.create_task(t._recover())
        await _serve_probe(t, proc)
        assert await asyncio.wait_for(probe, timeout=30.0) is True

        opened = _sent(proc, "thread/start")
        assert len(opened) == 2 and t._legs["ja"].thread_id != wedged
        assert "標柱" in opened[1]["params"]["developerInstructions"]
        assert t._legs["ja"].brief == ctx.translator_brief()  # and the rotation check agrees
        assert _sent(proc, "turn/start")[-1]["params"]["threadId"] == t._legs["ja"].thread_id

    asyncio.run(scenario())


def test_a_failed_probe_backs_off_before_the_next(monkeypatch):
    # M14.3(a). A server that answers but cannot finish a turn must not be probed
    # once per caption: every attempt costs its caption a turn's latency, so the
    # wait doubles and a leg that stays down is re-probed logarithmically.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        real_sleep = asyncio.sleep
        slept: list[float] = []

        async def record_sleep(delay: float, result=None):
            if delay:
                slept.append(delay)
            return await real_sleep(0, result)

        monkeypatch.setattr(live_stt.asyncio, "sleep", record_sleep)
        monkeypatch.setattr(live_stt.time, "monotonic", lambda: 1000.0)
        t = live_stt.CodexTranslator()
        proc = await _live_leg(t, codex)
        await _strike_out(t, proc)
        del t._abort_turn  # the real one back: this test is what locks its call
        assert t._recover_at == 0.0  # the first attempt is immediate

        probe = asyncio.create_task(t._recover())
        await _serve_probe(t, proc, healthy=False)
        assert await asyncio.wait_for(probe, timeout=9.0) is False
        assert t.enabled is False
        # A probe turn that failed is still running server-side, and an
        # un-interrupted one converts every later turn into a timeout (L-026) --
        # which would make the next probe fail for the previous probe's reason.
        assert len(_sent(proc, "turn/interrupt")) == 1
        assert sum(slept) == pytest.approx(1.0)

        assert t._recover_at > 1000.0  # a deadline, not a free retry
        assert t._recover_wait == live_stt.TRANSLATE_RECOVERY_WAIT_S * 2
        assert await t._recover() is False  # inside the cooldown
        assert len(_sent(proc, "thread/start")) == 2  # and it opened no thread
        assert t._recoveries == 1  # a skipped attempt is no attempt

    asyncio.run(scenario())


def test_a_server_that_keeps_failing_is_still_probed(monkeypatch):
    # The other arm of the same ruling: a network outage looks exactly like a wedged server
    # from here, and the first probe after the uplink returns translates (translation-leg.md).
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        proc = await _live_leg(t, codex)
        await _strike_out(t, proc)

        for _ in range(10):
            t._recover_at = 0.0  # the backoff itself is locked separately
            probe = asyncio.create_task(t._recover())
            await _serve_probe(t, proc, healthy=False)
            assert await asyncio.wait_for(probe, timeout=9.0) is False
            assert t._recoverable() is True

        t._recover_at = 0.0
        probe = asyncio.create_task(t._recover())
        await _serve_probe(t, proc)
        assert await asyncio.wait_for(probe, timeout=30.0) is True
        assert t.enabled is True and len(codex.procs) == 1

    asyncio.run(scenario())


def test_the_recovery_wait_doubles_to_a_minute_and_restarts_after_a_recovery(monkeypatch):
    # Over any run of outcomes: the n-th failure in a row waits min(5 * 2**(n - 1), 60) s, so an
    # outage of any length is retried within a minute of ending, and a recovery starts over.
    async def scenario(rng: random.Random):
        t = live_stt.CodexTranslator()
        now = 1000.0
        monkeypatch.setattr(live_stt.time, "monotonic", lambda: now)
        outcomes: list[bool] = []

        async def attempt(_source=None):
            return outcomes[-1]

        monkeypatch.setattr(t, "_probe", attempt)
        monkeypatch.setattr(t, "_respawn", attempt)
        failed_in_a_row = 0
        for _ in range(40):
            outcomes.append(rng.random() < 0.2)
            assert await t._recover() is outcomes[-1]
            if outcomes[-1]:
                failed_in_a_row = 0  # the clock stands still: the next attempt owes no wait
                continue
            failed_in_a_row += 1
            wait = min(5.0 * 2 ** (failed_in_a_row - 1), 60.0)
            now += wait - 0.01
            before = t._recoveries
            assert await t._recover() is False
            assert t._recoveries == before  # still inside the wait
            now += 0.02

    for seed in range(20):
        asyncio.run(scenario(random.Random(seed)))  # noqa: S311  (a generator, not a secret)


def test_the_probed_leg_starts_with_a_clean_strike_count(monkeypatch):
    # M14.3(d). The probe arm reaches recovery carrying a FULL strike count by
    # construction -- three consecutive failures are what disabled the leg -- so
    # without the reset the very next failure would disable it again, and each
    # probe would cost a whole cooldown to buy one caption. The fresh thread wants
    # its own turn count too: a carried count rotates it early.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        proc = await _live_leg(t, codex)
        t._legs["ja"].turns = live_stt.TRANSLATE_ROTATE_TURNS - 3
        await _strike_out(t, proc)
        assert t._failures == live_stt.TRANSLATE_MAX_FAILURES

        probe = asyncio.create_task(t._recover())
        await _serve_probe(t, proc)
        assert await asyncio.wait_for(probe, timeout=30.0) is True
        assert t._failures == 0
        assert t._legs["ja"].turns == 0

    asyncio.run(scenario())


def test_the_stalled_turns_late_output_cannot_fail_the_probe(monkeypatch):
    # A turn that STALLS rather than errors keeps running server-side: its
    # deltas and its eventual error arrive after _abort_turn has drained, so the
    # queue the probe turn reads from is not empty. The probe would collect that
    # tail instead of its own turn/completed and raise, failing a recovery that
    # had in fact succeeded -- the EOF arm's measured `init failed
    # (RuntimeError: {})` with a live server as the cause.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        proc = await _live_leg(t, codex)
        await _strike_out(t, proc)

        proc.stdout.feed_data(_rpc_note("item/agentMessage/delta", {"delta": "late"}))
        proc.stdout.feed_data(_rpc_note("error", {}))
        for _ in range(200):  # let _read_loop file both notes
            await asyncio.sleep(0)
            if t._notes.qsize() == 2:
                break
        assert t._notes.qsize() == 2  # the tail is the whole hazard

        probe = asyncio.create_task(t._recover())
        await _serve_probe(t, proc)
        assert await asyncio.wait_for(probe, timeout=30.0) is True
        assert t.enabled is True

    asyncio.run(scenario())


def test_a_server_that_dies_under_the_probe_is_respawned_next(monkeypatch):
    # The two triggers compose: a wedged server that then exits must not keep
    # being probed, and nothing tracks which trigger fired -- _alive() is read at
    # each attempt, so the arm follows the process's current state rather than
    # the one that opened recovery.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        proc = await _live_leg(t, codex)
        await _strike_out(t, proc)

        probe = asyncio.create_task(t._recover())
        rid = await _answer(t, proc.stdout, {}, 0)  # thread/start, answered by EOF
        proc.stdout.feed_eof()
        assert await asyncio.wait_for(probe, timeout=9.0) is False
        assert rid not in t._pending  # the EOF failed it, not a timeout
        assert len(codex.procs) == 1

        t._recover_at = 0.0
        respawn = asyncio.create_task(t._recover())
        await _serve_start(t, await _await_spawn(codex, 2))
        assert await asyncio.wait_for(respawn, timeout=30.0) is True
        assert t.enabled is True

    asyncio.run(scenario())


def test_a_server_that_dies_between_the_probe_turn_and_the_enable_stays_off(monkeypatch):
    # T8.6 on the probe path. The probe turn completes, its turn/completed is
    # consumed, and the next readline hits EOF -- so a probe that enabled on the
    # turn alone would hand every later caption to a server that is gone, each
    # one waiting out TRANSLATE_TIMEOUT_S on a request no one will resolve. The
    # enable is guarded by the same liveness read that routes the arms.
    async def scenario():
        codex = _Codex()
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", codex.exec)
        t = live_stt.CodexTranslator()
        proc = await _live_leg(t, codex)
        await _strike_out(t, proc)

        probe = asyncio.create_task(t._recover())
        tier = live_stt.TRANSLATE_SERVICE_TIER
        thread = {"thread": {"id": "th-probe"}, "serviceTier": tier, **_ISOLATED}
        rid = await _answer(t, proc.stdout, thread, 0)
        rid = await _answer(t, proc.stdout, {}, rid)
        # One synchronous burst, so _read_loop has certainly processed the EOF
        # before _probe reads liveness: readline() returns a buffered line
        # without yielding (L-022's deterministic async-EOF technique).
        proc.stdout.feed_data(_rpc_note("turn/completed", _COMPLETED))
        proc.stdout.feed_eof()

        assert await asyncio.wait_for(probe, timeout=9.0) is False
        assert t.enabled is False  # a completed turn is not a live server

    asyncio.run(scenario())
