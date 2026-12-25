"""--level medium: a larger recogniser on the GPU writes the source, the text leg translates it.

Contract (`.claude/rules/levels.md`): the slot is --level best's (`test_levels.py`), so order,
numbers, deadline and the local text behind every piece hold here too. What is this hearer's own:
its answer has no translation, a decode cannot be interrupted, and a text the caption screen
refuses is no failure of the hearer.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import heapq
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import live_stt
from tests.test_language_detector import parse_cli
from tests.test_levels import LOOP, SECOND, _Backend, _run_slot, _slot, _turns
from tests.test_playback import DEFAULT, HARDWARE, PIPEWIRE, _run_session


class _Model:
    """The GPU model by script: a clip is named by its length, an answer may be a held event."""

    made: list[_Model] = []
    script: dict[int, list] = {}
    load_error: Exception | None = None
    on_wait: list[Callable[[], None]] = []

    def __init__(self, model_dir: Path, device: str, cache_dir: Path) -> None:
        if _Model.load_error:
            raise _Model.load_error
        self.args = (model_dir, device, cache_dir)
        self.heard: list[tuple[int, str]] = []
        self.threads: set[str] = set()
        self.made.append(self)

    def transcribe(self, samples: np.ndarray, language: str) -> str:
        self.threads.add(threading.current_thread().name)
        if len(samples) == len(SECOND) and not samples.any():
            return ""  # the probe
        self.heard.append((len(samples), language))
        answers = self.script[len(samples)]
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(answer, tuple):
            held, answer = answer
            for callback in _Model.on_wait:
                callback()
            held.wait()
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def model(monkeypatch, tmp_path: Path) -> type[_Model]:
    monkeypatch.setattr(_Model, "made", [])
    monkeypatch.setattr(_Model, "script", {})
    monkeypatch.setattr(_Model, "load_error", None)
    monkeypatch.setattr(_Model, "on_wait", [])
    monkeypatch.setattr(live_stt, "CohereTranscriber", _Model)
    monkeypatch.setattr(live_stt, "OPENVINO_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(live_stt, "HEAR_FLOOR_S", 0.0)
    return _Model


def _medium(monkeypatch):
    """The slot over the real CohereHearer, started."""
    hearer = live_stt.CohereHearer()
    slot, lines, state = _slot(monkeypatch, hearer)
    slot.level = "medium"
    return hearer, slot, lines, state


def _hear(hearer, slot, pieces) -> None:
    """Start the hearer, then submit (segments, language, held) pieces of 1, 2, … samples."""

    async def scenario() -> None:
        assert await hearer.start()
        task = asyncio.create_task(slot.run())
        for i, (segments, language, held) in enumerate(pieces, 1):
            slot.submit(segments, language, held, SECOND[:i])
        slot.submit_sentinel()
        await asyncio.wait_for(task, 30)
        await slot.close()

    asyncio.run(asyncio.wait_for(scenario(), 120))


def test_the_heard_text_publishes_and_the_text_leg_translates_it(monkeypatch, model) -> None:
    model.script = {1: ["一です。"], 2: ["It is two."], 3: ["三です。"]}
    hearer, slot, lines, state = _medium(monkeypatch)
    pieces = [(["いち。"], "ja", False), (["Is two."], "en", True), ([LOOP], "ja", False)]
    _hear(hearer, slot, pieces)

    assert lines == [
        "-- level: medium",
        "SRC 1: 一です。",
        "SRC 2 <!>: It is two.",
        "SRC 3: 三です。",
    ]
    assert _turns(slot) == [(1, "一です。", "ja"), (2, "It is two.", "en"), (3, "三です。", "ja")]
    assert (state.local_pieces, state.dropped_captions, state.waiting) == (0, 0, "")
    [made] = model.made
    assert made.heard == [(1, "ja"), (2, "en"), (3, "ja")]
    assert made.args[:2] == (live_stt.COHERE_DIR, "GPU")
    assert made.args[2] == live_stt.OPENVINO_CACHE_DIR / "GPU" and made.args[2].is_dir()
    assert all(name.startswith("cohere") for name in made.threads)  # never on the event loop


def test_the_glossary_learns_from_the_heard_text_once(monkeypatch) -> None:
    learned: list[tuple] = []

    class Context:
        def observe_ja(self, text) -> None:
            learned.append((text,))

        def observe_en(self, *pair) -> None:
            learned.append(pair)

    backend = _Backend({1: [("一です。", None)]})
    slot, _, _ = _slot(monkeypatch, backend, context=Context())
    _run_slot(slot, [(["いち。"], "ja", False)])
    assert learned == [("一です。",)]  # the text leg observes its own translations


@pytest.mark.parametrize("answer", ["", "。", LOOP, "You are listening to the news."])
def test_a_text_that_must_not_publish_leaves_the_local_one(monkeypatch, model, answer) -> None:
    model.script = {i: [answer] for i in (1, 2, 3, 4)}
    hearer, slot, lines, state = _medium(monkeypatch)
    _hear(hearer, slot, [(["いち。"], "ja", False)] * 4)

    assert [line for line in lines if line.startswith("SRC")] == [
        f"SRC {i}: いち。" for i in (1, 2, 3, 4)
    ]
    assert state.local_pieces == 4
    # Not one of the four is a strike: the hearer answered.
    assert model.made[0].heard == [(i, "ja") for i in (1, 2, 3, 4)]
    assert "-- hearing disabled" not in lines


def test_a_failing_model_is_switched_off_and_comes_back_on_its_backoff(monkeypatch, model) -> None:
    monkeypatch.setattr(live_stt, "TRANSLATE_RECOVERY_WAIT_S", 0.2)
    now = [0.0]
    monkeypatch.setattr(live_stt.time, "monotonic", lambda: now[0])
    broken = RuntimeError("[GPU] out of resources")
    model.script = {1: [broken], 2: [broken], 3: ["三です。"], 4: ["四です。"]}
    hearer, slot, lines, state = _medium(monkeypatch)
    model_probe = hearer.start
    probes: list[float] = []

    async def scenario() -> None:
        first_probe = asyncio.Event()

        async def probe() -> bool:
            probes.append(now[0])
            first_probe.set()
            return len(probes) > 2 and await model_probe()

        assert await model_probe()
        monkeypatch.setattr(hearer, "start", probe)
        task = asyncio.create_task(slot.run())
        for i in (1, 2):  # asked twice each: three strikes switch it off inside the second
            slot.submit(["局所。"], "ja", False, SECOND[:i])
        await first_probe.wait()
        await slot._recovery[hearer]
        for step, expected in ((0.19, 1), (0.01, 2), (0.39, 2), (0.01, 3)):
            now[0] += step
            slot.submit(["局所。"], "ja", False, SECOND[:3])
            await slot._recovery[hearer]
            assert len(probes) == expected
        assert hearer.enabled
        slot.submit(["局所。"], "ja", False, SECOND[:4])
        slot.submit_sentinel()
        await asyncio.wait_for(task, 30)
        assert (hearer._failures, hearer._recover_wait) == (0, 0.2)  # a heard piece ends it
        await slot.close()

    asyncio.run(asyncio.wait_for(scenario(), 120))
    assert probes[1] - probes[0] == pytest.approx(0.2)
    assert probes[2] - probes[1] == pytest.approx(0.4)
    sources = [line.split(": ")[1] for line in lines if line.startswith("SRC")]
    assert sources[:2] == ["局所。"] * 2 and sources[-1] == "四です。"
    assert lines.index("-- hearing disabled") < lines.index("-- hearing restored")
    assert len(model.made) == 1  # the loaded model outlives its strikes


def test_a_recovery_that_hears_nothing_keeps_its_backoff(monkeypatch, model) -> None:
    """A slow machine answers the probe and fails each piece: the waits must still grow."""
    hearer = live_stt.CohereHearer()

    async def scenario() -> list[float]:
        waits = []
        for _ in range(3):
            hearer._recover_at, hearer._failures = 0.0, 3
            assert await hearer._recover()
            assert hearer._failures == 0
            waits.append(hearer._recover_at - time.monotonic())
        assert not await hearer._recover()  # inside the backoff
        hearer._closing, hearer._recover_at = True, 0.0
        assert not await hearer._recover()
        await hearer.close()
        return waits

    assert asyncio.run(asyncio.wait_for(scenario(), 120)) == pytest.approx(
        [5.0, 10.0, 20.0], abs=0.5
    )


def test_a_decode_that_outlives_its_ask_is_waited_on_not_repeated(monkeypatch, model) -> None:
    monkeypatch.setattr(live_stt, "HEAR_TIMEOUT_S", 30.0)
    monkeypatch.setattr(live_stt, "HEAR_STALL_S", 29.0)
    held = threading.Event()
    model.script = {1: [(held, "一です。")]}
    hearer, slot, lines, _ = _medium(monkeypatch)
    strike = hearer._strike
    real_wait = asyncio.wait
    real_wait_for = asyncio.wait_for
    stalled: list[bool] = []

    async def first_ask_over(e: Exception) -> None:
        held.set()
        await strike(e)

    monkeypatch.setattr(hearer, "_strike", first_ask_over)

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        in_decode = asyncio.Event()
        model.on_wait.append(lambda: loop.call_soon_threadsafe(in_decode.set))

        async def stall_first(awaitable, timeout):
            if timeout == live_stt.HEAR_STALL_S and not stalled:
                stalled.append(True)
                task = asyncio.ensure_future(awaitable)
                entered = asyncio.create_task(in_decode.wait())
                done, _ = await real_wait({task, entered}, return_when=asyncio.FIRST_COMPLETED)
                entered.cancel()
                if task in done:
                    return task.result()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise TimeoutError
            return await real_wait_for(awaitable, timeout)

        monkeypatch.setattr(live_stt.asyncio, "wait_for", stall_first)
        assert await hearer.start()
        task = asyncio.create_task(slot.run())
        slot.submit(["いち。"], "ja", False, SECOND[:1])
        slot.submit_sentinel()
        await real_wait_for(task, 30)
        await slot.close()

    try:
        asyncio.run(real_wait_for(scenario(), 120))
    finally:
        held.set()

    assert held.is_set() and lines[1:] == ["SRC 1: 一です。"]
    assert model.made[0].heard == [(1, "ja")]


def test_a_decode_that_fails_once_is_made_again_and_ends_the_strikes(monkeypatch, model) -> None:
    model.script = {i: [RuntimeError("busy"), f"{i}番です。"] for i in range(1, 6)}
    hearer, slot, lines, state = _medium(monkeypatch)
    _hear(hearer, slot, [(["局所。"], "ja", False)] * 5)

    assert lines[1:] == [f"SRC {i}: {i}番です。" for i in range(1, 6)]
    assert model.made[0].heard == [(i, "ja") for i in range(1, 6) for _ in range(2)]
    assert state.local_pieces == 0


def test_a_gpu_too_slow_for_the_deadline_is_switched_off(monkeypatch, model) -> None:
    """Each decode ends 0.5 s after its line is out, inside its second ask: never a success."""
    now = [100.0]
    monkeypatch.setattr(live_stt.time, "monotonic", lambda: now[0])
    model.script = {i: ["遅い。"] for i in range(1, 6)}
    transcribe, asked_again = model.transcribe, threading.Event()
    hearer, slot, lines, state = _medium(monkeypatch)
    hear, asked = hearer.hear, set()

    async def scenario() -> None:
        loop = asyncio.get_running_loop()

        def slow(self, samples: np.ndarray, language: str) -> str:
            if samples.any():
                now[0] += 7.0  # past the first ask's bound
                loop.call_soon_threadsafe(lambda: None)
                asked_again.wait()
                asked_again.clear()
                now[0] += 5.5  # past the line's deadline
            return transcribe(self, samples, language)

        async def watched(pcm: np.ndarray, language: str, left: float):
            if len(pcm) in asked:
                loop.call_soon(asked_again.set)  # once this ask waits
            asked.add(len(pcm))
            return await hear(pcm, language, left)

        monkeypatch.setattr(model, "transcribe", slow)
        monkeypatch.setattr(hearer, "hear", watched)
        assert await hearer.start()
        task = asyncio.create_task(slot.run())
        for i in range(1, 6):
            slot.submit(["局所。"], "ja", False, SECOND[:i])
            while state.local_pieces < i or slot._busy:
                await asyncio.sleep(0)
        slot.submit_sentinel()
        await asyncio.wait_for(task, 30)
        await slot.close()

    try:
        asyncio.run(asyncio.wait_for(scenario(), 900))
    finally:
        asked_again.set()
    assert asked == {1, 2}, "two pieces cost their wait, the rest go local at once"
    assert "-- hearing disabled" in lines
    assert [line for line in lines if line.startswith("SRC")] == [
        f"SRC {i}: 局所。" for i in range(1, 6)
    ]


def test_a_piece_heard_in_time_ends_the_strikes_and_the_backoff(monkeypatch, model) -> None:
    model.script = {1: ["はい。"]}

    async def scenario() -> None:
        hearer = live_stt.CohereHearer()
        hearer._recover_wait = 60.0
        assert await hearer._recover()
        assert hearer._recover_at > time.monotonic()
        hearer._failures = 2
        assert await hearer.hear(SECOND[:1], "ja", 60.0) == ("はい。", None)
        assert (hearer._failures, hearer._recover_wait) == (0, live_stt.TRANSLATE_RECOVERY_WAIT_S)
        for _ in range(3):
            await hearer._strike(RuntimeError("x"))
        assert not hearer.enabled
        assert await hearer._recover(), "the old minute's wait outlived the piece that ended it"

    asyncio.run(asyncio.wait_for(scenario(), 120))


def test_no_probe_is_spent_on_a_decode_that_still_runs(monkeypatch, model) -> None:
    held = threading.Event()
    model.script = {1: [(held, "一です。")]}

    async def scenario() -> None:
        hearer = live_stt.CohereHearer()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(hearer.hear(SECOND[:1], "ja", 60.0), 0.01)
        before = hearer._recover_at, hearer._recover_wait
        assert not await hearer._recover()
        assert (hearer._recover_at, hearer._recover_wait) == before
        held.set()
        assert hearer._decode is not None
        await hearer._decode
        assert await hearer._recover()

    try:
        asyncio.run(asyncio.wait_for(scenario(), 120))
    finally:
        held.set()


def test_a_failure_nobody_waits_for_is_no_error_of_the_loop(monkeypatch, model) -> None:
    held = threading.Event()
    model.script = {1: [(held, RuntimeError("late"))]}
    errors: list[dict] = []

    async def scenario() -> None:
        asyncio.get_running_loop().set_exception_handler(lambda _, context: errors.append(context))
        hearer = live_stt.CohereHearer()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(hearer.hear(SECOND[:1], "ja", 60.0), 0.01)
        held.set()
        assert hearer._decode is not None
        while not hearer._decode.done():
            await asyncio.sleep(0)
        for thread in threading.enumerate():
            if thread.name == "cohere":
                thread.join()
        hearer._decode = None
        model.script.clear()  # its exception holds the frames that hold the future
        gc.collect()

    try:
        asyncio.run(asyncio.wait_for(scenario(), 120))
    finally:
        held.set()
    assert errors == []


def test_a_decode_that_ends_after_the_session_is_silent(monkeypatch, model) -> None:
    """Its loop is closed: a traceback of that thread would be the last thing on the screen."""
    held, crashes = threading.Event(), []
    model.script = {1: [(held, "一です。")]}
    monkeypatch.setattr(threading, "excepthook", crashes.append)

    async def scenario() -> None:
        hearer = live_stt.CohereHearer()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(hearer.hear(SECOND[:1], "ja", 60.0), 0.01)

    try:
        asyncio.run(asyncio.wait_for(scenario(), 120))
    finally:
        held.set()
    for thread in threading.enumerate():
        if thread.name == "cohere":
            thread.join()
    assert crashes == []


def test_the_wait_after_a_failed_load_counts_from_its_end(monkeypatch, model, caplog) -> None:
    now = [100.0]
    monkeypatch.setattr(live_stt.time, "monotonic", lambda: now[0])

    def load(self, *_args) -> None:
        now[0] += 90.0
        raise RuntimeError("[GPU] cannot allocate")

    monkeypatch.setattr(model, "__init__", load)

    async def scenario() -> None:
        hearer = live_stt.CohereHearer()
        assert not await hearer._recover()
        assert hearer._recover_at == now[0] + live_stt.TRANSLATE_RECOVERY_WAIT_S
        assert "restored" not in caplog.text

    asyncio.run(asyncio.wait_for(scenario(), 900))


def test_a_decode_that_runs_past_its_ask_keeps_its_piece_inside_the_floor(
    monkeypatch, model
) -> None:
    """Less time left than a new answer needs, but this one is on its way: it publishes, and no
    piece after it is refused by a decode that nobody waits for."""
    held = threading.Event()
    model.script = {1: [(held, "一です。")], 2: ["二です。"]}
    monkeypatch.setattr(live_stt, "HEAR_STALL_S", 0.05)
    model.on_wait = [lambda: monkeypatch.setattr(live_stt, "HEAR_FLOOR_S", 60.0)]
    hearer, slot, lines, state = _medium(monkeypatch)
    hear, asked = hearer.hear, []

    async def heard(pcm, language, left):
        asked.append(len(pcm))
        if asked == [1, 1]:
            monkeypatch.setattr(live_stt, "HEAR_FLOOR_S", 0.0)
            held.set()
        return await hear(pcm, language, left)

    monkeypatch.setattr(hearer, "hear", heard)
    try:
        _hear(hearer, slot, [(["いち。"], "ja", False), (["に。"], "ja", False)])
    finally:
        held.set()
    assert lines == ["-- level: medium", "SRC 1: 一です。", "SRC 2: 二です。"]
    assert state.local_pieces == 0


def test_a_hearer_that_strikes_out_after_a_probe_waits_from_there(
    monkeypatch, model, caplog
) -> None:
    """A slow GPU needs longer to strike out than the first waits last."""
    now = [100.0]
    monkeypatch.setattr(live_stt.time, "monotonic", lambda: now[0])
    model.script = {1: ["一です。"]}
    hearer = live_stt.CohereHearer()

    async def strike_out() -> float:
        now[0] += 25.0
        for _ in range(live_stt.TRANSLATE_MAX_FAILURES):
            await hearer._strike(TimeoutError("late"))
        assert not hearer.enabled
        return hearer._recover_at - now[0]

    async def scenario() -> list[float]:
        assert await hearer.start()
        waits = []
        for _ in range(5):
            waits.append(await strike_out())
            if waits[-1] > 0:
                assert not await hearer._recover()
                now[0] = hearer._recover_at
            assert await hearer._recover()
        await hearer.hear(SECOND[:1], "ja", 12.0)
        waits.append(await strike_out())
        return waits

    waits = asyncio.run(asyncio.wait_for(scenario(), 90_000))  # of the fake clock
    assert waits[1:5] == [10.0, 20.0, 40.0, 60.0]
    assert max(waits[0], waits[5]) <= 0  # the first probe after a piece was heard is at once
    restored = [r for r in caplog.records if "hearing restored" in r.getMessage()]
    assert len(restored) == 5  # a shared terminal shows log lines alone


def test_a_load_that_ends_after_the_session_enables_nothing(monkeypatch, model) -> None:
    hearer = live_stt.CohereHearer()

    async def scenario() -> None:
        hearer._closing = True
        assert not await hearer.start()

    asyncio.run(asyncio.wait_for(scenario(), 120))
    assert not hearer.enabled and len(model.made) == 1


def test_a_piece_longer_than_the_model_hears_is_local_and_no_strike(monkeypatch, model) -> None:
    hearer, slot, lines, _ = _medium(monkeypatch)
    strikes: list[Exception] = []

    async def strike(e: Exception) -> None:
        strikes.append(e)

    monkeypatch.setattr(hearer, "_strike", strike)

    async def scenario() -> None:
        assert await hearer.start()
        task = asyncio.create_task(slot.run())
        slot.submit(["いち。"], "ja", False, np.ones(35 * 16000 + 1, np.float32))
        slot.submit_sentinel()
        await asyncio.wait_for(task, 30)
        await slot.close()

    asyncio.run(asyncio.wait_for(scenario(), 120))
    assert lines[1:] == ["SRC 1: いち。", "-- heard locally: 1"]
    assert (strikes, model.made[0].heard) == ([], [])


ROOT = Path(__file__).resolve().parent.parent
HUNG = """
import asyncio, threading, numpy as np, live_stt

class Hung:
    def __init__(self, *_): pass
    def transcribe(self, samples, _language):
        if samples.any():
            print("hearing", flush=True)
            threading.Event().wait()
        return ""

async def main():
    live_stt.CohereTranscriber = Hung
    hearer = live_stt.CohereHearer()
    assert await hearer.start()
    try:
        await asyncio.wait_for(hearer.hear(np.ones(1600, np.float32), "ja", 1.0), 0.5)
    except TimeoutError:
        print("closing", flush=True)
    await hearer.close()

asyncio.run(main())
"""


def test_a_decode_that_never_returns_does_not_hold_the_exit(tmp_path: Path) -> None:
    """The supervisor would kill the session after 15 s and blame the audio backend."""
    done = subprocess.run(
        [sys.executable, "-c", HUNG],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (done.returncode, done.stdout) == (0, "hearing\nclosing\n"), done.stderr


def test_a_hung_decode_costs_each_line_its_deadline_until_the_hearer_is_off(
    monkeypatch, model
) -> None:
    monkeypatch.setattr(live_stt, "HEAR_TIMEOUT_S", 1.0)
    monkeypatch.setattr(live_stt, "HEAR_STALL_S", 0.6)
    held = threading.Event()
    model.script = {i: [(held, "遅い。")] for i in range(1, 9)}
    hearer, slot, lines, state = _medium(monkeypatch)
    real_wait = asyncio.wait
    real_wait_for = asyncio.wait_for
    waits: list[float] = []

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        in_decode = asyncio.Event()
        model.on_wait.append(lambda: loop.call_soon_threadsafe(in_decode.set))
        now = 0.0
        seq = 0
        timers: list[list] = []

        def alarm(delay: float) -> list:
            nonlocal seq
            seq += 1
            entry = [now + max(0.0, delay), seq, asyncio.Event(), True]
            heapq.heappush(timers, entry)
            return entry

        async def virtual_wait_for(awaitable, timeout):
            if timeout is None or timeout > 10:
                return await real_wait_for(awaitable, timeout)
            task = asyncio.ensure_future(awaitable)
            entry = alarm(timeout)
            timer = asyncio.create_task(entry[2].wait())
            done, _ = await real_wait({task, timer}, return_when=asyncio.FIRST_COMPLETED)
            entry[3] = False
            timer.cancel()
            if task in done:
                return task.result()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise TimeoutError

        async def virtual_wait(fs, *, timeout=None, return_when=asyncio.ALL_COMPLETED):
            if timeout is None:
                return await real_wait(fs, return_when=return_when)
            entry = alarm(timeout)
            timer = asyncio.create_task(entry[2].wait())
            done, pending = await real_wait({*fs, timer}, return_when=asyncio.FIRST_COMPLETED)
            entry[3] = False
            timer.cancel()
            done.discard(timer)
            pending.discard(timer)
            return done, pending

        async def advance_until(ready) -> None:
            nonlocal now
            while not ready():
                for _ in range(50):
                    await asyncio.sleep(0)
                    if ready():
                        return
                while timers and not timers[0][3]:
                    heapq.heappop(timers)
                assert timers, "no pending timer to advance"
                deadline, _, fired, _ = heapq.heappop(timers)
                now = max(now, deadline)
                fired.set()

        monkeypatch.setattr(live_stt.time, "monotonic", lambda: now)
        monkeypatch.setattr(live_stt.asyncio, "wait_for", virtual_wait_for)
        monkeypatch.setattr(live_stt.asyncio, "wait", virtual_wait)
        assert await hearer.start()
        task = asyncio.create_task(slot.run())
        for i in range(1, 6):
            began = now
            slot.submit(["局所。"], "ja", False, SECOND[:i])
            if i == 1:
                await in_decode.wait()
            await advance_until(lambda target=i: state.local_pieces >= target)
            waits.append(now - began)
        slot.submit_sentinel()
        await real_wait_for(task, 30)
        await slot.close()
        assert not held.is_set()  # close waits for no decode: held is still blocked

    try:
        asyncio.run(real_wait_for(scenario(), 120))
    finally:
        held.set()
    assert waits[0] == pytest.approx(1.0)
    # The next piece is refused at once, the third strike: from it on no line waits.
    assert waits[1:] == pytest.approx([0.2, 0.0, 0.0, 0.0])
    assert not hearer.enabled and "-- hearing disabled" in lines
    assert model.made[0].heard == [(1, "ja")]  # nothing was queued behind the hung decode


def test_a_model_that_does_not_load_leaves_a_working_session(monkeypatch, model) -> None:
    model.load_error = RuntimeError("[GPU] cannot allocate")
    model.script = {2: ["二です。"]}
    hearer, slot, lines, state = _medium(monkeypatch)

    async def scenario() -> None:
        assert not await hearer.start()
        task = asyncio.create_task(slot.run())
        pub = slot._publish_local
        published = [asyncio.Event(), asyncio.Event()]

        def on_local(piece) -> None:
            pub(piece)
            published[state.local_pieces - 1].set()

        monkeypatch.setattr(slot, "_publish_local", on_local)
        slot.submit(["いち。"], "ja", False, SECOND[:1])
        await published[0].wait()
        await slot._recovery[hearer]
        model.load_error = None  # memory came back
        hearer._recover_at = 0.0
        real_start = hearer.start

        async def start_after_local() -> bool:
            await published[1].wait()
            return await real_start()

        monkeypatch.setattr(hearer, "start", start_after_local)
        slot.submit(["に。"], "ja", False, SECOND[:3])
        await slot._recovery[hearer]
        assert hearer.enabled
        slot.submit(["さん。"], "ja", False, SECOND[:2])
        slot.submit_sentinel()
        await asyncio.wait_for(task, 30)
        await slot.close()

    asyncio.run(asyncio.wait_for(scenario(), 120))
    assert lines == [
        "-- level: medium",
        "-- hearing disabled",
        "SRC 1: いち。",
        "-- heard locally: 1",
        "SRC 2: に。",
        "-- heard locally: 2",
        "-- hearing restored",
        "SRC 3: 二です。",
    ]


# --- the flag ----------------------------------------------------------------------------


@pytest.mark.parametrize("argv", [("--engine", "parakeet"), ("--asr-device", "GPU")])
def test_a_contradictory_medium_fails_at_parse_time(monkeypatch, argv) -> None:
    with pytest.raises(SystemExit) as stop:
        parse_cli(monkeypatch, "--level", "medium", *argv)
    assert stop.value.code == 2


@pytest.mark.parametrize("argv", [("--no-translate",), ("--source-lang", "en"), ("--two-way",)])
def test_medium_only_hears_so_every_translation_choice_stands(monkeypatch, argv) -> None:
    assert parse_cli(monkeypatch, "--level", "medium", *argv).level == "medium"


def test_the_preflight_asks_for_the_weights_at_medium_alone(monkeypatch, tmp_path: Path) -> None:
    present = tmp_path / "whisper"
    present.mkdir()
    (present / "openvino_encoder_model.xml").touch()
    vad = tmp_path / "silero_vad.onnx"
    vad.touch()
    monkeypatch.setattr(live_stt, "VAD_MODEL", vad)
    monkeypatch.setitem(live_stt.ENGINE_DIRS, "whisper", present)
    monkeypatch.setattr(live_stt, "COHERE_DIR", tmp_path / "cohere")
    assert live_stt.check_models("whisper") is None
    assert live_stt.check_models("whisper", False, "best") is None
    assert "cohere/" in (live_stt.check_models("whisper", False, "medium") or "")
    (tmp_path / "cohere").mkdir()
    (tmp_path / "cohere/openvino_encoder_model.xml").touch()
    assert live_stt.check_models("whisper", False, "medium") is None


@pytest.mark.parametrize(
    ("level", "asked"),
    [("local", ["NPU"]), ("medium", ["NPU", "GPU"]), ("best", ["NPU"])],
)
def test_the_preflight_asks_for_the_gpu_at_medium_alone(monkeypatch, capsys, level, asked) -> None:
    devices: list[str] = []

    def check(_engine: str, device: str) -> str | None:
        devices.append(device)
        return "no such device" if device == asked[-1] else None

    def models(engine: str, two_way: bool, asked_level: str) -> None:
        assert (engine, two_way, asked_level) == ("whisper", False, level)

    monkeypatch.setattr(live_stt, "check_models", models)
    monkeypatch.setattr(live_stt, "check_device", check)
    args = argparse.Namespace(
        source_lang=None, list_devices=False, engine="whisper", two_way=False,
        level=level, asr_device="NPU",
    )  # fmt: skip
    with pytest.raises(SystemExit):
        live_stt._run_cli(args)
    assert devices == asked
    assert "no such device" in capsys.readouterr().err


def test_the_medium_level_runs_one_local_hearer(monkeypatch, tmp_path, capsys, model) -> None:
    monkeypatch.setattr(live_stt, "CodexHearer", None)  # best's: never built here
    seen = _run_session(
        monkeypatch, tmp_path, [HARDWARE, PIPEWIRE, DEFAULT], no_translate=True, level="medium"
    )
    slot = seen["worker"]["hearer"]
    [backend] = slot.backends
    assert isinstance(backend, live_stt.CohereHearer)
    assert (slot.level, backend.enabled, len(model.made)) == ("medium", False, 1)  # closed
    assert "Hearing: Cohere Transcribe 2.0 on OpenVINO GPU" in capsys.readouterr().out
