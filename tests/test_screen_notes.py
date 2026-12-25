"""What a session says on the screen when its log lines go somewhere else."""

import asyncio
import io
import random
import sys
import types

import numpy as np
import pytest

import live_stt
from tests.test_audio import _session_failure_parts
from tests.test_levels import _Backend, _run_slot
from tests.test_playback import DEFAULT, PIPEWIRE, _run_session

CLEAR = live_stt._LINE_CLEAR
PAIRS = [(True, False), (True, True), (False, False), (False, True)]


@pytest.fixture
def screen(monkeypatch):
    """Terminal state in, everything written to stdout out."""

    def attach(stdout_tty: bool, stderr_tty: bool) -> io.StringIO:
        stream = io.StringIO()
        monkeypatch.setattr(live_stt, "_STDOUT_TTY", stdout_tty)
        monkeypatch.setattr(live_stt, "_STDERR_TTY", stderr_tty)
        monkeypatch.setattr(live_stt, "_stdout_live", True)
        monkeypatch.setattr(sys, "stdout", stream)
        return stream

    return attach


def power(monkeypatch, tmp_path):
    limit = tmp_path / "limit"
    monkeypatch.setattr(live_stt, "POWER_LIMIT_FILE", limit)
    cut = False
    for watts in (20, 6, 6, 20, 20):
        limit.write_text(f"{watts}000000\n")
        cut = live_stt._log_power_cut(cut)
    return [live_stt.POWER_NOTES[True], live_stt.POWER_NOTES[False]]


def translation(_monkeypatch, _tmp_path):
    translator = live_stt.CodexTranslator()
    translator.enabled = True
    translator._disable("codex app-server exited")
    translator._disable("codex app-server exited")
    translator._restore("codex app-server respawned (attempt 1)")
    return [
        "translation disabled: codex app-server exited",
        "translation restored: codex app-server respawned (attempt 1)",
    ]


def one_hearer_of_two(_monkeypatch, _tmp_path):
    """The other still answers every piece: nothing the reader could act on."""
    hearer = live_stt.CodexHearer()
    hearer.enabled = True
    hearer._disable("codex app-server exited")
    hearer._restore("codex app-server respawned (attempt 1)")
    return []


def hearing(monkeypatch, _tmp_path):
    monkeypatch.setattr(live_stt, "emit_line", lambda *_a, **_k: None)
    backend = _Backend({})
    slot = live_stt.SecondHearer([backend], live_stt.State(), None)
    for enabled in (True, False, False, True, True):
        backend.enabled = enabled
        slot._next()
    return ["hearing disabled", "hearing restored"]


def slot_crash(monkeypatch, _tmp_path):
    def explode(*_a):
        raise OSError("x")

    state = live_stt.State()
    slot = live_stt.SecondHearer([_Backend({1: [("一。", "One.")]})], state, None)
    monkeypatch.setattr(slot, "_publish", explode)
    _run_slot(slot, [(["いち。"], "ja", False)])
    assert state.stopping
    return [live_stt.DIED_NOTE]


def worker_crash(monkeypatch, _tmp_path):
    async def explode(*_a):
        raise OSError("x")

    monkeypatch.setattr(live_stt, "_feed_segments", explode)
    state = live_stt.State()
    asyncio.run(live_stt.worker(object(), None, 512, live_stt.AudioQueue(), state, None))
    assert state.stopping
    return [live_stt.DIED_NOTE]


class Clock:
    """time.monotonic under the test's hand, for live_stt alone."""

    def __init__(self, monkeypatch):
        self.now = 1000.0
        monkeypatch.setattr(
            live_stt, "time", types.SimpleNamespace(monotonic=lambda: self.now, time=lambda: 0.0)
        )


def play(monkeypatch, steps, *, playback=False):
    """Steps in: seconds of audio at a peak level, or None for a stream that delivers nothing."""
    clock, state, last = Clock(monkeypatch), live_stt.State(), ""
    state.playback, state.audio_at = playback, clock.now
    for seconds, level in steps:
        for _ in range(round(seconds * 10)):
            clock.now += 0.1
            if level is not None:
                block = np.full(1600, level, dtype=np.float32)
                live_stt.enqueue_audio(live_stt.AudioQueue(), state, block)
            last = live_stt._log_silent_input(state, last)


def muted(monkeypatch, _tmp_path):
    play(monkeypatch, [(5, 0.1), (9, 0.0), (5, 0.1), (2.9, 0.0), (1, 0.1)])
    return [live_stt.INPUT_NOTES["muted"], live_stt.INPUT_NOTES[""]]


def stopped(monkeypatch, _tmp_path):
    play(monkeypatch, [(9, None), (1, 0.1), (2.9, None), (1, 0.1)])
    return [live_stt.INPUT_NOTES["stopped"], live_stt.INPUT_NOTES[""]]


def playback(monkeypatch, _tmp_path):
    """Nothing plays between two sounds: only a stream that is gone is news."""
    play(monkeypatch, [(9, 0.0), (9, None), (9, 0.0)], playback=True)
    return [live_stt.INPUT_NOTES["stopped"], live_stt.INPUT_NOTES[""]]


@pytest.mark.parametrize(("stdout_tty", "stderr_tty"), PAIRS)
@pytest.mark.parametrize(
    "event",
    [
        power,
        translation,
        one_hearer_of_two,
        hearing,
        slot_crash,
        worker_crash,
        muted,
        stopped,
        playback,
    ],
)
def test_an_event_reaches_the_screen_only_where_its_log_line_does_not(
    monkeypatch, tmp_path, screen, event, stdout_tty, stderr_tty
):
    stream = screen(stdout_tty, stderr_tty)
    notes = event(monkeypatch, tmp_path)
    alone = stdout_tty and not stderr_tty
    assert stream.getvalue() == "".join(f"{CLEAR}  -- {note}\n" for note in notes if alone)


def test_a_cause_from_the_server_puts_no_control_on_the_screen(screen):
    stream = screen(True, False)
    live_stt.show_note("translation disabled: \x1b]52;c;eA==\x07\nx")
    assert stream.getvalue() == f"{CLEAR}  -- translation disabled: ]52;c;eA==x\n"


@pytest.mark.parametrize("stderr_tty", [True, False])
@pytest.mark.parametrize(
    ("stdout_tty", "wait", "said"), [(True, 0.0, 1), (True, 3600.0, 0), (False, 0.0, 0)]
)
def test_a_long_drain_says_so_once_on_a_terminal(
    monkeypatch, tmp_path, screen, stdout_tty, stderr_tty, wait, said
):
    args, events = _session_failure_parts(monkeypatch, tmp_path)
    drained = live_stt.CodexTranslator.run

    async def slow_drain(self):
        await self.done.wait()
        await asyncio.sleep(0.05)
        await drained(self)

    monkeypatch.setattr(live_stt.CodexTranslator, "run", slow_drain)
    monkeypatch.setattr(live_stt, "STOP_NOTE_S", wait)
    stream = screen(stdout_tty, stderr_tty)
    asyncio.run(live_stt.run_session(args))
    lines = stream.getvalue().split("\n")
    assert lines.count(f"{CLEAR}  -- {live_stt.STOP_NOTE}") == said
    assert "translator drained" in events


def test_a_finished_drain_takes_its_notice_back(monkeypatch, tmp_path, screen):
    """The writers close after the drain; a notice there would promise lines that never come."""
    args, _ = _session_failure_parts(monkeypatch, tmp_path)
    timers, at_close = [], []
    call_later = asyncio.BaseEventLoop.call_later

    def record(loop, delay, callback, *a, **k):
        timer = call_later(loop, delay, callback, *a, **k)
        if callback is live_stt.show_stop_note:
            timers.append(timer)
        return timer

    async def close(_self):
        at_close.append([timer.cancelled() for timer in timers])

    monkeypatch.setattr(asyncio.BaseEventLoop, "call_later", record)
    monkeypatch.setattr(live_stt.CodexTranslator, "close", close)
    monkeypatch.setattr(live_stt, "STOP_NOTE_S", 3600.0)
    screen(True, True)
    asyncio.run(live_stt.run_session(args))
    assert at_close == [[True]]


def input_fault(blocks, started, now, playback):
    """The contract over the whole capture so far, sample by sample."""
    if now - max([started, *(at for at, _ in blocks)]) >= 3:
        return "stopped"
    if playback:
        return ""
    run = 0
    for sample in reversed(np.concatenate([[], *(pcm for _, pcm in blocks)])):
        if abs(sample) >= 1 / 32768:
            break
        run += 1
    return "muted" if run >= 3 * live_stt.SAMPLE_RATE else ""


@pytest.mark.parametrize("seed", range(8))
def test_a_dead_or_silent_input_is_named_once_and_its_end_once(monkeypatch, caplog, seed):
    rng = random.Random(seed)  # noqa: S311 -- test data
    clock = Clock(monkeypatch)
    caplog.set_level("INFO", logger=live_stt.logger.name)
    # A rate this low keeps the oracle's sample-by-sample reading cheap.
    monkeypatch.setattr(live_stt, "SAMPLE_RATE", 100)
    state = live_stt.State()
    state.playback = seed % 4 == 3
    started = state.audio_at = clock.now
    blocks, last, faults = [], "", [""]
    for _ in range(60):
        kind = rng.choice(["sound", "zeros", "zeros", "edge", "gap", "empty"])
        for _ in range(rng.randrange(1, 24 if kind == "gap" else 12)):
            clock.now += rng.choice([0.05, 0.3, 0.5])
            size = 0 if kind == "empty" else rng.randrange(1, 60)
            pcm = np.zeros(size, dtype=np.float32)
            if kind == "sound":
                peak = rng.choice([1 / 32768, rng.uniform(1 / 32768, 1)])
                pcm[rng.randrange(size)] = rng.choice([-1, 1]) * peak
            elif kind == "edge":  # the dither of a 16-bit silence, under one step
                pcm[:] = rng.choice([-1, 1]) * np.nextafter(np.float32(1 / 32768), np.float32(0))
            if kind != "gap":
                live_stt.enqueue_audio(asyncio.Queue(), state, pcm)
                blocks.append((clock.now, pcm))
            last = live_stt._log_silent_input(state, last)
            faults.append(input_fault(blocks, started, clock.now, state.playback))
            assert last == faults[-1]
    changes = [b for a, b in zip(faults, faults[1:], strict=False) if a != b]
    assert set(changes) == ({"stopped", ""} if state.playback else {"stopped", "muted", ""})
    assert [r.getMessage() for r in caplog.records] == [live_stt.INPUT_NOTES[c] for c in changes]


def test_an_input_is_judged_from_the_start_of_its_stream_alone(monkeypatch, caplog):
    """Models load and compile for minutes before it."""
    Clock(monkeypatch)
    assert live_stt._log_silent_input(live_stt.State(), "") == ""
    assert not caplog.records


@pytest.mark.parametrize(
    ("flags", "level", "said"),
    [
        ({}, None, "stopped"),
        ({}, 0.0, "muted"),
        ({}, 0.25, None),
        ({"playback": True}, None, "stopped"),
        ({"playback": True}, 0.0, None),
    ],
)
def test_a_session_names_an_input_that_gives_nothing(
    monkeypatch, tmp_path, screen, flags, level, said
):
    """The real run_session: the stream starts, the meter reads what its callback left."""
    clock = Clock(monkeypatch)
    monkeypatch.setattr(live_stt, "METER_INTERVAL", 0)
    monkeypatch.setattr(live_stt, "POWER_LIMIT_FILE", tmp_path / "none")
    stream = screen(True, False)

    async def feed(callback):
        for _ in range(400):  # 4 s
            clock.now += 0.01
            if level is not None:
                callback(np.full((441, 1), level, dtype=np.float32), 441, None, None)
            await asyncio.sleep(0)

    _run_session(monkeypatch, tmp_path, [PIPEWIRE, DEFAULT], blocks=0, feed=feed, **flags)
    lines = [line.rsplit(CLEAR, 1)[-1] for line in stream.getvalue().split("\n")]
    notes = [line for line in lines if line.startswith("  -- ")]
    assert notes == ([f"  -- {live_stt.INPUT_NOTES[said]}"] if said else [])
