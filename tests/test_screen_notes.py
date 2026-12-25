"""What a session says on the screen when its log lines go somewhere else."""

import asyncio
import io
import sys

import pytest

import live_stt
from tests.test_audio import _session_failure_parts
from tests.test_levels import _Backend, _run_slot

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


@pytest.mark.parametrize(("stdout_tty", "stderr_tty"), PAIRS)
@pytest.mark.parametrize(
    "event", [power, translation, one_hearer_of_two, hearing, slot_crash, worker_crash]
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
