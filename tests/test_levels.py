"""--level best: a second hearer publishes each settled piece, the local text stands behind it.

Contract (`.claude/rules/levels.md`): lines keep the order of the
speech and number as they publish; a hearer that is off, late, silent or malformed costs a
piece the wait alone, never its `SRC` line, and no piece waits past `HEAR_TIMEOUT_S`; a turn
whose clip did not reach the model publishes nothing it said. At the default level none of
this is built.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import random
import subprocess
import unicodedata
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile

import live_stt
import session_report
from tests.test_language_detector import parse_cli
from tests.test_playback import DEFAULT, HARDWARE, PIPEWIRE, _run_session
from tests.test_split_publication import WINDOW, _Detector, _Recognizer, _Vad

LOOP = "うん。" * 20
SECOND = np.full(live_stt.SAMPLE_RATE, 0.1, dtype=np.float32)


# --- the reply ---------------------------------------------------------------------------


@pytest.mark.parametrize("reply", ["-", " - \n", "-\n-"])
def test_a_hyphen_is_no_speech(reply: str) -> None:
    assert live_stt.heard_lines(reply, 3.0) is None


@pytest.mark.parametrize(
    ("reply", "two_way"),
    [
        ("今日は晴れです。\nIt is sunny today.", False),
        ("今日は晴れです。\n\n  It is sunny today.  \n", False),
        ("320\n320", False),
        # English in a one-way session is what was spoken, not a wrong script.
        ("Good morning.\nGood morning.", False),
        ("今日は晴れです。\nIt is sunny today.", True),
        ("It is sunny today.\n今日は晴れです。", True),
        # Latin names outnumber the Japanese around them; the hiragana still says Japanese.
        ("Kubernetes の Deployment を rolling update\nRoll out the Kubernetes Deployment.", True),
        ("Roll out the Kubernetes Deployment.\nKubernetes の Deployment を rolling update", True),
        # One piece can hold both languages, and so can its translation.
        ("See you tomorrow. また明日。\nまた明日。See you tomorrow.", True),
        ("What is 症例数?\n症例数とは何ですか?", True),
        ("OpenVINO GPU設定\nOpenVINO GPU settings", True),
        ("OpenVINO GPU settings\nOpenVINO GPU設定", True),
        ("昨日「ありがとう」と言っていました。\nThey said ありがとう yesterday.", True),
        ("昨日「ありがとう」と言っていました。\nThey said ありがとう yesterday.", False),
    ],
)
def test_two_lines_in_the_right_languages_are_the_pair(reply: str, two_way: bool) -> None:
    source, target = (line.strip() for line in reply.splitlines() if line.strip())
    assert live_stt.heard_lines(reply, 3.0, two_way) == (source, target)


@pytest.mark.parametrize(
    ("reply", "two_way"),
    [
        ("", False),
        ("今日は晴れです。\n-", False),
        ("-\nToday.", False),
        ("今日は晴れです。", False),
        ("今日は\n晴れです。\nIt is sunny.", False),
        ("今日は晴れです。\n今日は晴れです。", False),
        ("今日は晴れです。\n今日は晴れです。", True),
        ("It is sunny.\nIt is sunny.", True),
        ("Good morning.\nおはようございます。", False),
        ("OpenVINO の GPU 設定\nOpenVINO の GPU 設定", True),
        ("OpenVINO の GPU 設定\nOpenVINO の GPU 設定", False),
        (f"{LOOP}\nYeah.", False),
        ("うん。\n" + "yeah " * 20, False),
        ("".join(map(chr, range(0x4E00, 0x4E78))) + "\nA long invented story.", False),
    ],
)
def test_any_other_reply_is_refused(reply: str, two_way: bool) -> None:
    with pytest.raises(RuntimeError):
        live_stt.heard_lines(reply, 3.0, two_way)


def test_a_pair_is_refused_only_where_both_lines_are_plainly_one_language() -> None:
    """Seeded: any mix of the two scripts, judged by Unicode's own character names."""
    rng = random.Random(20261225)  # noqa: S311
    names, words = ["昨日", "症例数", "ありがとう", "カルテ"], ["scan", "GPU", "tomorrow", "is"]

    def plain(line: str) -> str | None:
        scripts = [unicodedata.name(c).split()[0] for c in line if c.isalpha()]
        latin = scripts.count("LATIN")
        japanese = len(scripts) - latin
        if japanese >= latin and japanese:
            return "ja"
        return "en" if latin and not japanese else None

    seen: Counter[bool] = Counter()
    for _ in range(4000):
        pools = [rng.choice([names, words, names + words]) for _ in range(2)]
        source, target = (" ".join(rng.sample(pool, rng.randint(1, 4))) for pool in pools)
        two_way = rng.random() < 0.5
        refused = plain(target) == (plain(source) if two_way else "ja") and bool(plain(target))
        refused |= source == target and plain(source) != "en"
        seen[refused] += 1
        try:
            assert live_stt.heard_lines(f"{source}\n{target}", 9.0, two_way) == (source, target)
            assert not refused, (source, target, two_way)
        except RuntimeError:
            assert refused, (source, target, two_way)
    assert min(seen.values()) > 500


# --- the slot ----------------------------------------------------------------------------


class _Backend:
    """Answers each piece by script; a piece is named by the length of its clip.

    An entry is what successive asks get: a pair, None (no speech), an exception, or "hang".
    """

    clip = None

    def __init__(self, script: dict[int, list], enabled: bool = True):
        self.script = script
        self.enabled = enabled
        self._closing = False
        self.heard: list[int] = []
        self.strikes = 0
        self.recoveries = 0
        self.closed = False
        self.strike_s = 0.0
        self.hung: asyncio.Event | None = None
        self.recover: asyncio.Event | None = None

    async def hear(self, pcm: np.ndarray, _language: str, _left: float):
        self.heard.append(len(pcm))
        answers = self.script[len(pcm)]
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        await asyncio.sleep(0)
        if answer == "hang":
            if self.hung is not None:
                self.hung.set()
            await asyncio.Event().wait()
        if isinstance(answer, float):
            await asyncio.sleep(answer)
            answer = (f"聞いた{len(pcm)}。", f"Heard {len(pcm)}.")
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def _strike(self, _e: Exception, _leg=None) -> None:
        self.strikes += 1
        await asyncio.sleep(self.strike_s)  # the real one drains the failed turn for a second

    async def _recover(self) -> bool:
        self.recoveries += 1
        if self.recover is None:
            return False
        await self.recover.wait()
        self.enabled = True
        return True

    async def close(self) -> None:
        self.closed = True


class _Translator:
    dropped_translations = degenerate_captions = stale_translations = 0

    def __init__(self) -> None:
        self.submitted: list[tuple[int, str, str | None]] = []

    def submit(self, seq: int, text: str, source: str | None = None) -> None:
        self.submitted.append((seq, text, source))


def _slot(monkeypatch, *backends: Any, context=None):
    lines: list[str] = []

    def emit(tag, seq, text, _file, *, held=False) -> None:
        lines.append(f"{tag} {seq}{' <!>' if held else ''}: {text}")

    monkeypatch.setattr(live_stt, "emit_line", emit)
    monkeypatch.setattr(live_stt, "emit_note", lambda text, _file: lines.append(f"-- {text}"))
    state, translator = live_stt.State(), _Translator()
    return live_stt.SecondHearer(backends, state, None, translator, context), lines, state


def _stall_on(monkeypatch, ready: asyncio.Event) -> None:
    """Fire the next HEAR_STALL_S wait_for once `ready` is set, instead of on wall time."""
    real_wait_for, real_wait = asyncio.wait_for, asyncio.wait
    armed = True

    async def wait_for(awaitable, timeout):
        nonlocal armed
        if armed and timeout == live_stt.HEAR_STALL_S and not isinstance(awaitable, asyncio.Future):
            armed = False
            task = asyncio.ensure_future(awaitable)
            waiter = asyncio.create_task(ready.wait())
            try:
                await real_wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
                return await real_wait_for(task, 0 if waiter.done() else None)
            finally:
                waiter.cancel()
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        return await real_wait_for(awaitable, timeout)

    monkeypatch.setattr(live_stt.asyncio, "wait_for", wait_for)


def _run_slot(hearer: live_stt.SecondHearer, pieces) -> None:
    """Submit (segments, language, held) pieces, the i-th with a clip of i samples."""

    async def scenario() -> None:
        task = asyncio.create_task(hearer.run())
        for i, (segments, language, held) in enumerate(pieces, 1):
            hearer.submit(segments, language, held, SECOND[:i])
        hearer.submit_sentinel()
        await asyncio.wait_for(task, 60)
        await hearer.close()

    asyncio.run(scenario())


def _turns(hearer: live_stt.SecondHearer) -> list[tuple[int, str, str | None]]:
    return hearer.translator.submitted  # type: ignore[union-attr]


def _only(lines: list[str], tag: str) -> list[str]:
    return [line for line in lines if line.startswith(tag)]


def test_an_answer_publishes_both_lines_and_the_text_leg_stays_idle(monkeypatch) -> None:
    backend = _Backend({1: [("一です。", "One.")], 2: [("二です。", "Two.")]})
    hearer, lines, state = _slot(monkeypatch, backend)
    _run_slot(hearer, [(["いち。"], "ja", False), ([LOOP], "ja", True)])

    # The second piece's local text is a loop the screen drops: the hearer still saves it.
    assert lines == [
        "-- level: best",
        "SRC 1: 一です。",
        "TGT 1: One.",
        "SRC 2: 二です。",
        "TGT 2: Two.",
    ]
    assert _turns(hearer) == []
    assert (state.local_pieces, state.dropped_captions, state.waiting) == (0, 0, "")


@pytest.mark.parametrize(
    ("answer", "asks", "strikes"),
    [(None, 1, 0), (RuntimeError("x"), 2, 2), ("hang", 1, 1)],
    ids=["no speech", "failed", "late"],
)
def test_every_failure_publishes_the_local_text_and_its_text_turn(
    monkeypatch, answer, asks, strikes
) -> None:
    monkeypatch.setattr(live_stt, "HEAR_TIMEOUT_S", 30.0)
    monkeypatch.setattr(live_stt, "HEAR_STALL_S", 30.0)
    monkeypatch.setattr(live_stt, "HEAR_FLOOR_S", 0.0)

    async def scenario() -> tuple[live_stt.SecondHearer, list[str], live_stt.State, _Backend]:
        hung, struck = asyncio.Event(), asyncio.Event()

        class Blocking(_Backend):
            async def _strike(self, _e: Exception, _leg=None) -> None:
                self.strikes += 1
                if self.strikes == strikes:
                    struck.set()
                    await asyncio.Event().wait()

        backend = Blocking({1: [answer]})
        backend.hung = hung
        if answer == "hang":
            _stall_on(monkeypatch, hung)
            real_wait = asyncio.wait

            async def expire_after_strike(fs, *, timeout=None):
                if timeout is None:
                    return await real_wait(fs)
                await struck.wait()
                return set(), set(fs)

            monkeypatch.setattr(live_stt.asyncio, "wait", expire_after_strike)
        hearer, lines, state = _slot(monkeypatch, backend)
        task = asyncio.create_task(hearer.run())
        hearer.submit(["いち。", "に。"], "ja", True, SECOND[:1])
        hearer.submit_sentinel()
        if strikes:
            await struck.wait()
            for _ in range(5):
                await asyncio.sleep(0)
            # The line is out before the last failed turn is wound up.
            assert task.done()
        await asyncio.wait_for(task, 30)
        await hearer.close()
        return hearer, lines, state, backend

    hearer, lines, state, backend = asyncio.run(scenario())
    assert lines == ["-- level: best", "SRC 1 <!>: いち。に。", "-- heard locally: 1"]
    assert _turns(hearer) == [(1, "いち。に。", "ja")]
    assert (state.local_pieces, state.waiting) == (1, "")
    assert (len(backend.heard), backend.strikes) == (asks, strikes)


def test_a_turn_that_hangs_is_asked_again_by_the_hearer_that_is_free(monkeypatch) -> None:
    monkeypatch.setattr(live_stt, "HEAR_TIMEOUT_S", 30.0)
    monkeypatch.setattr(live_stt, "HEAR_STALL_S", 30.0)
    monkeypatch.setattr(live_stt, "HEAR_FLOOR_S", 0.0)

    async def scenario() -> tuple[list[str], live_stt.State, _Backend, _Backend]:
        hung = asyncio.Event()
        _stall_on(monkeypatch, hung)
        script = {1: ["hang", ("一です。", "One.")]}
        first, second = _Backend(script), _Backend(script)
        first.hung = hung
        hearer, lines, state = _slot(monkeypatch, first, second)
        task = asyncio.create_task(hearer.run())
        hearer.submit(["いち。"], "ja", False, SECOND[:1])
        hearer.submit_sentinel()
        await asyncio.wait_for(task, 30)
        await hearer.close()
        return lines, state, first, second

    lines, state, first, second = asyncio.run(scenario())
    assert _only(lines, "SRC") == ["SRC 1: 一です。"]
    assert (first.heard, second.heard) == ([1], [1])
    assert (first.strikes, second.strikes, state.local_pieces) == (1, 0, 0)


def test_a_longer_clip_gets_a_longer_turn(monkeypatch) -> None:
    """A turn takes 0.13 s more per second of speech: a fixed bound cut every clip past 25 s."""
    monkeypatch.setattr(live_stt, "HEAR_FLOOR_S", 0.0)
    bounds: list[float] = []
    real_wait_for = asyncio.wait_for

    async def wait_for(awaitable, timeout):
        bounds.append(timeout)
        return await real_wait_for(awaitable, None)

    clips = {
        seconds: np.full(seconds * live_stt.SAMPLE_RATE, 0.1, np.float32) for seconds in (1, 8, 28)
    }
    backend = _Backend({len(clip): [("一です。", "One.")] for clip in clips.values()})
    hearer, lines, _ = _slot(monkeypatch, backend)

    async def scenario() -> None:
        monkeypatch.setattr(live_stt.asyncio, "wait_for", wait_for)
        task = asyncio.create_task(hearer.run())
        for clip in clips.values():
            hearer.submit(["局所。"], "ja", False, clip)
        hearer.submit_sentinel()
        await task
        await hearer.close()

    asyncio.run(scenario())
    assert bounds == pytest.approx([6.5, 6.5, 9.1])
    assert len(_only(lines, "TGT")) == 3


def test_two_hearers_share_the_pieces_and_the_lines_keep_their_order(monkeypatch) -> None:
    """The first answer is the slowest: the second piece is heard beside it and waits for it."""

    async def scenario() -> tuple[list[str], _Backend, _Backend]:
        release = asyncio.Event()

        class Gated(_Backend):
            async def hear(self, pcm: np.ndarray, language: str, left: float):
                if len(pcm) == 1:
                    await release.wait()
                answer = await super().hear(pcm, language, left)
                if len(pcm) == 3:
                    release.set()
                return answer

        script = {i: [(f"聞いた{i}。", f"Heard {i}.")] for i in (1, 2, 3)}
        first, second = Gated(script), Gated(script)
        hearer, lines, _ = _slot(monkeypatch, first, second)
        task = asyncio.create_task(hearer.run())
        for i in (1, 2, 3):
            hearer.submit([f"局所{i}。"], "ja", False, SECOND[:i])
        hearer.submit_sentinel()
        await asyncio.wait_for(task, 30)
        await hearer.close()
        return lines, first, second

    lines, first, second = asyncio.run(scenario())
    assert _only(lines, "SRC") == [f"SRC {i}: 聞いた{i}。" for i in (1, 2, 3)]
    assert (first.heard, second.heard) == ([1], [2, 3])


def test_a_piece_that_waited_too_long_goes_local_without_a_turn_or_a_strike(monkeypatch) -> None:
    monkeypatch.setattr(live_stt, "HEAR_TIMEOUT_S", 1.0)
    monkeypatch.setattr(live_stt, "HEAR_FLOOR_S", 0.7)
    now = [0.0]
    monkeypatch.setattr(live_stt.time, "monotonic", lambda: now[0])

    class Advancing(_Backend):
        async def hear(self, pcm: np.ndarray, language: str, left: float):
            if len(pcm) == 1:
                now[0] += 0.4
            return await super().hear(pcm, language, left)

    backend = Advancing({1: [("聞いた1。", "Heard 1.")], 2: [("聞いた2。", "Heard 2.")]})
    hearer, lines, _ = _slot(monkeypatch, backend)
    _run_slot(hearer, [([f"局所{i}。"], "ja", False) for i in (1, 2)])

    assert _only(lines, "SRC") == ["SRC 1: 聞いた1。", "SRC 2: 局所2。"]
    assert (backend.heard, backend.strikes) == ([1], 0)


def test_no_line_waits_past_the_deadline_of_its_own_piece(monkeypatch) -> None:
    """Every turn hangs: five pieces settled together leave together, not one after another."""
    monkeypatch.setattr(live_stt, "HEAR_TIMEOUT_S", 0.5)
    monkeypatch.setattr(live_stt, "HEAR_STALL_S", 1.5)
    monkeypatch.setattr(live_stt, "HEAR_FLOOR_S", 0.0)
    now = [0.0]
    real_wait = asyncio.wait

    async def virtual_wait(fs, *, timeout=None):
        await asyncio.sleep(0)
        if any(f.done() for f in fs):
            return await real_wait(fs, timeout=0)
        if timeout is None:
            return await real_wait(fs)
        now[0] += timeout
        return set(), set(fs)

    monkeypatch.setattr(live_stt.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(live_stt.asyncio, "wait", virtual_wait)
    script = {i: ["hang"] for i in range(1, 6)}
    hearer, lines, _ = _slot(monkeypatch, _Backend(script), _Backend(script))
    _run_slot(hearer, [([f"局所{i}。"], "ja", False) for i in range(1, 6)])

    assert now[0] == pytest.approx(0.5)
    assert _only(lines, "SRC") == [f"SRC {i}: 局所{i}。" for i in range(1, 6)]


def test_recovery_never_holds_a_piece(monkeypatch) -> None:
    down, off = _Backend({}, enabled=False), _Backend({}, enabled=False)
    hearer, lines, _ = _slot(monkeypatch, down, off)

    async def scenario() -> None:
        down.recover = asyncio.Event()  # an attempt inside an outage: it does not come back
        task = asyncio.create_task(hearer.run())
        for i in (1, 2, 3):
            hearer.submit([f"局所{i}。"], "ja", False, SECOND[:i])
            await asyncio.sleep(0.01)
        assert down.recoveries == 1, "one attempt at a time"
        assert off.recoveries == 3, "a finished attempt is followed by the next piece's"
        hearer.submit_sentinel()
        await asyncio.wait_for(task, 30)
        assert down._closing, "the sentinel latches further attempts off"
        await asyncio.wait_for(hearer.close(), 30)
        assert hearer._recovery[down].cancelled()  # type: ignore[index]

    asyncio.run(scenario())
    assert _only(lines, "SRC") == [f"SRC {i}: 局所{i}。" for i in (1, 2, 3)]
    assert (down.closed, off.closed) == (True, True)


def test_a_server_that_dies_in_a_turn_recovers_after_that_turn_is_wound_up(monkeypatch) -> None:
    events: list[str] = []

    async def scenario() -> list[str]:
        in_windup, release, recovered = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class Dying(_Backend):
            async def hear(self, pcm: np.ndarray, _language: str, _left: float):
                self.enabled = False
                raise RuntimeError("codex app-server exited")

            async def _strike(self, _e: Exception, _leg=None) -> None:
                in_windup.set()
                await release.wait()  # it drains the note queue a recovery reads
                events.append("wound up")

            async def _recover(self) -> bool:
                events.append("recovery")
                recovered.set()
                return False

        hearer, lines, _ = _slot(monkeypatch, Dying({}))
        task = asyncio.create_task(hearer.run())
        hearer.submit(["局所1。"], "ja", False, SECOND[:1])
        await in_windup.wait()
        hearer.submit(["局所2。"], "ja", False, SECOND[:2])
        await asyncio.sleep(0)
        release.set()
        await recovered.wait()
        hearer.submit_sentinel()
        await asyncio.wait_for(task, 30)
        await hearer.close()
        return lines

    lines = asyncio.run(scenario())
    assert events == ["wound up", "recovery"]
    assert _only(lines, "SRC") == ["SRC 1: 局所1。", "SRC 2: 局所2。"]


def test_close_ends_every_turn_and_starts_none(monkeypatch) -> None:
    backend = _Backend({1: ["hang"], 2: ["hang"]})
    hearer, _, _ = _slot(monkeypatch, backend)

    async def scenario() -> None:
        for i in (1, 2):
            hearer.submit(["局所。"], "ja", False, SECOND[:i])
        await asyncio.sleep(0.01)
        await hearer.close()
        await asyncio.sleep(0.01)
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())
    assert (backend.heard, backend.closed) == ([1], True)


def test_the_markers_follow_the_leg_not_one_process(monkeypatch) -> None:
    up, down = _Backend({i: [0.0] for i in (1, 3)}), _Backend({}, enabled=False)
    hearer, lines, _ = _slot(monkeypatch, up, down)

    async def scenario() -> None:
        emitted = asyncio.Event()
        emit = live_stt.emit_line

        def watch(tag, seq, text, file, *, held=False):
            emit(tag, seq, text, file, held=held)
            if tag == "SRC":
                emitted.set()

        monkeypatch.setattr(live_stt, "emit_line", watch)
        task = asyncio.create_task(hearer.run())
        for i in (1, 2, 3):
            emitted.clear()
            up.enabled = i != 2
            up.recover = asyncio.Event() if i == 2 else None
            hearer.submit([f"局所{i}。"], "ja", False, SECOND[:i])
            await emitted.wait()
        hearer.submit_sentinel()
        await asyncio.wait_for(task, 30)
        await hearer.close()

    asyncio.run(scenario())
    assert lines == [
        "-- level: best",
        "SRC 1: 聞いた1。",
        "TGT 1: Heard 1.",
        "-- hearing disabled",
        "SRC 2: 局所2。",
        "-- heard locally: 2",
        "-- hearing restored",
        "SRC 3: 聞いた3。",
        "TGT 3: Heard 3.",
    ]


def test_waiting_text_shows_dim_until_its_line_is_out(monkeypatch) -> None:
    hearer, _, state = _slot(monkeypatch, _Backend({1: [0.0], 2: [0.0]}))
    seen = []
    publish = hearer._publish
    monkeypatch.setattr(hearer, "_publish", lambda *a: (seen.append(state.waiting), publish(*a)))
    _run_slot(hearer, [(["いち。"], "ja", False), (["に。"], "ja", False)])
    assert seen == ["に。", ""]

    # The meter may only show it as text that can still change.
    monkeypatch.setattr(live_stt, "_STDOUT_TTY", True)
    state.waiting, state.partial, state.provisional = "待つ", "話す", "先"
    written: list[str] = []
    monkeypatch.setattr(live_stt, "write_stdout", written.append)

    async def one_tick() -> None:
        task = asyncio.create_task(live_stt.meter(state, asyncio.Queue()))
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(one_tick())
    assert f"{live_stt._DIM}待つ話す先{live_stt._UNDIM}" in written[0]


def test_any_mix_of_answers_keeps_one_ordered_pair_per_piece(monkeypatch) -> None:
    """Seeded: every publishable piece is one SRC, numbered 1..n in order, with one TGT source."""
    rng = random.Random(1225)  # noqa: S311 -- a fixed seed, rerun from committed state
    for _ in range(80):
        pieces, script, expected = [], {}, []
        for i in range(1, rng.randint(1, 8) + 1):
            local = rng.choice([[f"局所{i}。"], [f"局所{i}。", "続き。"], [LOOP]])
            language = rng.choice(["ja", "en"])
            pieces.append((local, language, rng.random() < 0.3))
            broken, late = RuntimeError("x"), rng.random() / 200
            script[i] = rng.choice(
                [[late], [late], [broken, late], [broken, None], [None], [broken]]
            )
            if script[i][-1] == late:
                expected.append((f"聞いた{i}。", f"Heard {i}.", None))
            elif local != [LOOP]:
                expected.append(("".join(local), None, language))
        hearer, lines, state = _slot(
            monkeypatch, *(_Backend(script) for _ in range(rng.randint(1, 3)))
        )
        _run_slot(hearer, pieces)

        sources = [line.replace(" <!>", "") for line in _only(lines, "SRC")]
        assert sources == [f"SRC {k}: {text}" for k, (text, _, _) in enumerate(expected, 1)]
        targets = [f"TGT {k}: {t}" for k, (_, t, _) in enumerate(expected, 1) if t]
        assert _only(lines, "TGT") == targets
        assert _turns(hearer) == [
            (k, text, language) for k, (text, t, language) in enumerate(expected, 1) if t is None
        ]
        assert state.local_pieces == sum(t is None for _, t, _ in expected)
        assert state.waiting == ""


def test_the_glossary_learns_from_what_was_published(monkeypatch) -> None:
    class Context:
        def __init__(self) -> None:
            self.seen: list[tuple[str, ...]] = []

        def observe_ja(self, text: str) -> None:
            self.seen.append((text,))

        def observe_en(self, ja: str, en: str) -> None:
            self.seen.append((ja, en))

    context = Context()
    script: dict[int, list] = {
        1: [("兵十です。", "It is Hyoju.")],
        2: [("Good morning.", "おはよう。")],
        3: [None],
    }
    hearer, _, _ = _slot(monkeypatch, _Backend(script), context=context)
    _run_slot(hearer, [([text], "ja", False) for text in ("ひょう。", "ぐっど。", "はい。")])
    # An English source would invert observe_en's arguments; a local piece pairs at its TGT.
    assert context.seen == [
        ("兵十です。",),
        ("兵十です。", "It is Hyoju."),
        ("Good morning.",),
        ("はい。",),
    ]


# --- the audio of a piece ----------------------------------------------------------------


@pytest.mark.parametrize("outcomes", [None, ("ja",)], ids=["one-way", "two-way"])
def test_pieces_carry_the_whole_utterance_once(monkeypatch, outcomes) -> None:
    """Each piece's audio runs from the last cut to its own, so nothing is unheard or doubled."""
    monkeypatch.setattr(live_stt, "VAC_CHUNK_S", 0.5)
    monkeypatch.setattr(live_stt, "VAC_TRIM_S", 1.0)
    monkeypatch.setattr(live_stt, "LID_MIN_SECONDS", 1.0)
    labels = tuple("あいうえおかきく")
    vad = _Vad([True] * len(labels) + [False])
    pieces: list[tuple[str, str, np.ndarray]] = []

    class Hearer:
        def submit(self, segments, language, held, pcm):
            pieces.append(("".join(segments), language, pcm))

    lines: list[tuple] = []
    monkeypatch.setattr(live_stt, "emit_line", lambda *a, **k: lines.append(a))

    async def scenario() -> None:
        audio_q: asyncio.Queue = asyncio.Queue()
        for i in range(len(labels)):
            audio_q.put_nowait(np.full(WINDOW, i + 1, dtype=np.float32))
        audio_q.put_nowait(np.zeros(WINDOW, dtype=np.float32))
        audio_q.put_nowait(None)
        await live_stt.worker(
            _Recognizer(labels), vad, WINDOW, audio_q, live_stt.State(), None,
            detector=_Detector(outcomes, vad) if outcomes else None, hearer=Hearer(),
        )  # fmt: skip

    asyncio.run(scenario())
    assert len(pieces) > 2, "the utterance must publish piece by piece"
    assert lines == [], "the second hearer owns publication"
    assert "".join(text for text, _, _ in pieces) == "".join(labels)
    audio = np.concatenate([pcm for *_, pcm in pieces])
    spoken = [np.full(WINDOW, i + 1, dtype=np.float32) for i in range(len(labels))]
    assert np.array_equal(audio, np.concatenate([*spoken, np.zeros(WINDOW, dtype=np.float32)]))
    # The audio of a piece is the audio its text was read from.
    for text, _, pcm in pieces:
        assert {labels[int(v) - 1] for v in np.unique(pcm) if v} == set(text)


def test_a_label_accepted_past_the_ring_keeps_audio_and_text_together(monkeypatch) -> None:
    """The rebuilt buffer starts where the ring does, and so does the first piece's clip."""
    monkeypatch.setattr(live_stt, "RING_SECONDS", 5)
    monkeypatch.setattr(live_stt, "VAC_TRIM_S", 2.0)
    labels = tuple("あいうえおかきくけこさしすせ")
    vad = _Vad([True] * len(labels) + [False])
    pieces: list[tuple[set[str], set[str]]] = []

    class Hearer:
        def submit(self, segments, language, held, pcm):
            heard = {labels[int(v) - 1] for v in np.unique(pcm) if v}
            pieces.append((set("".join(segments)), heard))

    async def scenario() -> None:
        audio_q: asyncio.Queue = asyncio.Queue()
        for i in range(len(labels)):
            audio_q.put_nowait(np.full(WINDOW, i + 1, dtype=np.float32))
        audio_q.put_nowait(np.zeros(WINDOW, dtype=np.float32))
        audio_q.put_nowait(None)
        detector = _Detector((None,) * 5 + ("en",), vad)
        await live_stt.worker(
            _Recognizer(labels, reverse=labels), vad, WINDOW, audio_q, live_stt.State(), None,
            detector=detector, hearer=Hearer(),
        )  # fmt: skip
        assert detector.accepted_at is not None
        assert detector.accepted_at * WINDOW > 5 * live_stt.SAMPLE_RATE

    asyncio.run(scenario())
    assert pieces
    for text, heard in pieces:
        assert heard == text


def test_a_piece_longer_than_the_ring_goes_local(monkeypatch) -> None:
    """No label accepted: the utterance is one piece, and the ring has lost its head."""
    monkeypatch.setattr(live_stt, "VAC_CHUNK_S", 0.5)
    monkeypatch.setattr(live_stt, "VAC_TRIM_S", 1.0)
    monkeypatch.setattr(live_stt, "RING_SECONDS", 3)
    monkeypatch.setattr(live_stt, "LID_MIN_SECONDS", 1.0)
    labels = tuple("あいうえおかきく")
    vad = _Vad([True] * len(labels) + [False])
    backend = _Backend({})
    hearer, lines, state = _slot(monkeypatch, backend)

    async def scenario() -> None:
        audio_q: asyncio.Queue = asyncio.Queue()
        for i in range(len(labels)):
            audio_q.put_nowait(np.full(WINDOW, i + 1, dtype=np.float32))
        audio_q.put_nowait(np.zeros(WINDOW, dtype=np.float32))
        audio_q.put_nowait(None)
        await live_stt.worker(
            _Recognizer(labels), vad, WINDOW, audio_q, state, None,
            detector=_Detector((None,) * len(labels), vad), hearer=hearer,
        )  # fmt: skip
        hearer.submit_sentinel()
        await hearer.run()
        await hearer.close()

    asyncio.run(scenario())
    assert _only(lines, "SRC") == ["SRC 1 <!>: " + "".join(labels)]
    assert backend.heard == []


# --- the codex backend -------------------------------------------------------------------


class _Server:
    """codex 0.179.0 over fake stdio: echoes the clip, counts its tokens, answers by script."""

    def __init__(self, replies=(), *, modalities=("text", "audio"), deaf=False, reasoning=()):
        self.replies = deque(replies)
        self.modalities = modalities
        self.deaf = deaf
        self.reasoning = deque(reasoning)
        self.requests: list[dict] = []
        self.clips: list[np.ndarray] = []
        self.threads = self.turns = 0
        self.context = 0
        self.returncode: int | None = None
        self.spawned: dict[str, Any] = {}
        self.stdin = self
        self.stdout: asyncio.StreamReader = None  # type: ignore[assignment]

    async def spawn(self, *_argv, **kwargs) -> _Server:
        self.spawned = kwargs
        self.stdout = asyncio.StreamReader(limit=kwargs["limit"])
        return self

    def close(self) -> None:
        self.returncode = 0
        self.stdout.feed_eof()

    async def wait(self) -> int:
        return 0

    def note(self, method: str, thread: str, turn: str, /, **params) -> None:
        body = {"threadId": thread, **params}
        if method != "turn/completed":
            body["turnId"] = turn
        self.stdout.feed_data((json.dumps({"method": method, "params": body}) + "\n").encode())

    def write(self, data: bytes) -> None:
        request = json.loads(data)
        self.requests.append(request)
        method, params = request.get("method"), request.get("params") or {}
        result: dict[str, Any] = {}
        if method == "model/list":
            result = {
                "data": [
                    {"model": live_stt.HEAR_MODEL, "inputModalities": list(self.modalities)},
                    {"model": live_stt.TRANSLATE_MODEL, "inputModalities": ["text"]},
                ]
            }
        elif method == "thread/start":
            self.threads += 1
            self.context = 100
            result = {
                "thread": {"id": f"thread-{self.threads}"},
                "serviceTier": params["serviceTier"],
                "isolatedDynamicTools": True,
            }
        elif method == "turn/start":
            self.turns += 1
            result = {"turn": {"id": f"turn-{self.turns}"}}
        if "id" in request and method != "turn/interrupt":
            self.stdout.feed_data(
                (json.dumps({"id": request["id"], "result": result}) + "\n").encode()
            )
        if method == "turn/start":
            self.answer(params, params["threadId"], f"turn-{self.turns}")

    def answer(self, params: dict, thread: str, turn: str) -> None:
        (item,) = params["input"]
        kind, _, data = item["url"].partition(",")
        assert (item["type"], kind) == ("audio", "data:audio/ogg;base64")
        pcm, rate = soundfile.read(io.BytesIO(base64.b64decode(data)), dtype="float32")
        assert rate == live_stt.SAMPLE_RATE
        self.clips.append(pcm)
        for method in ("item/started", "item/completed"):
            self.note(method, thread, turn, item={"type": "userMessage", "content": [item]})
        reply = self.replies.popleft() if self.replies else "-"
        if reply == "hang":
            return
        self.context += 20 + (12 if self.deaf else round(20 * len(pcm) / rate))
        thought = self.reasoning.popleft() if self.reasoning else 0
        self.note(
            "thread/tokenUsage/updated",
            thread,
            turn,
            tokenUsage={
                "last": {
                    "inputTokens": self.context,
                    "outputTokens": len(reply) + thought,
                    "reasoningOutputTokens": thought,
                }
            },
        )
        self.context += len(reply)
        self.note("item/completed", thread, turn, item={"type": "agentMessage", "text": reply})
        self.note("turn/completed", thread, turn, turn={"id": turn, "status": "completed"})


def _hearer(monkeypatch, server: _Server, **kwargs) -> live_stt.CodexHearer:
    monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", server.spawn)
    return live_stt.CodexHearer(**kwargs)


def _sent(server: _Server, method: str) -> list[dict]:
    return [r["params"] for r in server.requests if r.get("method") == method]


PAIR = "今日は晴れです。\nIt is sunny today."


def test_a_turn_carries_the_clip_to_the_hearing_model_on_an_isolated_thread(monkeypatch) -> None:
    server = _Server(["-", PAIR])
    # A sweep that rises in pitch and level: reversed, shifted or doubled it matches nothing.
    # Its echo is past asyncio's 64 KiB line, which would end the reader.
    t = np.arange(20 * live_stt.SAMPLE_RATE) / live_stt.SAMPLE_RATE
    sweep = (0.3 * t / 20 * np.sin(2 * np.pi * (200 + 20 * t) * t)).astype(np.float32)

    async def scenario():
        hearer = _hearer(monkeypatch, server, seed="兵十の話")
        assert await hearer.start()
        lines = await asyncio.wait_for(hearer.hear(sweep), 180)
        assert hearer.enabled
        await hearer.close()
        return lines

    assert asyncio.run(scenario()) == ("今日は晴れです。", "It is sunny today.")
    assert max(len(json.dumps(r)) for r in server.requests) > 2**16
    assert len(server.clips[-1]) == len(sweep)
    assert np.corrcoef(server.clips[-1], sweep)[0, 1] > 0.95
    (thread,) = _sent(server, "thread/start")
    assert thread["model"] == live_stt.HEAR_MODEL
    assert thread["developerInstructions"].startswith(live_stt.HEARER_INSTRUCTIONS)
    assert "兵十の話" in thread["developerInstructions"]
    assert {k: thread[k] for k in live_stt._ISOLATED_THREAD} == live_stt._ISOLATED_THREAD
    assert thread["ephemeral"] is True


def test_the_role_follows_the_direction_flag() -> None:
    assert live_stt.CodexHearer()._active_leg.instructions == live_stt.HEARER_INSTRUCTIONS
    two_way = live_stt.CodexHearer(two_way=True)
    assert two_way._active_leg.instructions == live_stt.HEARER_INSTRUCTIONS_TWO_WAY


def test_a_model_without_audio_never_hears_a_piece(monkeypatch) -> None:
    server = _Server(modalities=("text", "image"))

    async def scenario():
        hearer = _hearer(monkeypatch, server)
        return await hearer.start(), hearer.enabled

    assert asyncio.run(scenario()) == (False, False)
    assert _sent(server, "turn/start") == []


@pytest.mark.parametrize("deaf", [False, True])
def test_a_clip_that_did_not_reach_the_model_publishes_nothing(monkeypatch, deaf) -> None:
    server = _Server(["-", PAIR, PAIR], reasoning=[0, 300, 0])
    pcm = np.tile(SECOND, 3)

    async def scenario():
        hearer = _hearer(monkeypatch, server)
        assert await hearer.start()
        assert await hearer.hear(pcm) is not None
        server.deaf = deaf
        try:
            return await hearer.hear(pcm)
        finally:
            await hearer.close()

    if deaf:
        with pytest.raises(RuntimeError, match="did not reach the model"):
            asyncio.run(scenario())
    else:  # the reasoning of the turn before is output the next request does not carry
        assert asyncio.run(scenario()) == ("今日は晴れです。", "It is sunny today.")


def test_the_first_turn_of_a_fresh_thread_is_checked_too(monkeypatch) -> None:
    monkeypatch.setattr(live_stt, "HEAR_ROTATE_TURNS", 1)
    server = _Server(["-", PAIR, PAIR])

    async def scenario() -> None:
        hearer = _hearer(monkeypatch, server)
        assert await hearer.start()
        assert await hearer.hear(np.tile(SECOND, 3)) is not None
        server.deaf = True
        try:
            await hearer.hear(np.tile(SECOND, 3))
        finally:
            await hearer.close()

    with pytest.raises(RuntimeError, match="did not reach the model"):
        asyncio.run(scenario())
    assert server.threads == 2


def test_a_server_that_counts_no_tokens_never_hears_a_piece(monkeypatch) -> None:
    server = _Server(["-"])
    note = server.note
    monkeypatch.setattr(
        server, "note", lambda method, *a, **k: "usage" in method.lower() or note(method, *a, **k)
    )

    async def scenario() -> bool:
        return await _hearer(monkeypatch, server).start()

    assert asyncio.run(scenario()) is False


def test_a_turn_the_server_never_named_retires_its_thread(monkeypatch) -> None:
    """A turn/start on a thread whose turn still runs is steered into it and collects its answer."""

    class Steering(_Server):
        unnamed: dict | None = None
        swallowed: asyncio.Event | None = None

        def write(self, data: bytes) -> None:
            request = json.loads(data)
            if request.get("method") == "turn/start" and self.turns == 1 and not self.unnamed:
                self.unnamed = request  # accepted, and its response is late
                if self.swallowed is not None:
                    self.swallowed.set()
                return
            if self.unnamed and request.get("method") == "turn/start":
                thread = request["params"]["threadId"]
                if thread == self.unnamed["params"]["threadId"]:
                    named = {"id": request["id"], "result": {"turn": {"id": "turn-2"}}}
                    self.stdout.feed_data((json.dumps(named) + "\n").encode())
                    self.answer(self.unnamed["params"], thread, "turn-2")
                    return
            super().write(data)

    server = Steering(["-", "二です。\nTwo."])

    async def scenario() -> tuple[str, str] | None:
        server.swallowed = asyncio.Event()
        hearer = _hearer(monkeypatch, server)
        assert await hearer.start()
        first = asyncio.create_task(hearer.hear(SECOND))
        await server.swallowed.wait()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(first, 0)
        lines = await asyncio.wait_for(hearer.hear(SECOND), 30)
        await hearer.close()
        return lines

    assert asyncio.run(scenario()) == ("二です。", "Two.")
    assert [p["threadId"] for p in _sent(server, "turn/start")][-1] == "thread-2"


def test_a_spawn_that_may_work_later_ends_no_recovery(monkeypatch) -> None:
    """Only a missing codex binary ends recovery; a machine out of processes gets over it."""

    async def refuse(*_a, **_k):
        raise BlockingIOError("out of processes")

    async def missing(*_a, **_k):
        raise FileNotFoundError("codex")

    async def scenario(refusal) -> tuple[bool, bool]:
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", refusal)
        hearer = live_stt.CodexHearer()
        assert not await hearer.start()
        assert not await hearer._recover()
        hearer._recover_at = 0.0
        monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", _Server(["-"]).spawn)
        try:
            return await hearer._recover(), hearer.enabled
        finally:
            await hearer.close()

    assert asyncio.run(scenario(refuse)) == (True, True)
    assert asyncio.run(scenario(missing)) == (False, False)


def test_a_late_reply_stays_with_its_own_piece(monkeypatch, tmp_path: Path) -> None:
    """The first piece's answer arrives after its deadline: the next line must not carry it."""
    monkeypatch.setattr(live_stt, "HEAR_TIMEOUT_S", 30.0)
    monkeypatch.setattr(live_stt, "HEAR_STALL_S", 30.0)
    monkeypatch.setattr(live_stt, "HEAR_FLOOR_S", 0.0)
    server = _Server(["-", "hang", "二です。\nTwo."])
    transcript = live_stt.TranscriptFile(tmp_path / "t.txt")

    async def scenario() -> None:
        real_wait, real_sleep = asyncio.wait, asyncio.sleep
        turn_started, abort_draining = asyncio.Event(), asyncio.Event()
        late_fed, abort_done, first_out = asyncio.Event(), asyncio.Event(), asyncio.Event()
        backend = _hearer(monkeypatch, server)
        assert await backend.start()

        notes_get = backend._notes.get

        async def watch_get():
            if backend._active_leg.unfinished == ("thread-1", "turn-2") and backend._notes.empty():
                turn_started.set()
            return await notes_get()

        monkeypatch.setattr(backend._notes, "get", watch_get)
        _stall_on(monkeypatch, turn_started)

        async def wait_abort(delay, result=None):
            if delay == 1.0 and not abort_draining.is_set():
                abort_draining.set()
                await late_fed.wait()
                return result
            return await real_sleep(delay, result)

        monkeypatch.setattr(live_stt.asyncio, "sleep", wait_abort)
        orig_abort = backend._abort_turn

        async def track_abort(*a, **k):
            try:
                await orig_abort(*a, **k)
            finally:
                abort_done.set()

        monkeypatch.setattr(backend, "_abort_turn", track_abort)

        expired = False

        async def expire_first(fs, *, timeout=None, **kw):
            nonlocal expired
            if not expired and timeout is not None:
                expired = True
                await abort_draining.wait()
                return set(), set(fs)
            return await real_wait(fs, timeout=timeout, **kw)

        monkeypatch.setattr(live_stt.asyncio, "wait", expire_first)
        orig_emit = live_stt.emit_line

        def watch_emit(tag, seq, text, file, *, held=False):
            orig_emit(tag, seq, text, file, held=held)
            if (tag, seq) == ("SRC", 1):
                first_out.set()

        monkeypatch.setattr(live_stt, "emit_line", watch_emit)
        hearer = live_stt.SecondHearer([backend], live_stt.State(), transcript)
        task = asyncio.create_task(hearer.run())
        hearer.submit(["いち。"], "ja", False, SECOND)
        await first_out.wait()
        late = {"type": "agentMessage", "text": "一です。\nOne."}
        server.note("item/completed", "thread-1", "turn-2", item=late)
        server.note(
            "turn/completed", "thread-1", "turn-2", turn={"id": "turn-2", "status": "completed"}
        )
        while backend._notes.qsize() < 2:
            await real_sleep(0)
        late_fed.set()
        await abort_done.wait()
        server.note("item/completed", "thread-1", "turn-2", item=late)
        hearer.submit(["に。"], "ja", False, SECOND)
        hearer.submit_sentinel()
        await asyncio.wait_for(task, 30)
        await hearer.close()

    asyncio.run(scenario())
    transcript.close()
    body = [line.split("] ", 1)[1] for line in transcript.path.read_text("utf-8").splitlines()]
    assert body == [
        "-- level: best",
        "SRC 1: いち。",
        "-- heard locally: 1",
        "SRC 2: 二です。",
        "TGT 2: Two.",
    ]
    assert _sent(server, "turn/interrupt") == [{"threadId": "thread-1", "turnId": "turn-2"}]


def test_three_failures_switch_the_leg_off_under_its_own_name(
    monkeypatch, tmp_path, caplog
) -> None:
    monkeypatch.setattr(live_stt.logger, "propagate", True)
    server = _Server(["-", "x", "x", "x"])
    transcript = live_stt.TranscriptFile(tmp_path / "t.txt")

    async def scenario() -> None:
        backend = _hearer(monkeypatch, server)

        async def no_wait(_leg=None) -> None:
            pass

        monkeypatch.setattr(backend, "_abort_turn", no_wait)
        assert await backend.start()
        hearer = live_stt.SecondHearer([backend], live_stt.State(), transcript)
        for _ in range(3):
            hearer.submit(["はい。"], "ja", False, SECOND)
        hearer.submit_sentinel()
        await asyncio.wait_for(hearer.run(), 60)
        assert not backend.enabled
        await hearer.close()

    asyncio.run(scenario())
    transcript.close()
    text = transcript.path.read_text("utf-8")
    assert text.count("-- hearing disabled\n") == 1
    assert text.count("SRC") == 3
    assert "one of 2 hearers is off: 3 consecutive failures" in caplog.text
    # session_report reads these words as the translation leg's.
    assert "translation" not in text + caplog.text
    assert "source-only" not in caplog.text


def test_a_thread_is_replaced_at_its_cadence(monkeypatch) -> None:
    monkeypatch.setattr(live_stt, "HEAR_ROTATE_TURNS", 2)
    server = _Server(["-"] + [PAIR] * 5)

    async def scenario() -> None:
        hearer = _hearer(monkeypatch, server)
        assert await hearer.start()
        for _ in range(5):
            assert await hearer.hear(SECOND) is not None
        await hearer.close()

    asyncio.run(scenario())
    used = [p["threadId"] for p in _sent(server, "turn/start")]
    assert used == ["thread-1", "thread-1", "thread-1", "thread-2", "thread-2", "thread-3"]


# --- the flag ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ("--level", "best", "--engine", "parakeet"),
        ("--level", "best", "--source-lang", "en"),
        ("--level", "best", "--no-translate"),
        ("--level", "most"),
    ],
)
def test_a_contradictory_level_fails_at_parse_time(monkeypatch, argv) -> None:
    with pytest.raises(SystemExit) as stop:
        parse_cli(monkeypatch, *argv)
    assert stop.value.code == 2


def test_the_level_defaults_to_local(monkeypatch) -> None:
    assert parse_cli(monkeypatch).level == "local"
    assert parse_cli(monkeypatch, "--level", "best", "--two-way").level == "best"


class _Hearer:
    """run_session's view of the backend: starts or not, closes."""

    made: list[_Hearer] = []
    starts = True
    banner = live_stt.CodexHearer.banner

    def __init__(self, seed: str = "", two_way: bool = False):
        self.seed, self.two_way, self.enabled = seed, two_way, self.starts
        self._closing = self.closed = False
        self.made.append(self)

    async def start(self) -> bool:
        return self.starts

    async def hear(self, _pcm, _language, _left) -> tuple[str, str]:
        return "聞きました。", "Heard."

    async def _recover(self) -> bool:
        return False

    async def close(self) -> None:
        self.closed = True


def test_the_default_level_builds_no_second_hearer(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(_Hearer, "made", [])
    monkeypatch.setattr(live_stt, "CodexHearer", _Hearer)
    seen = _run_session(monkeypatch, tmp_path, [HARDWARE, PIPEWIRE, DEFAULT], no_translate=False)
    assert _Hearer.made == []
    assert "hearer" not in seen["worker"]
    assert seen["state"].waiting is None
    assert "Hearing:" not in capsys.readouterr().out


@pytest.mark.parametrize("starts", [True, False])
def test_the_best_level_drains_the_hearer_before_the_translator(
    monkeypatch, tmp_path, capsys, starts
) -> None:
    monkeypatch.setattr(_Hearer, "made", [])
    monkeypatch.setattr(_Hearer, "starts", starts)
    monkeypatch.setattr(live_stt, "CodexHearer", _Hearer)
    order: list[str] = []
    monkeypatch.setattr(live_stt, "emit_line", lambda tag, *_a, **_k: order.append(tag))
    run = live_stt.SecondHearer.run

    async def watched(self) -> None:
        # A piece the worker published on its last block, after the stop.
        self.submit(["局所。"], "ja", False, SECOND)
        await run(self)
        order.append("hearer drained")

    monkeypatch.setattr(live_stt.SecondHearer, "run", watched)

    class Translator(_Translator):
        def __init__(self, *_a, **_k) -> None:
            super().__init__()
            self.done = asyncio.Event()

        async def start(self) -> bool:
            return True

        async def run(self) -> None:
            await self.done.wait()

        def submit(self, seq, text, source=None) -> None:
            order.append("text turn")

        def submit_sentinel(self) -> None:
            order.append("translator sentinel")
            self.done.set()

        async def close(self) -> None:
            pass

    install = monkeypatch.setattr

    def keep_mine(target, name, value, **kwargs):
        install(target, name, Translator if name == "CodexTranslator" else value, **kwargs)

    monkeypatch.setattr = keep_mine  # type: ignore[method-assign]
    seen = _run_session(
        monkeypatch, tmp_path, [HARDWARE, PIPEWIRE, DEFAULT],
        no_translate=False, level="best", two_way=True, context="兵十",
    )  # fmt: skip

    assert len(_Hearer.made) == live_stt.HEAR_STREAMS
    for backend in _Hearer.made:
        assert (backend.seed, backend.two_way, backend.closed) == ("兵十", True, True)
    assert isinstance(seen["worker"]["hearer"], live_stt.SecondHearer)
    published = ["SRC", "TGT"] if starts else ["SRC", "text turn"]
    assert order == [*published, "hearer drained", "translator sentinel"]
    said = "gpt-6.3-astra via codex app-server" if starts else "unavailable (local text"
    assert f"Hearing: {said}" in capsys.readouterr().out


@pytest.mark.parametrize("level", live_stt.LEVELS)
def test_the_supervisor_waits_for_the_last_pieces(monkeypatch, tmp_path, level) -> None:
    """The stop timeout covers the hearer's own drain, and stays as it was at local."""
    now = [0.0]
    began: list[float] = []

    class Process:
        pid, returncode = 4242, None

        def __init__(self, *_a, **_k) -> None:
            pass

        def poll(self) -> None:
            return None

        def send_signal(self, _sig) -> None:
            began.append(now[0])

    handlers: dict[int, Any] = {}

    def sleep(seconds: float) -> None:
        now[0] += 1.0
        if not began:
            handlers[live_stt.signal.SIGINT](live_stt.signal.SIGINT, None)

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(subprocess, "Popen", Process)
    monkeypatch.setattr(live_stt.signal, "signal", lambda sig, h: handlers.setdefault(sig, h))
    monkeypatch.setattr(live_stt.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(live_stt.time, "sleep", sleep)
    monkeypatch.setattr(live_stt, "_stop_session", lambda _proc: began.append(now[0]) or [])
    monkeypatch.setattr(live_stt, "_write_session_status", lambda *_a: None)
    monkeypatch.setattr(live_stt.os, "pread", lambda *_a: b'{"phase": "", "since": 0}')
    live_stt._supervise_session(argparse.Namespace(level=level))
    extra = 0 if level == "local" else live_stt.HEARER_STOP_TIMEOUT_S
    assert live_stt.HEARER_STOP_TIMEOUT_S > live_stt.HEAR_TIMEOUT_S + 3
    assert began[1] - began[0] == pytest.approx(live_stt.SESSION_STOP_TIMEOUT_S + extra, abs=1)


# --- the record --------------------------------------------------------------------------


def _saved(tmp_path: Path, *lines: str) -> list[session_report.Session]:
    path = tmp_path / "2026-12-25T10-00-00.txt"
    path.write_text("\n".join(f"[2026-12-25T10:00:{line}" for line in lines) + "\n", "utf-8")
    return session_report.read_sessions(str(path))


def test_the_report_says_which_lines_the_local_text_stood_in_for(tmp_path: Path) -> None:
    sessions = _saved(
        tmp_path,
        "01+09:00] -- level: best",
        "01+09:00] SRC 1: 一です。",
        "01+09:00] TGT 1: One.",
        "09+09:00] SRC 2: 二です。",
        "09+09:00] -- heard locally: 2",
        "10+09:00] -- hearing disabled",
        "12+09:00] TGT 2: Two.",
    )
    report = session_report.build(sessions, [])
    (session,) = report["sessions"]
    assert session["hearing"] == {
        "level": "best",
        "local": [2],
        "events": [{"at": "2026-12-25 10:00:10", "event": "hearing disabled"}],
    }
    # A pair that publishes at once is no translation lag; the text turn's three seconds are.
    assert session["lag_s"] == {"pairs": 1, "p50": 3.0, "p90": 3.0, "max": 3.0}
    assert session["degrades"] == []
    assert "level best: 1 of 2 from the local text (n=2)" in session_report.render(report)


def test_a_medium_run_keeps_its_translation_turns(tmp_path: Path) -> None:
    """There the text leg translates every line: its lag, and a last line lost at the end."""
    sessions = _saved(
        tmp_path,
        "01+09:00] -- level: medium",
        "01+09:00] SRC 1: 一です。",
        "04+09:00] TGT 1: One.",
        "05+09:00] SRC 2: に。",
        "05+09:00] -- heard locally: 2",
        "08+09:00] TGT 2: Two.",
        "10+09:00] SRC 3: 三です。",
    )
    report = session_report.build(sessions, [])
    [run] = report["sessions"]
    assert run["lag_s"] == {"pairs": 2, "p50": 3.0, "p90": 3.0, "max": 3.0}
    assert [(m["n"], m["why"]) for m in run["missing"]] == [(3, session_report.SHUTDOWN)]
    assert "level medium: 1 of 3 from the local text (n=2)" in session_report.render(report)


def test_a_local_run_reports_no_level_and_keeps_its_lags(tmp_path: Path) -> None:
    sessions = _saved(tmp_path, "01+09:00] SRC 1: 一です。", "03+09:00] TGT 1: One.")
    report = session_report.build(sessions, [])
    (session,) = report["sessions"]
    assert session["hearing"] is None
    assert session["lag_s"]["p50"] == 2.0
    assert "level" not in session_report.render(report)


def test_an_appended_run_keeps_its_own_level(tmp_path: Path) -> None:
    first, second = _saved(
        tmp_path,
        "01+09:00] SRC 1: 一です。",
        "02+09:00] -- translation disabled: codex app-server exited",
        "30+09:00] -- level: best",
        "30+09:00] -- hearing disabled",
        "30+09:00] SRC 1: 二です。",
        "30+09:00] -- heard locally: 1",
        "40+09:00] SRC 1: 三です。",
    )[:2]
    assert session_report.hearing(first) is None
    assert [note for _, note in first.notes] == ["translation disabled: codex app-server exited"]
    assert session_report.hearing(second) == {
        "level": "best",
        "local": [1],
        "events": [{"at": "2026-12-25 10:00:30", "event": "hearing disabled"}],
    }


def test_a_hearers_pair_is_no_evidence_of_the_text_leg(tmp_path: Path) -> None:
    """The text leg never started: three local lines are untranslated, not three strikes."""
    lines = ["01+09:00] -- level: best", "01+09:00] SRC 1: 一です。", "01+09:00] TGT 1: One."]
    for n in (2, 3, 4):
        lines += [f"0{n}+09:00] SRC {n}: 局所{n}。", f"0{n}+09:00] -- heard locally: {n}"]
    (session,) = _saved(tmp_path, *lines)
    assert session_report.find_degrades(session) == []
    why = [row["why"] for row in session_report.explain_missing(session)]
    assert why == [session_report.UNTRANSLATED] * 3


def test_a_level_note_is_no_translation_record(tmp_path: Path) -> None:
    sessions = _saved(tmp_path, "01+09:00] -- level: best", "02+09:00] SRC 1: 一です。")
    (row,) = session_report.explain_missing(sessions[0])
    assert row["why"] == session_report.UNTRANSLATED
