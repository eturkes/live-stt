"""--level medium: a larger recogniser on the GPU writes the source, the text leg translates it.

Contract (`.claude/rules/levels.md`): the slot is --level best's (`test_levels.py`), so order,
numbers, deadline and the local text behind every piece hold here too. What is this hearer's own:
its answer has no translation, a decode cannot be interrupted, and a text the caption screen
refuses is no failure of the hearer.
"""

from __future__ import annotations

import argparse
import asyncio
import threading
import time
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
            held.wait(10)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def model(monkeypatch, tmp_path: Path) -> type[_Model]:
    monkeypatch.setattr(_Model, "made", [])
    monkeypatch.setattr(_Model, "script", {})
    monkeypatch.setattr(_Model, "load_error", None)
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
        await asyncio.wait_for(task, 5)
        await slot.close()

    asyncio.run(asyncio.wait_for(scenario(), 30))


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
    broken = RuntimeError("[GPU] out of resources")
    model.script = {1: [broken], 2: [broken], 3: ["三です。"], 4: ["四です。"]}
    hearer, slot, lines, state = _medium(monkeypatch)
    model_probe = hearer.start
    probes: list[float] = []

    async def probe() -> bool:
        probes.append(time.monotonic())
        return len(probes) > 2 and await model_probe()

    async def scenario() -> None:
        assert await model_probe()
        monkeypatch.setattr(hearer, "start", probe)
        task = asyncio.create_task(slot.run())
        for i in (1, 2):  # asked twice each: three strikes switch it off inside the second
            slot.submit(["局所。"], "ja", False, SECOND[:i])
        while not probes:
            await asyncio.sleep(0.01)
        while len(probes) < 3:
            slot.submit(["局所。"], "ja", False, SECOND[:3])
            await asyncio.sleep(0.02)
        while not hearer.enabled:
            await asyncio.sleep(0.01)
        slot.submit(["局所。"], "ja", False, SECOND[:4])
        slot.submit_sentinel()
        await asyncio.wait_for(task, 5)
        assert (hearer._failures, hearer._recover_wait) == (0, 0.2)  # a heard piece ends it
        await slot.close()

    asyncio.run(asyncio.wait_for(scenario(), 30))
    assert probes[1] - probes[0] >= 0.2 and probes[2] - probes[1] >= 0.4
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

    assert asyncio.run(asyncio.wait_for(scenario(), 30)) == pytest.approx(
        [5.0, 10.0, 20.0], abs=0.5
    )


def test_a_decode_that_outlives_its_ask_is_waited_on_not_repeated(monkeypatch, model) -> None:
    monkeypatch.setattr(live_stt, "HEAR_STALL_S", 0.3)
    held = threading.Event()
    model.script = {1: [(held, "一です。")]}
    hearer, slot, lines, _ = _medium(monkeypatch)
    strike = hearer._strike

    async def first_ask_over(e: Exception) -> None:
        held.set()
        await strike(e)

    monkeypatch.setattr(hearer, "_strike", first_ask_over)
    _hear(hearer, slot, [(["いち。"], "ja", False)])

    assert held.is_set() and lines[1:] == ["SRC 1: 一です。"]
    assert model.made[0].heard == [(1, "ja")]


def test_a_decode_that_fails_once_is_made_again_and_ends_the_strikes(monkeypatch, model) -> None:
    model.script = {i: [RuntimeError("busy"), f"{i}番です。"] for i in range(1, 6)}
    hearer, slot, lines, state = _medium(monkeypatch)
    _hear(hearer, slot, [(["局所。"], "ja", False)] * 5)

    assert lines[1:] == [f"SRC {i}: {i}番です。" for i in range(1, 6)]
    assert model.made[0].heard == [(i, "ja") for i in range(1, 6) for _ in range(2)]
    assert state.local_pieces == 0


def test_a_hung_decode_costs_each_line_its_deadline_until_the_hearer_is_off(
    monkeypatch, model
) -> None:
    monkeypatch.setattr(live_stt, "HEAR_TIMEOUT_S", 1.0)
    monkeypatch.setattr(live_stt, "HEAR_STALL_S", 0.6)
    held = threading.Event()
    model.script = {i: [(held, "遅い。")] for i in range(1, 9)}
    hearer, slot, lines, state = _medium(monkeypatch)
    waits: list[float] = []

    async def scenario() -> None:
        assert await hearer.start()
        task = asyncio.create_task(slot.run())
        for i in range(1, 6):
            began = time.monotonic()
            slot.submit(["局所。"], "ja", False, SECOND[:i])
            while state.local_pieces < i:
                await asyncio.sleep(0.005)
            waits.append(time.monotonic() - began)
        slot.submit_sentinel()
        await asyncio.wait_for(task, 5)
        began = time.monotonic()
        await slot.close()
        assert time.monotonic() - began < 5  # close waits for no decode: this one takes 10 s

    try:
        asyncio.run(asyncio.wait_for(scenario(), 30))
    finally:
        held.set()
    assert 0.9 < waits[0] < 2.0
    # The next piece is refused at once, the third strike: from it on no line waits.
    assert max(waits[1:]) < 0.5
    assert not hearer.enabled and "-- hearing disabled" in lines
    assert model.made[0].heard == [(1, "ja")]  # nothing was queued behind the hung decode


def test_a_model_that_does_not_load_leaves_a_working_session(monkeypatch, model) -> None:
    model.load_error = RuntimeError("[GPU] cannot allocate")
    model.script = {2: ["二です。"]}
    hearer, slot, lines, _ = _medium(monkeypatch)

    async def scenario() -> None:
        assert not await hearer.start()
        task = asyncio.create_task(slot.run())
        slot.submit(["いち。"], "ja", False, SECOND[:1])
        while len(lines) < 4 or not slot._recovery[hearer].done():
            await asyncio.sleep(0.005)
        model.load_error = None  # memory came back
        hearer._recover_at = 0.0
        slot.submit(["に。"], "ja", False, SECOND[:3])
        while not hearer.enabled:
            await asyncio.sleep(0.005)
        slot.submit(["さん。"], "ja", False, SECOND[:2])
        slot.submit_sentinel()
        await asyncio.wait_for(task, 5)
        await slot.close()

    asyncio.run(asyncio.wait_for(scenario(), 30))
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
