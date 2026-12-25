"""eval_levels.py: the bars of a level's live session, and what it checks before it loads."""

from __future__ import annotations

from contextlib import contextmanager

import pytest

import live_stt
from tests import eval_levels

RUN = {
    "rows": [{"s": 3.0, "at": 0.0, "src": 1.0, "tgt": 2.5}],
    "drop": 0,
    "q_s": 0.2,
    "decode_s": [0.6, 0.9, 1.1],
}
LINES = "[t] -- level: medium\n[t] SRC 1: こんにちは\n[t] TGT 1: Hello.\n"


def missed(run: dict, transcript: str = LINES, ref: str = "こんにちは") -> list[str]:
    row = {**RUN, **run}
    return eval_levels.grade("medium", "long_form", row, transcript, {"ja": ref}, str)["missed"]


def test_a_session_inside_its_bars_misses_nothing() -> None:
    assert missed({}) == []


@pytest.mark.parametrize(
    ("run", "transcript", "ref", "named"),
    [
        ({"decode_s": [0.6, 1.01, 1.1]}, LINES, "こんにちは", "whisper falls behind its cadence"),
        ({"drop": 1}, LINES, "こんにちは", "audio dropped"),
        ({"rows": [{"s": 3.0, "at": 0.0, "src": 1.0, "tgt": 4.1}]}, LINES, "こんにちは", "latency"),
        ({}, LINES.replace("TGT 1", "SRC 2"), "こんにちはHello.", "a TGT per SRC"),
        ({}, LINES, "さようなら", "CER ja"),
    ],
)
def test_each_missed_bar_is_named(run, transcript, ref, named) -> None:
    assert named in missed(run, transcript, ref)


@pytest.mark.parametrize(("level", "asked"), [("best", ["NPU"]), ("medium", ["NPU", "GPU"])])
def test_the_devices_of_the_level_are_checked_before_anything_loads(
    monkeypatch, level, asked
) -> None:
    """On the host the GPU check names the OpenCL vendors, without which the loader crashes."""
    devices: list[str] = []

    def check(_engine: str, device: str) -> str | None:
        devices.append(device)
        return "no such device" if device == asked[-1] else None

    monkeypatch.setattr(live_stt, "check_models", lambda *_a: None)
    monkeypatch.setattr(live_stt, "check_device", check)
    monkeypatch.setattr(eval_levels.screen, "_kana", None)  # never reached
    monkeypatch.setattr(eval_levels.sys, "argv", ["eval_levels.py", "--level", level])
    with pytest.raises(SystemExit, match="absent: no such device"):
        eval_levels.main()
    assert devices == asked


def test_absent_weights_are_named_before_a_device_is_touched(monkeypatch) -> None:
    def check(*_a) -> None:
        raise AssertionError("a device was asked for a model that is not there")

    monkeypatch.setattr(live_stt, "check_models", lambda *_a: "no weights")
    monkeypatch.setattr(live_stt, "check_device", check)
    assert eval_levels.preflight("medium", "NPU") == "no weights"


@pytest.mark.parametrize(
    ("watts", "drop", "code"), [(20.0, 0, 0), (20.0, 3, 1), (6.0, 0, 2), (6.0, 3, 2)]
)
def test_a_power_cut_voids_the_run_whatever_its_bars_say(monkeypatch, watts, drop, code) -> None:
    async def run_leg(_pcm, _two_way, _device, path, _level) -> dict:
        path.write_text(LINES, "utf-8")
        return {**RUN, "drop": drop}

    @contextmanager
    def watch():
        yield [(0.0, watts, 60.0)]

    monkeypatch.setattr(eval_levels, "preflight", lambda *_a: None)
    monkeypatch.setattr(eval_levels, "run_leg", run_leg)
    monkeypatch.setattr(eval_levels, "_long_form", lambda: (None, {"ja": "こんにちは"}))
    monkeypatch.setattr(eval_levels.screen, "_kana", lambda: str)
    monkeypatch.setattr(eval_levels.power, "watch", watch)
    monkeypatch.setattr(eval_levels.sys, "argv", ["eval_levels.py", "--legs", "long_form"])
    with pytest.raises(SystemExit) as exit_:
        eval_levels.main()
    assert int(exit_.value.code or 0) == code
