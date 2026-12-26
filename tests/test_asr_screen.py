"""eval_asr_screen: its decode keywords, its loop count and its compile cache.

A cache hit hides the compiler (`openvino-accel.md`), so a re-exported model must
compile into an empty cache, never into the shared one the shipped weights warm.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import live_stt
from tests import eval_asr_screen as screen


@pytest.fixture
def dry_screen(monkeypatch, tmp_path):
    """main() with no model, corpus or device: records the cache each Screen meets."""
    seen = []

    class Screen:
        def __init__(self, *_args):
            seen.append(live_stt.OPENVINO_CACHE_DIR)

    monkeypatch.setattr(screen, "Screen", Screen)
    monkeypatch.setattr(screen, "NPU_LOCK", tmp_path / "npu.lock")
    monkeypatch.setattr(screen, "_kana", lambda: None)
    monkeypatch.setattr(screen, "retention_probe", lambda: None)
    monkeypatch.setattr(screen, "run_arm", lambda *_args: {})
    monkeypatch.setattr(screen, "headline", lambda *_args: "")
    monkeypatch.setattr(live_stt, "check_device", lambda *_args: None)
    # main() moves the module constant; monkeypatch restores it for the rest of the suite.
    monkeypatch.setattr(live_stt, "OPENVINO_CACHE_DIR", live_stt.OPENVINO_CACHE_DIR)

    def run(*flags):
        argv = ["eval_asr_screen.py", "--model", "m", "--device", "NPU", "--arms", "retention"]
        monkeypatch.setattr(sys, "argv", [*argv, *flags])
        screen.main()
        return seen

    return run


def _screen(monkeypatch, extra, text="はい。", device="GPU"):
    """The real Screen + engine over a fake pipeline: (screen, the keywords of each decode)."""
    decodes = []

    class Pipeline:
        def __init__(self, *_args, **_keywords):
            pass

        def generate(self, _samples, **keywords):
            decodes.append(keywords)
            return SimpleNamespace(texts=[text], chunks=[])

    monkeypatch.setitem(sys.modules, "openvino_genai", SimpleNamespace(WhisperPipeline=Pipeline))
    monkeypatch.setattr(live_stt.Path, "mkdir", lambda *_args, **_keywords: None)
    return screen.Screen(live_stt.Path("m"), device, extra, None), decodes


def test_each_width_decodes_as_shipped_but_for_its_search(monkeypatch):
    samples = np.zeros(16000, dtype=np.float32)
    penalty = {"repetition_penalty": live_stt.ASR_REPETITION_PENALTY}
    asked = [
        ("NPU", {}, penalty),
        ("GPU", {}, {"num_beams": live_stt.ASR_GPU_BEAMS}),
        ("GPU", {"num_beams": 1}, {"num_beams": 1, **penalty}),
        ("GPU", {"num_beams": 2}, {"num_beams": 2}),
        ("CPU", {"num_beams": 2}, {"num_beams": 2}),
    ]
    rest = []
    for device, extra, search in asked:
        arm, decodes = _screen(monkeypatch, extra, device=device)
        assert arm.whole(samples, "ja")[0] == "はい。"
        (shown,) = decodes
        assert {k: shown.pop(k) for k in ("num_beams", "repetition_penalty") if k in shown} == (
            search
        )
        rest.append(shown)
    assert all(keywords == rest[0] for keywords in rest)


@pytest.mark.parametrize(
    ("text", "loops"),
    [("はい。", 0), ("あ" * 60, 2), ("Yes, " * 20, 2), ("Thank you for watching this video.", 0)],
)
def test_a_runaway_text_counts_as_a_loop_in_either_path(monkeypatch, text, loops):
    arm, _ = _screen(monkeypatch, {}, text)

    async def rows(*_args):
        return [{"text": text}, {"text": "そうです。"}]

    monkeypatch.setattr(screen.replay, "_run_recognizer", rows)
    arm.whole(np.zeros(1, dtype=np.float32), "ja")
    arm.vac(np.zeros(1, dtype=np.float32), "ja")
    assert arm.loops == loops


def test_the_width_asked_for_decodes_and_each_arm_reports_its_own_loops(
    dry_screen, monkeypatch, tmp_path
):
    asked = []

    class Screen:
        def __init__(self, _model, _device, extra, _terms):
            asked.append(extra)
            self.loops = 0

    def run_arm(arm, one, *_args):
        one.loops += len(arm)
        return {}

    monkeypatch.setattr(screen, "Screen", Screen)
    monkeypatch.setattr(screen, "run_arm", run_arm)
    monkeypatch.setattr(screen, "pinned_wavs", lambda: None)
    out = tmp_path / "out.json"
    arms = "retention,long_form"
    dry_screen("--device", "GPU", "--num-beams", "4", "--arms", arms, "--json", str(out))
    assert asked == [{"num_beams": 4}]
    report = json.loads(out.read_text())
    assert report["extra"] == {"num_beams": 4}
    assert {arm: report[arm]["loops"] for arm in arms.split(",")} == {
        "retention": 9,
        "long_form": 9,
    }


@pytest.mark.parametrize("flags", [("--num-beams", "0", "--device", "GPU"), ("--num-beams", "2")])
def test_a_beam_width_nothing_decodes_is_refused(dry_screen, capsys, flags):
    with pytest.raises(SystemExit):
        dry_screen(*flags)
    assert "beams" in capsys.readouterr().err


def test_the_model_compiles_into_the_cache_dir_named(dry_screen, tmp_path):
    cache = tmp_path / "cache"
    assert dry_screen("--cache-dir", str(cache)) == [cache]


def test_without_the_flag_the_shared_cache_stands(dry_screen):
    assert dry_screen() == [live_stt.MODELS_DIR / "openvino/cache"]
