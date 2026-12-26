"""eval_cohere_gpu.py: what an arm changes, and its rule for what ships."""

from __future__ import annotations

import json
import types

import numpy as np
import openvino
import pytest

import live_stt
from tests import eval_cohere_gpu as bench


@pytest.mark.parametrize("changes", [["shipped"], ["published"], ["steps"], ["steps", "low"]])
def test_an_arm_times_a_first_pass_and_the_repeats_and_reads_every_text(
    monkeypatch, changes
) -> None:
    shipped_step = bench.cohere_asr.FRAME_STEP
    clips = [np.zeros(16000, np.float32), np.zeros(32000, np.float32)]
    answers = {16000: ["一。"] * 3, 32000: ["二。", "三。", "二。"]}
    compiled = []

    class Core:
        read_model = None

        def compile_model(self, model, device, config) -> None:
            compiled.append((model, device, config))

    class Transcriber:
        def __init__(self, model_dir, device) -> None:
            assert (model_dir, device) == (live_stt.COHERE_DIR, "GPU")
            core = openvino.Core()  # what cohere_asr.py builds its graphs with
            core.compile_model(bench.cohere_asr._for_gpu("graph"), "GPU", {"CACHE_DIR": "c"})

        def transcribe(self, samples, language) -> str:
            step = bench.STEP if "steps" in changes else shipped_step
            assert (language, bench.cohere_asr.FRAME_STEP) == ("ja", step)
            return answers[len(samples)].pop(0)

    rows = [("a", 0, clips[0], "一。"), ("a", 1, clips[1], "二。")]
    monkeypatch.setattr(bench, "pieces", lambda: rows)
    monkeypatch.setattr(bench.cohere_asr, "FRAME_STEP", shipped_step)
    monkeypatch.setattr(bench.cohere_asr, "CohereTranscriber", Transcriber)
    monkeypatch.setattr(bench.cohere_asr, "_for_gpu", lambda graph: f"edited {graph}")
    monkeypatch.setattr(live_stt, "POWER_LIMIT_FILE", live_stt.COHERE_DIR / "absent")
    monkeypatch.setattr(openvino, "Core", Core)
    report = bench.run_arm("+".join(changes), "GPU")
    graph = "graph" if "published" in changes else "edited graph"
    low = {"GPU_QUEUE_PRIORITY": "LOW"} if "low" in changes else {}
    assert compiled == [(graph, "GPU", {"CACHE_DIR": "c"} | low)]
    assert (report["same"], report["of"], report["cut"]) == (1, 2, False)  # a repeat counts too
    assert [len(row["decode_s"]) for row in report["rows"]] == [1 + bench.REPEATS] * 2
    assert openvino.Core is Core  # the patch ends with the arm


def runs(
    name: str = "steps",
    first: float | list[float] = 10.0,
    repeat: float | list[float] = 8.0,
    cut: tuple[int, ...] = (),
    same: int = 16,
) -> list[dict]:
    """Four rounds of one arm; a time is one number, or one per round."""
    times = [four if isinstance(four, list) else [four] * 4 for four in (first, repeat)]
    return [
        {"arm": name, "first_s": a, "repeat_s": b, "same": same, "of": 16, "cut": i in cut}
        for i, (a, b) in enumerate(zip(*times, strict=True))
    ]


@pytest.mark.parametrize(
    ("after", "verdict"),
    [
        (runs(first=9.0), "ships"),
        (runs(repeat=7.0), "ships"),
        (runs(first=[9.0, 9.4, 8.7, 9.1]), "ships"),
        (runs(first=[5.0, 6.2, 4.9, 6.3]), "ships"),  # a large gain bears a larger error
        (runs(first=9.8, repeat=7.8), "refused: no gain"),
        (runs(first=5.0, repeat=8.6), "refused: slower"),
        (runs(first=10.6, repeat=5.0), "refused: slower"),
        (runs(first=[8.0, 10.6, 8.1, 10.7]), "void: the rounds disagree"),
        (runs(repeat=[7.0, 8.4, 8.6, 7.1]), "void: the rounds disagree"),
        (runs(first=[10.0, 10.0, 8.0, 8.0]), "void: the rounds disagree"),
        (runs(first=12.0, repeat=[7.0, 8.4, 8.6, 7.1]), "refused: slower"),
        (runs(first=[10.0, 13.0, 10.1, 12.9], repeat=7.0), "void: the rounds disagree"),
        (runs(first=5.0, repeat=4.0, same=15), "refused: another text"),
        (runs(first=5.0, repeat=4.0, cut=(2,)), "void: a power cut"),
        (runs("low", first=10.3), "ships: costs nothing"),
        (runs("low", first=10.6), "refused: slower"),
    ],
)
def test_a_change_ships_on_equal_text_and_a_gain_that_costs_nothing_elsewhere(
    after, verdict
) -> None:
    assert bench.judge(runs("shipped"), after) == verdict


def test_a_cut_in_the_arm_before_voids_the_comparison() -> None:
    assert bench.judge(runs("shipped", cut=(0,)), runs(first=5.0)) == "void: a power cut"


def test_a_machine_that_slows_down_over_the_rounds_moves_no_verdict() -> None:
    before = runs("shipped", first=[10.0, 11.0, 12.0, 13.0], repeat=[8.0, 8.8, 9.6, 10.4])
    after = runs(first=[9.0, 9.9, 10.8, 11.7], repeat=[8.0, 8.8, 9.6, 10.4])
    mean, error = bench.saved(before, after, "first_s")
    assert (mean, error) == (pytest.approx(0.1), pytest.approx(0, abs=1e-12))
    assert bench.judge(before, after) == "ships"


def drive(monkeypatch, tmp_path, arms: dict[str, list[dict]]) -> tuple[int, list]:
    """main() over arms whose runs are given: its exit code, and what it did in order."""
    asked, left = [], {name: list(reports) for name, reports in arms.items()}

    def run_worker(command, env, **_kwargs):
        name = command[command.index("--arms") + 1]
        asked.append((name, env["NEO_CACHE_PERSISTENT"]))
        report = json.dumps(left[name].pop(0))
        return types.SimpleNamespace(stdout="a line of the driver\n" + report)

    monkeypatch.setattr(live_stt, "check_device", lambda *_a: None)
    monkeypatch.setattr(live_stt, "COHERE_DIR", tmp_path)
    monkeypatch.setattr(bench, "rest", lambda: asked.append("rest"))
    monkeypatch.setattr(bench.subprocess, "run", run_worker)
    monkeypatch.setattr(bench.sys, "argv", ["eval_cohere_gpu.py", "--arms", ",".join(arms)])
    return bench.main(), asked


@pytest.mark.parametrize(
    ("shipped", "steps", "code"),
    [
        (runs("shipped"), runs(first=9.0), 0),
        (runs("shipped", same=15), runs(first=9.0), 1),
        (runs("shipped"), runs(first=9.0, cut=(1,)), 2),
        (runs("shipped"), runs(first=[8.0, 10.6, 8.1, 10.7]), 2),
    ],
)
def test_the_arms_run_there_and_back_and_the_exit_code_tells_a_void_run(
    monkeypatch, tmp_path, shipped, steps, code
) -> None:
    """One rested process per run, each without the driver's kernel cache."""
    got, asked = drive(monkeypatch, tmp_path, {"shipped": shipped, "steps": steps})
    assert got == code
    there, back = [("shipped", "0"), ("steps", "0")], [("steps", "0"), ("shipped", "0")]
    assert asked[1::2] == (there + back) * 2
    assert asked[::2] == ["rest"] * 8


def test_every_arm_is_judged_against_the_first(monkeypatch, tmp_path, capsys) -> None:
    arms = {"shipped": runs("shipped"), "steps": runs(first=5.0), "low": runs("low", first=9.0)}
    assert drive(monkeypatch, tmp_path, arms)[0] == 0
    verdicts = [line for line in capsys.readouterr().out.splitlines() if " against " in line]
    assert [line.split(":")[0] for line in verdicts] == [
        "steps against shipped",
        "low against shipped",
    ]
    assert all(line.endswith(": ships") for line in verdicts)


@pytest.mark.parametrize(
    ("board", "waits"),
    [
        ([66.0, 63.0, 62.1, 62.0], 3),  # until the board is cool, and no longer
        ([float("nan")], 0),  # a machine without the sensor
        ([70.0] * 400, bench.COOL_WAIT_S // 2),  # other work keeps it warm: the bound ends it
    ],
)
def test_a_run_starts_rested_and_from_a_cool_board(monkeypatch, board, waits) -> None:
    clock, readings = [0.0], iter(board)
    monkeypatch.setattr(bench.power, "board_c", lambda: next(readings))
    monkeypatch.setattr(bench.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(bench.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    bench.rest()
    assert clock[0] == bench.REST_S + 2 * waits


def test_two_arms_of_one_round_are_no_comparison(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(live_stt, "check_device", lambda *_a: None)
    monkeypatch.setattr(live_stt, "COHERE_DIR", tmp_path)
    monkeypatch.setattr(bench.sys, "argv", ["eval_cohere_gpu.py", "--rounds", "1"])
    with pytest.raises(SystemExit) as stop:
        bench.main()
    assert stop.value.code == 2


def test_the_committed_pieces_fit_the_recogniser_and_name_their_text() -> None:
    rows = [row for rows in json.loads(bench.PIECES.read_text("utf-8")).values() for row in rows]
    assert len(rows) == 16
    for start, stop, text in rows:
        assert 0 <= start < stop <= start + live_stt.COHERE_MAX_S * live_stt.SAMPLE_RATE
        assert live_stt.caption_defect(text, "<|ja|>") is None
        assert text
