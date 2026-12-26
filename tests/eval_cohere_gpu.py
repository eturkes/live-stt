#!/usr/bin/env python3
"""Which change makes `--level medium`'s recogniser faster on this machine's GPU, at equal text?

    source <intel-accel>/env.sh && source .envrc && \
        uv run python tests/eval_cohere_gpu.py [--arms A,B] [--json F]

16 settled pieces of the pinned narration + pause-free probe (`cohere_pieces.json`, 1-8 s) through
the shipped decode loop of cohere_asr.py, one process per arm. An arm = changes joined by `+`, none
in the shipped file yet:

- mask   float attention masks. The published graph has boolean ones, which the GPU plugin takes
         out of its fused attention: each new decoder length then builds its kernels again.
- io     half-precision encoder-to-decoder tensors, logits of the last position alone, the two
         encoder outputs that nobody reads gone.
- steps  the input padded to whole steps of 1.28 s in place of 4 s.
- low    the GPU queue at low priority, for the picture of a video call beside it.

Per run: the first decode of each piece in a fresh process without the driver's kernel cache (the
worst a session meets), two repeats, texts against the CPU's. The repeats come at one of two
speeds, 30 % apart, even from a cool board, so the arms run in rounds, there and back, and
`judge` reads the time each arm saves against the one before it, round by round. Exit 0 = every
text of the first arm is the CPU's, 1 = one is not, 2 = void: a power cut (openvino-accel.md), or
rounds that disagree by more than the margin can bear.
On-demand, ~26 min at a time the user names, a third of them on the GPU. `--device CPU --arms
shipped --rounds 1 --write` renews the texts.
"""

import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]

import cohere_asr  # noqa: E402
import live_stt  # noqa: E402
import replay  # noqa: E402
from tests import eval_asr_screen as screen  # noqa: E402
from tests import eval_power_cut as power  # noqa: E402

PIECES = ROOT / "tests" / "cohere_pieces.json"
ARMS = ("shipped", "mask", "mask+io", "mask+io+steps", "mask+io+steps+low")
CHANGES = ("mask", "io", "steps", "low")
STEP = 128  # frames; 16 encoder positions, the block the GPU's matrix units take
REPEATS = 2
ROUNDS = 4
REST_S = 20  # before each run
COOL_C = 62.0  # and until the board reads this: idle it reads 53-60, a run from 66 took 45 % longer
COOL_WAIT_S = 600
TIMES = ("first_s", "repeat_s")
MARGIN = 0.05


def float_masks(model) -> int:
    """Boolean attention masks -> 0 | -inf, the same sum; returns how many attentions changed."""
    import openvino  # noqa: PLC0415
    from openvino import opset13 as ops  # noqa: PLC0415

    done: dict[tuple[str, int], object] = {}
    count = 0
    for op in model.get_ordered_ops():
        if op.get_type_name() != "ScaledDotProductAttention" or op.get_input_size() < 4:
            continue
        mask = op.input(3)
        if mask.get_element_type() != openvino.Type.boolean:
            continue
        source = mask.get_source_output()
        key = (source.get_node().get_friendly_name(), source.get_index())
        if key not in done:
            chosen = ops.select(source, np.float32(0), np.float32(-np.inf))
            done[key] = chosen.output(0)
        mask.replace_source_output(done[key])
        count += 1
    model.validate_nodes_and_infer_types()
    return count


def lean_io(model) -> None:
    """Half-precision cross tensors, one row of logits, no output that nobody reads."""
    import openvino  # noqa: PLC0415
    from openvino import opset13 as ops  # noqa: PLC0415

    for port in [p for p in model.outputs if p.get_any_name().endswith("_hidden")]:
        model.remove_result(port.get_node())
    for port in model.outputs:
        if port.get_any_name() == "logits":
            head = port.get_node().input_value(0).get_node().input(0)
            last = ops.slice(head.get_source_output(), [-1], [np.iinfo(np.int64).max], [1], [1])
            head.replace_source_output(last.output(0))
        elif port.get_any_name().startswith("cross_"):
            names, result = port.get_names(), port.get_node()
            source = result.input_value(0)
            source.set_names(set())
            half = ops.convert(source, "f16")
            half.output(0).set_names(names)
            result.input(0).replace_source_output(half.output(0))
    for port in model.inputs:
        if port.get_any_name().startswith("cross_"):
            parameter = port.get_node()
            readers = list(parameter.output(0).get_target_inputs())
            parameter.set_element_type(openvino.Type.f16)
            full = ops.convert(parameter, "f32")
            for reader in readers:
                reader.replace_source_output(full.output(0))
    model.validate_nodes_and_infer_types()


class EditedCore:
    """What cohere_asr.py takes for openvino.Core: it edits each graph before the compile."""

    def __init__(self, core, changes: list[str]):
        self.core, self.changes = core, changes

    def compile_model(self, path: Path, device: str, config: dict):
        model = self.core.read_model(path)
        if "mask" in self.changes and not float_masks(model):
            raise RuntimeError(f"{path.name} has no boolean attention mask")
        if "io" in self.changes:
            lean_io(model)
        if "low" in self.changes and device != "CPU":
            config = {**config, "GPU_QUEUE_PRIORITY": "LOW"}
        return self.core.compile_model(model, device, config)


def pieces() -> list[tuple[str, int, np.ndarray, str]]:
    """(wav, index, samples, the CPU's text) of each committed piece, from hash-checked audio."""
    audio = {
        "gongitsune_01": replay.load_wav_f32_16k(screen.pinned_wavs()["01"][1]),
        "retention_probe": screen.retention_probe()[0],
    }
    rows = json.loads(PIECES.read_text(encoding="utf-8"))
    return [
        (wav, i, audio[wav][start:stop], text)
        for wav, spans in rows.items()
        for i, (start, stop, text) in enumerate(spans)
    ]


def run_arm(arm: str, device: str) -> dict:
    """One arm in this process: load, one pass over the pieces, then the repeats."""
    import openvino  # noqa: PLC0415

    changes = [] if arm == "shipped" else arm.split("+")
    if unknown := set(changes) - set(CHANGES):
        raise SystemExit(f"unknown change: {', '.join(sorted(unknown))}")
    if "steps" in changes:
        cohere_asr.FRAME_STEP = STEP
    core = EditedCore(openvino.Core(), changes)
    with power.watch() as limits:
        begin = time.monotonic()
        with mock.patch.object(openvino, "Core", lambda: core):
            model = cohere_asr.CohereTranscriber(live_stt.COHERE_DIR, device)
        loaded = time.monotonic()
        rows = [{"s": len(x) / live_stt.SAMPLE_RATE, "decode_s": []} for _, _, x, _ in pieces()]
        for _ in range(1 + REPEATS):
            for row, (_, _, samples, text) in zip(rows, pieces(), strict=True):
                start = time.monotonic()
                row["text"] = model.transcribe(samples, "ja")
                row["decode_s"].append(round(time.monotonic() - start, 3))
                row["same"] = row.get("same", True) and row["text"] == text
        end = time.monotonic()
    return {
        "arm": arm,
        "load_s": round(loaded - begin, 1),
        "first_s": round(sum(r["decode_s"][0] for r in rows), 2),
        "repeat_s": round(sum(statistics.median(r["decode_s"][1:]) for r in rows), 2),
        "repeat_max_s": max(max(r["decode_s"][1:]) for r in rows),
        "same": sum(r["same"] for r in rows),
        "of": len(rows),
        "cut": power.cut_during(limits, begin, end),
        "sensor_c": [limits[0][2], limits[-1][2]] if limits else None,
        "rows": rows,
    }


def rest() -> None:
    time.sleep(REST_S)
    until = time.monotonic() + COOL_WAIT_S
    while power.board_c() > COOL_C and time.monotonic() < until:
        time.sleep(2)


def saved(before: list[dict], after: list[dict], key: str) -> tuple[float, float]:
    """The share of the time saved: its mean over the rounds, and that mean's standard error."""
    shares = [1 - b[key] / a[key] for a, b in zip(before, after, strict=True)]
    return statistics.mean(shares), statistics.stdev(shares) / len(shares) ** 0.5


def judge(before: list[dict], after: list[dict]) -> str:
    """Does the change between two arms belong in cohere_asr.py? `low` has to cost nothing alone."""
    if any(run["cut"] for run in before + after):
        return "void: a power cut"
    if any(run["same"] < run["of"] for run in after):
        return "refused: another text"
    shares = [saved(before, after, key) for key in TIMES]
    settled = [mean for mean, error in shares if error <= max(MARGIN / 2, abs(mean) / 4)]
    if min(settled, default=0) < -MARGIN:
        return "refused: slower"  # one time settles that, whatever the other one does
    if len(settled) < len(shares):
        return "void: the rounds disagree"
    if max(settled) > MARGIN:
        return "ships"
    return "ships: costs nothing" if after[0]["arm"].endswith("low") else "refused: no gain"


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--arms", default=",".join(ARMS), help="Arms, in order (default: all).")
    ap.add_argument("--rounds", type=int, default=ROUNDS, help="Runs of each arm.")
    ap.add_argument("--device", default=live_stt.COHERE_DEVICE, choices=("GPU", "CPU"))
    ap.add_argument("--json", type=Path, help="Write every row here.")
    ap.add_argument("--write", action="store_true", help="Renew the texts (one arm).")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if error := live_stt.check_device("whisper", args.device):
        raise SystemExit(f"absent: {error}")
    if not live_stt.COHERE_DIR.exists():
        raise SystemExit(f"absent: {live_stt.COHERE_DIR} (models/README.md)")
    if args.worker:
        print(json.dumps(run_arm(args.arms, args.device), ensure_ascii=False))
        return 0
    arms = args.arms.split(",")
    if len(arms) > 1 and args.rounds < 2:
        ap.error("two arms need two rounds: one run each says nothing about its error")
    runs: dict[str, list[dict]] = {arm: [] for arm in arms}
    for turn in range(args.rounds):
        for arm in reversed(arms) if turn % 2 else arms:
            rest()
            # A fresh process per run: no kernel of the run before it, in memory or on the disk.
            line = subprocess.run(  # noqa: S603
                [sys.executable, __file__, "--worker", "--arms", arm, "--device", args.device],
                env={**os.environ, "NEO_CACHE_PERSISTENT": "0"},
                stdout=subprocess.PIPE,
                text=True,
                check=True,
            ).stdout.splitlines()[-1]
            runs[arm].append(json.loads(line))
            print(json.dumps({k: v for k, v in runs[arm][-1].items() if k != "rows"}), flush=True)
            if args.json:
                args.json.write_text(json.dumps(runs, ensure_ascii=False, indent=1), "utf-8")
    verdicts = []
    for before, after in itertools.pairwise(arms):
        verdicts.append(judge(runs[before], runs[after]))
        shares = [saved(runs[before], runs[after], key) for key in TIMES]
        told = ", ".join(
            f"{key} saves {mean:+.1%} ± {error:.1%}"
            for key, (mean, error) in zip(TIMES, shares, strict=True)
        )
        print(f"{after} against {before}: {told}: {verdicts[-1]}")
    first = runs[arms[0]]
    if args.write:
        texts = iter([row["text"] for row in first[0]["rows"]])
        spans = json.loads(PIECES.read_text(encoding="utf-8"))
        renewed = {w: [[a, b, next(texts)] for a, b, _ in rows] for w, rows in spans.items()}
        PIECES.write_text(json.dumps(renewed, ensure_ascii=False, indent=1) + "\n", "utf-8")
    if any(run["cut"] for run in first) or any(v.startswith("void") for v in verdicts):
        return 2
    return int(any(run["same"] < run["of"] for run in first))


if __name__ == "__main__":
    raise SystemExit(main())
