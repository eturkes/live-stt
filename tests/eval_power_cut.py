#!/usr/bin/env python3
"""Does the laptop's power cut, and nothing else, make single NPU decodes take 10-43 s?

    source <intel-accel>/env.sh && source .envrc && \
        uv run python tests/eval_power_cut.py [--seconds 300] [--hogs N] [--json F]

One whisper decode per second on the shipped device, beside a reading of the chip's sustained
power limit every 0.2 s. The firmware lowers that limit to 6 W when a board sensor reaches
~73 C (openvino-accel.md). `--hogs` adds busy-loop processes to produce the heat; a machine
that is already loaded needs none. Exit 0 = every decode over 3.5 s overlaps a cut, 1 = one
does not (another cause exists), 2 = no cut happened, so the run says nothing.
On-demand: needs the weights + the NPU, and `--hogs` makes the laptop slow and hot.
"""

import argparse
import fcntl
import json
import multiprocessing
import statistics
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]

import live_stt  # noqa: E402
import replay  # noqa: E402
from tests.eval_retention import ENGINE, NPU_LOCK, WAV  # noqa: E402

SLOW_S = 3.5
THERMAL = Path("/sys/class/thermal")
SENSOR = "SEN1"  # the board sensor that trips


def burn():
    while True:
        pass


def board_c() -> float:
    """The board sensor's temperature; nan without one. Each boot numbers the zones anew."""
    for zone in THERMAL.glob("thermal_zone*"):
        if (zone / "type").read_text().strip() == SENSOR:
            return int((zone / "temp").read_text()) / 1e3
    return float("nan")


def sample(limits: list[tuple[float, float, float]], stop: threading.Event) -> None:
    while not stop.wait(0.2):
        watts = int(live_stt.POWER_LIMIT_FILE.read_text()) / 1e6
        limits.append((time.monotonic(), watts, board_c()))


@contextmanager
def watch() -> Iterator[list[tuple[float, float, float]]]:
    """The limit read beside a run (`cut_during` asks it); nothing where the file is absent."""
    limits: list[tuple[float, float, float]] = []
    stop = threading.Event()
    sampler = threading.Thread(target=sample, args=(limits, stop), daemon=True)
    if live_stt.POWER_LIMIT_FILE.exists():
        sampler.start()
    try:
        yield limits
    finally:
        stop.set()
        if sampler.is_alive():
            sampler.join()


def cut_during(limits, start: float, end: float) -> bool:
    """A cut anywhere in the span, the reading that was in force at its start included."""
    before = [row for row in limits if row[0] < start][-1:]
    span = before + [row for row in limits if start <= row[0] <= end]
    return any(watts * 1e6 <= live_stt.POWER_CUT_UW for _, watts, _ in span)


def onsets(limits) -> list[float]:
    """Sensor temperature at each fall into a cut that the run saw begin."""
    return [
        now[2]
        for last, now in zip(limits, limits[1:], strict=False)
        if now[1] * 1e6 <= live_stt.POWER_CUT_UW < last[1] * 1e6
    ]


def verdict(rows, limits) -> int:
    if any(row["seconds"] > SLOW_S and not row["cut"] for row in rows):
        return 1
    return 0 if any(watts * 1e6 <= live_stt.POWER_CUT_UW for _, watts, _ in limits) else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--hogs", type=int, default=0)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    audio = replay.load_wav_f32_16k(WAV)
    rate, rows = live_stt.SAMPLE_RATE, []
    hogs = [multiprocessing.Process(target=burn, daemon=True) for _ in range(args.hogs)]
    with NPU_LOCK.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        engine = live_stt.load_recognizer(ENGINE, live_stt.ASR_DEVICE)
        assert isinstance(engine, live_stt.WhisperEngine)
        with watch() as limits:
            try:
                for hog in hogs:
                    hog.start()
                begin = time.monotonic()
                while (start := time.monotonic()) - begin < args.seconds:
                    # 2-9 s windows, the buffer lengths the live path decodes.
                    at = len(rows) * rate % (len(audio) - 10 * rate)
                    clip = audio[at : at + (2 + len(rows) % 8) * rate]
                    metrics = engine.generate(clip, timestamps=True).perf_metrics
                    end = time.monotonic()
                    steps = [us / 1e3 for us in metrics.raw_metrics.token_infer_durations]
                    rows.append(
                        {
                            "at": round(start - begin, 1),
                            "seconds": round(end - start, 2),
                            "encoder_ms": round(metrics.get_encode_inference_duration().mean),
                            "step_ms": round(statistics.median(steps), 1),
                            "cut": cut_during(limits, start, end),
                        }
                    )
                    time.sleep(max(0.0, 1 - (end - start)))
            finally:
                for hog in hogs:
                    if hog.pid is not None:
                        hog.kill()
                        hog.join()
    report: dict = {"hogs": args.hogs, "onset_sensor_c": onsets(limits), "rows": rows}
    for name, cut in (("full power", False), ("power cut", True)):
        if group := [row for row in rows if row["cut"] is cut]:
            report[name] = {"decodes": len(group)} | {
                key: [statistics.median(v), max(v)]
                for key in ("seconds", "encoder_ms", "step_ms")
                if (v := [row[key] for row in group])
            }
            print(f"{name}: {report[name]}  (median, max)")
    print(f"cuts began at sensor {report['onset_sensor_c']} C")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    return verdict(rows, limits)


if __name__ == "__main__":
    raise SystemExit(main())
