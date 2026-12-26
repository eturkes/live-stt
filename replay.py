#!/usr/bin/env python3
"""Deterministic audio replay through the exact live-stt STT pipeline.

Feeds a WAV or Ogg Opus file (`--save-audio`'s recording) through
`live_stt.worker` — the same VAD + RingBuffer pre-pad re-slice the live mic
uses — and reports per-segment segmentation, decode latency, and transcript.
`worker` dispatches on the recogniser, so the engine
picks the path: `--engine whisper` drives the shipped VAC path (growing buffer,
LocalAgreement-2 commits), the sherpa engines drive the VAD-segment path.
The translation leg is omitted (translator=None): this exercises and
regression-tests the local STT half only.

This is a dev/regression tool, not part of the shipped app, so it is not a
console-script entry point. Run it directly:

    uv run python replay.py path/to.wav|.opus [--engine k2v2|parakeet|whisper] [--json]

Whisper needs both prelude halves, in order: source the accelerator's env.sh
(the user-level OpenVINO doc names it), then source .envrc from the repo root.
The first supplies the container's driver farm; the second clears PYTHONPATH and
strips shadowing tarball libraries from LD_LIBRARY_PATH (openvino-accel.md).

Determinism: for a given WAV + sherpa engine, segment boundaries (start, n) and
transcript text are reproducible (silero VAD + sherpa offline decode are
deterministic on CPU), which is why the goldens key on every clip for those
engines. Whisper reproduces per (clip, engine, DEVICE) -- measured on NPU, one
committed clip (`long`) -- so its golden row records the device it was produced
on and is not a claim about whisper anywhere else. Decode latency / RTF are
CPU-variable — reported for inspection, never used as a pass/fail signal (see
tests/test_replay.py).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import sys
import wave
from pathlib import Path

import numpy as np
import soundfile

from live_stt import (
    ASR_DEVICE,
    ASR_DEVICES,
    ENGINE_DIRS,
    SAMPLE_RATE,
    State,
    check_device,
    check_models,
    load_recognizer,
    make_vad,
    resample,
    worker,
)

# Model load is seconds; the regression test replays several clips per process,
# so cache one recognizer per engine and device. The VAD is stateful and must stay
# fresh per replay, so it is NOT cached.
_RECS: dict[tuple[str, str], object] = {}


def _recognizer(engine: str, device: str = ASR_DEVICE):
    rec = _RECS.get((engine, device))
    if rec is None:
        rec = load_recognizer(engine, device)
        _RECS[engine, device] = rec
    return rec


def load_wav_f32_16k(path: Path) -> np.ndarray:
    """Load a 16- or 32-bit PCM WAV as float32 mono at SAMPLE_RATE, via the live resampler.

    Mirrors the mic path's representation (float32 mono @ 16 kHz) so replayed
    audio enters `worker` exactly as live audio does. Channels are averaged to
    mono; rate conversion reuses live_stt.resample for pipeline fidelity.
    """
    with wave.open(str(path), "rb") as w:
        nchan = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        frames = w.getnframes()
        raw = w.readframes(frames)
    # readframes returns what the file holds: a truncated WAV ended early as an ordinary EOF.
    if len(raw) != frames * nchan * sw:
        raise ValueError(f"truncated WAV: header declares {frames} frames, payload holds fewer")
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width: {sw * 8}-bit (need 16 or 32)")
    if nchan > 1:
        data = data.reshape(-1, nchan).mean(axis=1).astype(np.float32)
    if sr != SAMPLE_RATE:
        data = resample(data, sr, SAMPLE_RATE)
    return np.ascontiguousarray(data, dtype=np.float32)


def load_audio_f32_16k(path: Path) -> np.ndarray:
    """`load_wav_f32_16k` for a `.wav`; anything else (`--save-audio`'s Opus) via libsndfile."""
    if path.suffix.lower() == ".wav":
        return load_wav_f32_16k(path)
    data, sr = soundfile.read(path, dtype="float32", always_2d=True)
    data = data.mean(axis=1, dtype=np.float32)
    if sr != SAMPLE_RATE:
        data = resample(data, sr, SAMPLE_RATE)
    return np.ascontiguousarray(data, dtype=np.float32)


async def _run_recognizer(
    samples: np.ndarray, rec, on_update=None, context=None, playback=False
) -> list[dict]:
    """Drive the real worker() with an already-loaded offline recognizer.

    ``on_update`` and ``context`` are forwarded untouched to `worker`; the first
    fires per streaming update on the VAC engines and never on the sherpa path.
    ``playback`` hears the audio as `live-stt --playback` does (`make_vad`).
    """
    vad, window = make_vad(playback=playback)
    audio_q: asyncio.Queue = asyncio.Queue()
    # Keep replay blocks well inside live AudioQueue's headroom. VAD framing is
    # unchanged, while bounded blocks let the feeder copy completed segments
    # from its 60 s ring before later long-form audio can evict them.
    for start in range(0, len(samples), SAMPLE_RATE):
        audio_q.put_nowait(samples[start : start + SAMPLE_RATE])
    audio_q.put_nowait(None)
    rows: list[dict] = []
    state = State()

    def on_segment(start, n, seg_len, decode_s, text):
        rows.append(
            {"start": start, "n": n, "seg_len": seg_len, "decode_s": decode_s, "text": text}
        )

    await worker(rec, vad, window, audio_q, state, None, None, on_segment, context, on_update)
    # worker() intentionally converts a stage exception into session shutdown
    # for the live app. Replay is an evaluator, so turn that signal back into a
    # hard failure rather than committing a partial/empty transcript as golden.
    if state.stopping:
        raise RuntimeError("STT worker failed during replay")
    return rows


async def _run(samples: np.ndarray, engine: str) -> list[dict]:
    """Compatibility wrapper used by replay's engine-keyed regression tests."""
    return await _run_recognizer(samples, _recognizer(engine))


def build_report(engine: str, wav: str, samples: np.ndarray, rows: list[dict]) -> dict:
    audio_s = len(samples) / SAMPLE_RATE
    total_decode_s = sum(r["decode_s"] for r in rows)
    segments = []
    for i, r in enumerate(rows, 1):
        dur_s = r["n"] / SAMPLE_RATE
        segments.append(
            {
                "idx": i,
                "start": r["start"],
                "n": r["n"],
                "seg_len": r["seg_len"],
                "start_s": r["start"] / SAMPLE_RATE,
                "end_s": (r["start"] + r["n"]) / SAMPLE_RATE,
                "dur_s": dur_s,
                "decode_s": r["decode_s"],
                "rtf": (r["decode_s"] / dur_s) if dur_s > 0 else 0.0,
                "text": r["text"],
            }
        )
    return {
        "wav": wav,
        "engine": engine,
        "audio_s": audio_s,
        "n_segments": len(rows),
        "n_nonempty": sum(1 for r in rows if r["text"]),
        "total_decode_s": total_decode_s,
        "overall_rtf": (total_decode_s / audio_s) if audio_s > 0 else 0.0,
        "segments": segments,
    }


def replay_recognizer(path, rec, engine: str, on_update=None, playback: bool = False) -> dict:
    """Replay a recording through the worker with an already-loaded recognizer.

    The real worker() prints its live `SRC n:` lines via emit_line; capture that
    stdout so replay's only output is its own report (keeps --json valid).
    """
    samples = load_audio_f32_16k(Path(path))
    with contextlib.redirect_stdout(io.StringIO()):
        rows = asyncio.run(_run_recognizer(samples, rec, on_update, playback=playback))
    return build_report(engine, str(path), samples, rows)


def replay_wav(
    path, engine: str = "k2v2", device: str = ASR_DEVICE, playback: bool = False
) -> dict:
    """Load a recording and replay it through the engine-keyed production pipeline.

    Default matches the CLI's, not live-stt's: the goldens key on the
    deterministic CPU engines.
    """
    return replay_recognizer(path, _recognizer(engine, device), engine, playback=playback)


def render(report: dict) -> str:
    lines = [
        f"replay: {report['wav']}  engine={report['engine']}  "
        f"audio={report['audio_s']:.2f}s  "
        f"segments={report['n_segments']} ({report['n_nonempty']} non-empty)  "
        f"decode={report['total_decode_s']:.3f}s  rtf={report['overall_rtf']:.3f}",
        "",
        f"  {'#':>2}  {'start':>8}  {'end':>8}  {'dur':>7}  {'decode':>7}  {'rtf':>6}  text",
    ]
    for s in report["segments"]:
        lines.append(
            f"  {s['idx']:>2}  {s['start_s']:>7.3f}s  {s['end_s']:>7.3f}s  "
            f"{s['dur_s']:>6.3f}s  {s['decode_s']:>6.3f}s  {s['rtf']:>6.3f}  "
            f"{s['text'] or '(empty)'}"
        )
    if not report["segments"]:
        lines.append("  (no speech segments detected)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("wav", help="Path to a WAV (PCM 16/32-bit) or Opus file, any rate/channels.")
    ap.add_argument(
        "--engine",
        choices=sorted(ENGINE_DIRS),
        default="k2v2",
        help=(
            "Local STT engine. Default k2v2 -- NOT the live-stt default (that is "
            "whisper); k2v2 is the deterministic CPU engine the goldens key on. "
            "Pass --engine whisper to replay the shipped VAC path."
        ),
    )
    ap.add_argument(
        "--asr-device",
        choices=ASR_DEVICES,
        default=ASR_DEVICE,
        help=f"OpenVINO device for --engine whisper (default: {ASR_DEVICE}), as in live-stt.",
    )
    ap.add_argument(
        "--playback",
        action="store_true",
        help="The recording comes from a --playback session: detect speech as that mode does.",
    )
    ap.add_argument("--json", action="store_true", help="Emit the report as JSON.")
    args = ap.parse_args()

    path = Path(args.wav)
    if not path.exists():
        print(f"Error: no such file: {path}", file=sys.stderr)
        sys.exit(1)
    # check_device rides with check_models because without it `--engine whisper`
    # on a box with no accel farm reaches openvino_genai and fails with a
    # ten-line native traceback about a missing NPU compiler loader. The
    # argument check runs first: it costs nothing, while check_device imports
    # OpenVINO and probes the requested device.
    err = check_models(args.engine) or check_device(args.engine, args.asr_device)
    if err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)

    report = replay_wav(path, args.engine, args.asr_device, args.playback)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render(report))


if __name__ == "__main__":
    main()
