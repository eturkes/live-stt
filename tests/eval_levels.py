"""What a level above local publishes, through the real worker, hearer, text leg and recogniser.

    uv run --with pykakasi==2.3.0 python tests/eval_levels.py [--level L] [--legs L] [--json F]

Audio arrives at the speed of speech, so every deadline, queue and fallback runs as live.
Needs the accelerator prelude, a codex login and the network; one session's NPU load, and
at medium the GPU's.

- `long_form`  「ごん狐」 sections 01 + 03, one-way.
- `bilingual`  `--clips` FLEURS clips of each language in turn, 1.5 s apart, --two-way, every
               clip at one loudness (`_leveled`).

Reported per leg: SRC and TGT counts, pieces left to the local text, reading-level CER of
the published source (characters for English), and the settling of a piece → its lines.
Exit 1 when a leg misses its bar: a TGT per SRC, p50 <= 4 s and p90 <= 6 s, whisper's update p90
inside its cadence, Japanese CER at most 0.005 over the hearer's clip record (BARS), English no
worse than turbo's 0.0247. Exit 2 = void, whatever the bars say: the laptop cut its power during
a leg (openvino-accel.md) → again, from under 63 °C with nothing else running.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import eval_asr_screen as screen  # noqa: E402

import live_stt  # noqa: E402
import replay  # noqa: E402
from tests import eval_power_cut as power  # noqa: E402

BLOCK = live_stt.SAMPLE_RATE // 10
GAP_S = 1.5
MARGIN = 0.005
# Reading CER of the hearer itself over the same audio. FLEURS = the leg's own 30 clips, each heard
# whole: they read harder than the 150 they come from (Cohere 0.0243 against 0.0188), and 22
# characters are one reference's citation, which no hearer reads as it is written.
CLIPS = 30
BARS = {
    "best": {"long_form": {"ja": 0.0412}, "bilingual": {"ja": 0.0274, "en": 0.0247 - MARGIN}},
    "medium": {"long_form": {"ja": 0.0484}, "bilingual": {"ja": 0.0243, "en": 0.0247 - MARGIN}},
}
LATENCY_BAR = (4.0, 6.0)
CADENCE_S = live_stt.VAC_CHUNK_S  # whisper's updates beside the second hearer, p90


class _Timed(live_stt.SecondHearer):
    """The shipped slot, remembering which piece it is publishing."""

    piece: live_stt._Piece | None = None

    async def run(self) -> None:
        get = self.queue.get

        async def watched() -> live_stt._Piece | None:
            self.piece = await get()
            return self.piece

        self.queue.get = watched  # type: ignore[method-assign]
        await super().run()


def _long_form() -> tuple[np.ndarray, dict[str, str]]:
    sections = screen.pinned_wavs()
    parts, refs = [], []
    for key in screen.LONG_FORM_SECTIONS:
        section, wav, _ = sections[key]
        parts += [replay.load_wav_f32_16k(wav), _silence()]
        refs.append(section["reference"]["text"])
    return np.concatenate(parts), {"ja": "".join(refs)}


def _bilingual(clips: int) -> tuple[np.ndarray, dict[str, str]]:
    by_lang = {
        lang: [c for c in screen.fleurs_clips() if c["lang"] == lang][:clips]
        for lang in ("ja", "en")
    }
    parts = []
    for pair in zip(by_lang["ja"], by_lang["en"], strict=True):
        for clip in pair:
            parts += [_leveled(replay.load_wav_f32_16k(clip["wav"])), _silence()]
    return np.concatenate(parts), {k: " ".join(c["ref"] for c in v) for k, v in by_lang.items()}


def _leveled(pcm: np.ndarray) -> np.ndarray:
    """The clip with its speech at the level the detector aims for, as talkers of one room are.

    FLEURS holds most Japanese clips near -17 dBFS and most English ones near -55. The detector
    follows the loud one and loses 16 % of the quiet one's speech, so the raw clips grade the
    detector where the bars speak of the hearer.
    """
    windows = pcm[: len(pcm) // 512 * 512].reshape(-1, 512)
    level = np.percentile(np.sqrt(np.mean(windows**2, axis=1)), live_stt.VAD_LEVEL_PERCENTILE)
    return np.clip(pcm * (10 ** (live_stt.VAD_TARGET_DBFS / 20) / level), -1, 1).astype(np.float32)


def _silence() -> np.ndarray:
    return np.zeros(int(GAP_S * live_stt.SAMPLE_RATE), dtype=np.float32)


async def run_leg(
    pcm: np.ndarray, two_way: bool, device: str, transcript: Path, level: str
) -> dict:
    """One session over `pcm` at the speed of speech → each piece's wait + the machine's load."""
    rec = live_stt.load_recognizer("whisper", device, two_way)
    detector = live_stt.LanguageDetector() if two_way else None
    vad, window = live_stt.make_vad()
    state, audio_q = live_stt.State(), live_stt.AudioQueue()
    out, context = live_stt.TranscriptFile(transcript), live_stt.SessionContext()
    sources = ("ja", "en") if two_way else None
    translator = live_stt.CodexTranslator(context, out, sources=sources)
    backends = (
        [live_stt.CohereHearer()]
        if level == "medium"
        else [live_stt.CodexHearer("", two_way) for _ in range(live_stt.HEAR_STREAMS)]
    )
    hearer = _Timed(backends, state, out, translator, context, level)
    rows: dict[int, dict] = {}
    decodes: list[float] = []
    emit = live_stt.emit_line

    def timed(tag, seq, *args, **kwargs) -> None:
        """Settling → source line, and → translation: a local piece's comes from the text leg."""
        if tag == "SRC":
            assert hearer.piece is not None
            seconds = len(hearer.piece.pcm) / live_stt.SAMPLE_RATE
            rows[seq] = {"s": seconds, "at": hearer.piece.settled_at, "tgt": None}
        rows[seq][tag.lower()] = time.monotonic() - rows[seq]["at"]
        emit(tag, seq, *args, **kwargs)

    live_stt.emit_line = timed
    try:
        legs = (translator, *backends)
        if not all(await asyncio.gather(*(leg.start() for leg in legs))):
            raise SystemExit("absent: a codex login that translates, or the level's hearer")
        work = asyncio.create_task(
            live_stt.worker(
                rec, vad, window, audio_q, state, out, translator,
                context=context, detector=detector, hearer=hearer,
                on_update=lambda *fields: decodes.append(fields[-1]),
            )
        )  # fmt: skip
        hear, translate = asyncio.create_task(hearer.run()), asyncio.create_task(translator.run())
        began = time.monotonic()
        for i in range(0, len(pcm), BLOCK):
            await asyncio.sleep(max(0.0, began + i / live_stt.SAMPLE_RATE - time.monotonic()))
            live_stt.enqueue_audio(audio_q, state, pcm[i : i + BLOCK])
        await live_stt.submit_audio_sentinel(audio_q)
        await work
        hearer.submit_sentinel()
        await hear
        translator.submit_sentinel()
        with contextlib.suppress(
            TimeoutError
        ):  # as the CLI's drain; the report counts what is left
            await asyncio.wait_for(translate, live_stt.TRANSLATE_TIMEOUT_S + 5)
        if state.stopping:
            raise RuntimeError("the session stopped itself")
    finally:
        live_stt.emit_line = emit
        await hearer.close()
        await translator.close()
        out.close()
    return {
        "rows": list(rows.values()),
        "drop": state.dropped,
        "q_s": round(audio_q.max_queued_samples / live_stt.SAMPLE_RATE, 2),
        "decode_s": [round(float(np.quantile(decodes, q)), 2) for q in (0.5, 0.9, 1.0)],
        "decodes": [round(d, 2) for d in decodes],
    }


def grade(level: str, leg: str, run: dict, transcript: str, refs: dict[str, str], kana) -> dict:
    rows = run["rows"]
    body = [line.split("] ", 1)[1] for line in transcript.splitlines()]
    events = [line.split(": ", 1) for line in body if not line.startswith("--")]
    texts = {tag: t for tag, t in ((e[0].replace(" <!>", ""), e[1]) for e in events)}
    sources = {tag.split()[1]: t for tag, t in texts.items() if tag.startswith("SRC")}
    targets = {tag.split()[1]: t for tag, t in texts.items() if tag.startswith("TGT")}
    waits = [row["tgt"] for row in rows if row["tgt"] is not None] or [float("inf")]
    held = max((row["src"] for row in rows), default=0.0)
    report: dict = {
        **{key: run[key] for key in ("drop", "q_s", "decode_s")},
        "src": len(sources),
        "tgt": len(targets),
        "local": sum(line.startswith("-- heard locally") for line in body),
        "markers": [line for line in body if line.startswith(("-- hearing", "-- translation"))],
        "last_src_s": round(held, 2),
        "wait_s": [round(float(np.quantile(waits, q)), 2) for q in (0.5, 0.9, 1.0)],
        "cer": {},
        "missed": [],
    }
    for lang, ref in refs.items():
        spoken = {n: live_stt._script(t) or "ja" for n, t in sources.items()}
        heard = " ".join(t for n, t in sources.items() if spoken[n] == lang)
        row = screen.score([(ref, heard)], kana if lang == "ja" else None)
        report["cer"][lang] = row["kana"]["cer"] if lang == "ja" else row["cer"]
        if report["cer"][lang] > BARS[level][leg][lang] + MARGIN:
            report["missed"].append(f"CER {lang}")
    if run["drop"]:  # the machine fell behind: the other numbers describe lost audio
        report["missed"].append("audio dropped")
    if set(sources) != set(targets):
        report["missed"].append("a TGT per SRC")
    if report["wait_s"][0] > LATENCY_BAR[0] or report["wait_s"][1] > LATENCY_BAR[1]:
        report["missed"].append("latency")
    if run["decode_s"][1] > CADENCE_S:
        report["missed"].append("whisper falls behind its cadence")
    return report


def preflight(level: str, device: str) -> str | None:
    """What the CLI checks before it loads; on the host it also names the GPU's OpenCL vendors."""
    devices = [device, *([live_stt.COHERE_DEVICE] if level == "medium" else [])]
    return live_stt.check_models("whisper", True, level) or next(
        filter(None, (live_stt.check_device("whisper", name) for name in devices)), None
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--level", choices=BARS, default="best")
    ap.add_argument("--legs", default="long_form,bilingual")
    ap.add_argument(
        "--clips", type=int, default=CLIPS, help=f"FLEURS clips per language; the bar is {CLIPS}'s"
    )
    ap.add_argument("--device", default=live_stt.ASR_DEVICE)
    ap.add_argument("--json", type=Path, help="Write the report here, with the transcripts.")
    args = ap.parse_args()
    if error := preflight(args.level, args.device):
        raise SystemExit(f"absent: {error}")
    kana, reports = screen._kana(), {}
    with screen.NPU_LOCK.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for leg in args.legs.split(","):
            pcm, refs = _long_form() if leg == "long_form" else _bilingual(args.clips)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "session.txt"
                two_way = leg == "bilingual"
                with power.watch() as limits:
                    begin = time.monotonic()
                    run = asyncio.run(run_leg(pcm, two_way, args.device, path, args.level))
                    end = time.monotonic()
                transcript = path.read_text("utf-8")
            report = grade(args.level, leg, run, transcript, refs, kana)
            report["power_cut"] = power.cut_during(limits, begin, end)
            print(leg, json.dumps(report, ensure_ascii=False))
            reports[leg] = {**report, **run, "transcript": transcript}
            if args.json:
                args.json.write_text(json.dumps(reports, ensure_ascii=False, indent=1), "utf-8")
    if any(report["power_cut"] for report in reports.values()):
        sys.exit(2)
    sys.exit(any(report["missed"] for report in reports.values()))


if __name__ == "__main__":
    main()
