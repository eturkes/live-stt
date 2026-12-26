"""Queue: Publish long utterances at settled segments — worker contract a/b/c."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

import live_stt
from streaming import Segment, StreamingProcessor

WINDOW = live_stt.SAMPLE_RATE // 2
CLEAN = tuple("あいうえおかきく")
BAD = "I think you said the HDMI is broken, right?"
GOOD = "今日は会議で新しい計画について話しました。"


class _Vad:
    def __init__(self, script: Sequence[bool]):
        self.script = tuple(script)
        self.calls = 0
        self.queued = 0

    def accept_waveform(self, _samples: np.ndarray) -> None:
        was_speech = self.is_speech_detected()
        self.calls += 1
        if was_speech and not self.is_speech_detected():
            self.queued += 1

    def is_speech_detected(self) -> bool:
        return self.calls > 0 and self.script[min(self.calls, len(self.script)) - 1]

    def empty(self) -> bool:
        return self.queued == 0

    def pop(self) -> None:
        assert self.queued, "VAD popped a segment that did not close"
        self.queued -= 1


class _Recognizer:
    """PCM labels bind each span to retained audio; cuts cannot replay old text."""

    def __init__(self, labels: Sequence[str], *, reverse: Sequence[str] | None = None):
        self.labels = {i + 1: text for i, text in enumerate(labels)}
        self.reverse = None if reverse is None else dict(enumerate(reverse, 1))
        self.languages: list[str | None] = []

    def decode_segments(
        self, samples: np.ndarray, language: str | None = None
    ) -> tuple[str, list[Segment]]:
        self.languages.append(language)
        mapping = self.reverse if language == "en" and self.reverse is not None else self.labels
        changes = np.flatnonzero(np.diff(samples)) + 1
        edges = [0, *changes.tolist(), len(samples)]
        spans = []
        for start, stop in zip(edges, edges[1:], strict=False):
            text = mapping.get(int(samples[start]), "")
            if text:
                spans.append(
                    Segment(start / live_stt.SAMPLE_RATE, stop / live_stt.SAMPLE_RATE, text)
                )
        return "".join(span.text for span in spans), spans


class _ForcedRecognizer:
    def __init__(self) -> None:
        self.calls = 0

    def decode_segments(
        self, samples: np.ndarray, language: str | None = None
    ) -> tuple[str, list[Segment]]:
        self.calls += 1
        # LA2 alone commits; the stable prefix leaves with its audio on a forced cut.
        prefix = "確定" if np.any(samples == 1) else ""
        return prefix + chr(ord("あ") + self.calls), []


class _Detector:
    def __init__(self, outcomes: Sequence[str | None], vad: _Vad):
        self.outcomes = tuple(outcomes)
        self.vad = vad
        self.calls: list[int] = []
        self.accepted_at: int | None = None

    def decide(self, _pcm: np.ndarray) -> str | None:
        index = len(self.calls)
        assert index < len(self.outcomes), "detector ran beyond the scripted acceptance schedule"
        self.calls.append(self.vad.calls)
        label = self.outcomes[index]
        if label is not None:
            self.accepted_at = self.vad.calls
        return label


@dataclass(frozen=True)
class _Line:
    seq: int
    text: str
    held: bool
    window: int
    accepted_at: int | None


@dataclass
class _Run:
    state: live_stt.State
    vad: _Vad
    rec: Any
    lines: list[_Line] = field(default_factory=list)
    submitted: list[tuple[int, str, str | None]] = field(default_factory=list)
    observed: list[tuple[str, int]] = field(default_factory=list)
    raw: list[str] = field(default_factory=list)
    commits: list[str] = field(default_factory=list)
    trimmed: list[str] = field(default_factory=list)
    forced_at: list[int] = field(default_factory=list)
    processors: list[StreamingProcessor] = field(default_factory=list)
    detector: _Detector | None = None


class _Translator:
    def __init__(self, run: _Run):
        self.run = run

    def submit(self, seq: int, text: str, source: str | None = None) -> None:
        assert self.run.lines[-1].seq == seq, "translator submission preceded SRC publication"
        self.run.submitted.append((seq, text, source))


class _Context:
    def __init__(self, run: _Run):
        self.run = run

    def observe_ja(self, text: str) -> None:
        self.run.observed.append((text, self.run.vad.calls))


def _drive(
    monkeypatch: pytest.MonkeyPatch,
    labels: Sequence[str],
    *,
    close: bool = True,
    trim_s: float = 1.0,
    script: Sequence[bool] | None = None,
    outcomes: Sequence[str | None] | None = None,
    reverse: Sequence[str] | None = None,
    recognizer: Any | None = None,
    tail: str = "",
    translate: bool = True,
) -> _Run:
    speech = list(script) if script is not None else [True] * len(labels)
    blocks = [np.full(WINDOW, i + 1, dtype=np.float32) for i in range(len(labels))]
    assert len(speech) == len(blocks)
    if close:
        speech.append(False)
        blocks.append(np.zeros(WINDOW, dtype=np.float32))
    if tail:
        assert not close
        blocks.append(np.full(WINDOW // 2, len(labels) + 1, dtype=np.float32))
    vad = _Vad(speech)
    rec: Any = (
        recognizer if recognizer is not None else _Recognizer([*labels, tail], reverse=reverse)
    )
    run = _Run(live_stt.State(), vad, rec)
    if outcomes is not None:
        run.detector = _Detector(outcomes, vad)
    trim_text = ""
    trim_at = 0

    def capture_line(tag: str, seq: int, text: str, _file: object, *, held: bool = False) -> None:
        assert tag == "SRC"
        accepted = None if run.detector is None else run.detector.accepted_at
        run.lines.append(_Line(seq, text, held, vad.calls, accepted))

    def capture_segment(_start: int, _n: int, _seg_len: int, _decode_s: float, text: str) -> None:
        run.raw.append(text)

    def capture_update(
        _buffer_s: float,
        _buffer_end_s: float,
        _commit_audio_s: float | None,
        text: str,
        _final: bool,
        _decode_s: float,
    ) -> None:
        nonlocal trim_text, trim_at
        run.commits.append(text)
        trim_text += text
        cut = len(trim_text) - len(run.processors[-1].emitted)
        if not _final and cut > trim_at:
            run.trimmed.append(trim_text[trim_at:cut])
            trim_at = cut
        forced = sum(processor.forced_trims for processor in run.processors)
        if forced > len(run.forced_at):
            run.forced_at.append(vad.calls)

    def make_processor(*, decode: Any, buffer_trim_s: float) -> StreamingProcessor:
        nonlocal trim_text, trim_at
        trim_text, trim_at = "", 0
        processor = StreamingProcessor(decode=decode, buffer_trim_s=buffer_trim_s)
        run.processors.append(processor)
        return processor

    monkeypatch.setattr(live_stt, "VAC_CHUNK_S", 0.5)
    monkeypatch.setattr(live_stt, "VAC_TRIM_S", trim_s)
    monkeypatch.setattr(live_stt, "VAD_PRE_PAD_S", 0.0)
    monkeypatch.setattr(live_stt, "StreamingProcessor", make_processor)
    monkeypatch.setattr(live_stt, "emit_line", capture_line)
    queue: asyncio.Queue = asyncio.Queue()
    for block in blocks:
        queue.put_nowait(block)
    queue.put_nowait(None)
    translator: Any = _Translator(run) if translate else None
    context: Any = _Context(run)
    detector: Any = run.detector
    asyncio.run(
        live_stt.worker(
            rec,
            vad,
            WINDOW,
            queue,
            run.state,
            None,
            translator=translator,
            context=context,
            on_segment=capture_segment,
            on_update=capture_update,
            detector=detector,
        )
    )
    assert not run.state.stopping, "real worker stopped on a harness/implementation exception"
    return run


def _texts(run: _Run) -> list[str]:
    return [line.text for line in run.lines]


def _trimmed(run: _Run) -> None:
    assert sum(processor.trims for processor in run.processors) > 0, "trim control did not fire"


@pytest.mark.parametrize("translate", [True, False], ids=["translator", "source-only"])
def test_trim_publishes_before_speech_end_and_submits_the_same_piece(
    monkeypatch: pytest.MonkeyPatch, translate: bool
) -> None:
    run = _drive(monkeypatch, CLEAN, translate=translate)

    _trimmed(run)
    assert run.lines[0].window == 3, "the first trimmed piece waited past its non-final VAC update"
    assert run.lines[0].text == "あい"
    assert run.lines[-1].window == len(CLEAN) + 1
    assert "".join(_texts(run)) == "".join(CLEAN)
    expected = [(line.seq, line.text) for line in run.lines] if translate else []
    assert [(seq, text) for seq, text, _ in run.submitted] == expected


def test_generated_raw_pieces_reconstruct_the_untrimmed_utterance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(3210)  # noqa: S311 — repeatable generated inputs
    for case in range(24):
        labels = tuple(
            rng.choice(tuple("あいうえおかきくけこ")) for _ in range(rng.randrange(8, 29))
        )
        trim_s = rng.choice((0.5, 1.0, 1.5, 2.5))
        close = bool(case % 2)
        control = _drive(monkeypatch, labels, trim_s=60.0, close=close)
        split = _drive(monkeypatch, labels, trim_s=trim_s, close=close)

        expected = "".join(labels)
        _trimmed(split)
        assert control.raw == split.raw == [expected], (case, trim_s, close)
        assert "".join(split.commits) == "".join(control.commits) == expected
        assert "".join(_texts(split)) == expected


def test_on_segment_keeps_one_whole_raw_observation_per_utterance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _drive(monkeypatch, CLEAN)

    _trimmed(run)
    assert run.raw == ["".join(CLEAN)]
    assert "".join(run.commits) == run.raw[0]


class _Phantom(_Recognizer):
    """Whisper on audio without speech: a stock reply of its own."""

    def decode_segments(self, samples, language=None):
        if not np.any(samples):
            return "はい。", [Segment(0.0, len(samples) / live_stt.SAMPLE_RATE, "はい。")]
        return super().decode_segments(samples, language)


def _quiet_end(
    monkeypatch: pytest.MonkeyPatch, labels: Sequence[str], quiet: int, closing_s: float
) -> _Run:
    """`quiet` half-second blocks of silence before the one that closes the utterance."""
    monkeypatch.setattr(live_stt, "VAD_MIN_SILENCE_S", closing_s)
    rec = _Phantom([*labels, *[""] * quiet])
    pcm = np.full(WINDOW, len(labels) + 1, dtype=np.float32)
    real = np.full

    def full(shape, value, dtype=None):  # silent blocks hold zeros, not the label of nothing
        return np.zeros(shape, dtype) if value > len(labels) else real(shape, value, dtype)

    assert pcm.any()
    with monkeypatch.context() as patch:
        patch.setattr(np, "full", full)
        return _drive(patch, [*labels, *[""] * quiet], recognizer=rec)


def test_generated_silence_after_the_last_cut_never_costs_speech_nor_becomes_a_caption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(20261227)  # noqa: S311 — repeatable generated inputs
    seen = {True: 0, False: 0}
    for case in range(80):
        labels = [rng.choice("あいうえおかきくけこ") for _ in range(rng.randrange(4, 14))]
        quiet, closing_s = rng.randrange(1, 3), rng.choice((0.5, 1.0))
        run = _quiet_end(monkeypatch, labels, quiet, closing_s)

        _trimmed(run)
        spoken = "".join(_texts(run))
        cut_at_the_end = run.processors[-1].offset_s == len(labels) * 0.5
        # Nothing but silence is left then, and only where the silence that closed the
        # utterance spans all of it does the detector vouch for that.
        spent = (quiet + 1) * 0.5 <= closing_s
        phantom = "はい。" if cut_at_the_end and not spent else ""
        assert spoken == "".join(labels) + phantom, (case, quiet, closing_s)
        assert run.raw == [spoken]
        seen[spent] += cut_at_the_end
    assert min(seen.values()) >= 8


def test_a_word_the_last_cut_left_behind_is_still_decoded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live_stt, "VAD_MIN_SILENCE_S", 1.0)
    # The last block triggers a cut before its own word, which that decode has heard once.
    closed = _drive(monkeypatch, CLEAN[:7])
    assert closed.processors[-1].retained == CLEAN[6]
    assert "".join(_texts(closed)) == "".join(CLEAN[:7])

    # At Ctrl+C no silence closed the utterance: its last quarter second can hold a word.
    stopped = _drive(monkeypatch, [*CLEAN, ""], close=False, tail="け")
    _trimmed(stopped)
    assert "".join(_texts(stopped)) == "".join(CLEAN) + "け"


def test_numbers_are_gapless_once_only_across_pieces_and_utterances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = [*CLEAN[:4], "", "", *CLEAN[4:]]
    run = _drive(monkeypatch, labels, script=[True] * 4 + [False] * 2 + [True] * 4)

    _trimmed(run)
    assert len(run.lines) >= 4, "two trimmed utterances did not each publish a piece and remainder"
    assert [line.seq for line in run.lines] == list(range(1, len(run.lines) + 1))
    assert [(seq, text) for seq, text, _ in run.submitted] == [
        (line.seq, line.text) for line in run.lines
    ]
    assert run.raw == ["".join(CLEAN[:4]), "".join(CLEAN[4:])]
    assert "".join(_texts(run)) == "".join(CLEAN)


def test_forced_trim_releases_only_committed_text(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _drive(monkeypatch, [""] * 61, trim_s=0.5, recognizer=_ForcedRecognizer())

    assert sum(processor.forced_trims for processor in run.processors) > 0
    assert run.trimmed == ["確定"]
    early = [line for line in run.lines if line.window <= 61]
    assert [line.text for line in early] == ["確定"], (
        "forced cut published a provisional tail or waited"
    )
    assert early[0].window == run.forced_at[0]
    assert "".join(_texts(run)) == run.raw[0]
    assert run.lines[-1].window == 62


def test_punctuation_only_piece_joins_the_next_word_piece(monkeypatch: pytest.MonkeyPatch) -> None:
    labels = ("、", "", "次", "の", "話", "です")
    run = _drive(monkeypatch, labels, trim_s=0.5)

    _trimmed(run)
    assert run.trimmed[:2] == ["、", "次"], "punctuation never formed its own deferred piece"
    assert run.lines[0].window == 4, "punctuation did not join the next trimmed word piece"
    assert run.lines[0].text == "、次"
    assert all(any(char.isalnum() or char == "_" for char in line.text) for line in run.lines)
    assert "".join(_texts(run)) == "".join(labels)


def test_a_screened_piece_burns_no_number_and_keeps_a_clean_neighbour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = (BAD, "", GOOD, "次の話です。", "終わります。", "また明日。")
    run = _drive(monkeypatch, labels, trim_s=0.5)

    assert run.trimmed[0] == BAD, "screening probe did not isolate the defective piece"

    assert live_stt.caption_defect(BAD)
    assert live_stt.caption_defect("".join(labels)) is None
    _trimmed(run)
    assert BAD not in "".join(_texts(run)), "the combined utterance bypassed per-piece screening"
    assert "".join(_texts(run)) == "".join(labels[2:])
    assert [line.seq for line in run.lines] == list(range(1, len(run.lines) + 1))
    assert run.state.dropped_captions == 1
    assert run.raw == ["".join(labels)]


def test_a_clean_piece_survives_a_screened_neighbour(monkeypatch: pytest.MonkeyPatch) -> None:
    labels = ("短い話。", "続き。", BAD, "", "終わり。", "また明日。")
    run = _drive(monkeypatch, labels, trim_s=0.5)

    _trimmed(run)
    assert BAD in run.trimmed, "screening probe did not isolate the defective piece"
    assert _texts(run)[:2] == ["短い話。", "続き。"]
    assert [line.window for line in run.lines[:2]] == [2, 3]
    assert BAD not in "".join(_texts(run))
    assert "".join(_texts(run)) == "短い話。続き。終わり。また明日。"
    assert run.state.dropped_captions == 1


def test_learner_observes_once_at_close_over_published_pieces_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = (BAD, "", GOOD, "次の話です。", "終わります。", "また明日。")
    run = _drive(monkeypatch, labels, trim_s=0.5)

    assert run.trimmed[0] == BAD, "screening probe did not isolate the defective piece"

    _trimmed(run)
    assert run.observed == [("".join(labels[2:]), len(labels) + 1)], (
        "learner received screened text, one observation per piece, or pre-close evidence",
        run.observed,
    )
    assert run.observed[0][0] == "".join(_texts(run))


@pytest.mark.parametrize("tail", ["", "け"], ids=["whole-window", "sub-window-tail"])
def test_sentinel_flushes_the_remainder_once(monkeypatch: pytest.MonkeyPatch, tail: str) -> None:
    run = _drive(monkeypatch, CLEAN, close=False, tail=tail)

    _trimmed(run)
    expected = "".join(CLEAN) + tail
    assert run.raw == [expected]
    assert "".join(_texts(run)) == expected
    assert run.observed == [(expected, len(CLEAN) + bool(tail))]
    assert len(run.lines) > 1, (
        "sentinel published the whole utterance instead of the split remainder"
    )
    assert [(seq, text) for seq, text, _ in run.submitted] == [
        (line.seq, line.text) for line in run.lines
    ]


def test_two_way_withholds_every_piece_until_acceptance(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _drive(monkeypatch, CLEAN, outcomes=[None, "ja"])

    _trimmed(run)
    assert run.detector is not None and run.detector.accepted_at == 5
    assert run.lines
    assert all(line.accepted_at is not None and line.window >= 5 for line in run.lines)
    assert not any(line.held for line in run.lines)


def test_two_way_releases_pre_acceptance_settled_text_at_acceptance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _drive(monkeypatch, CLEAN, outcomes=[None, "ja"])

    _trimmed(run)
    assert run.detector is not None and run.detector.accepted_at == 5
    assert run.lines[0].window == 5, (
        "accepted label left already-trimmed text waiting for speech end"
    )
    assert run.lines[0].text.startswith("あい")
    assert "".join(_texts(run)) == "".join(CLEAN)
    assert [(seq, text) for seq, text, _ in run.submitted] == [
        (line.seq, line.text) for line in run.lines
    ]
    assert {source for _, _, source in run.submitted} == {"ja"}


def test_a_token_rebuild_discards_unpublished_text(monkeypatch: pytest.MonkeyPatch) -> None:
    reverse = tuple("甲乙丙丁戊己庚辛壬")
    run = _drive(monkeypatch, CLEAN, outcomes=[None, "en"], reverse=reverse)

    assert len(run.processors) == 2, "different accepted token did not rebuild the processor"
    assert "ja" in run.rec.languages and "en" in run.rec.languages
    assert all(line.accepted_at is not None for line in run.lines)
    expected = "".join(reverse[: len(CLEAN)])
    assert run.raw == [expected], "raw utterance retained text decoded under the abandoned token"
    assert "".join(_texts(run)) == expected
    assert all(char not in "".join(_texts(run)) for char in CLEAN)
    assert {source for _, _, source in run.submitted} == {"en"}


@pytest.mark.parametrize("close", [True, False], ids=["vad-close", "sentinel"])
def test_never_accepted_utterance_publishes_whole_with_the_held_mark(
    monkeypatch: pytest.MonkeyPatch, close: bool
) -> None:
    run = _drive(monkeypatch, CLEAN, close=close, outcomes=[None] * 6)

    _trimmed(run)
    assert run.detector is not None and len(run.detector.calls) >= 2
    assert [(line.seq, line.text, line.held, line.window) for line in run.lines] == [
        (1, "".join(CLEAN), True, len(CLEAN) + close)
    ]
    assert run.raw == ["".join(CLEAN)]
    assert run.observed == [("".join(CLEAN), len(CLEAN) + close)]
    assert run.submitted == [(1, "".join(CLEAN), "ja")]


@pytest.mark.parametrize("speech", [False, True], ids=["silence", "empty-speech"])
def test_silence_and_empty_decodes_publish_nothing(
    monkeypatch: pytest.MonkeyPatch, speech: bool
) -> None:
    run = _drive(monkeypatch, [""] * 8, script=[speech] * 8)

    assert run.lines == run.submitted == run.observed == []
    assert run.raw == ([""] if speech else [])


def test_exact_trim_boundary_keeps_one_final_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _drive(monkeypatch, CLEAN[:2], close=False)

    assert all(processor.trims == 0 for processor in run.processors)
    assert [(line.seq, line.text, line.window) for line in run.lines] == [(1, "あい", 2)]
    assert run.raw == ["あい"]
    assert run.observed == [("あい", 2)]


@pytest.mark.parametrize("prior", [False, True], ids=["first-utterance", "after-clean-utterance"])
def test_punctuation_only_utterance_keeps_one_raw_observation(
    monkeypatch: pytest.MonkeyPatch, prior: bool
) -> None:
    punctuation = ("、", "。", "！", "？", "、", "。")
    labels = ("あ", "い", "", "", *punctuation) if prior else punctuation
    script = [True] * 2 + [False] * 2 + [True] * len(punctuation) if prior else None
    run = _drive(monkeypatch, labels, script=script, trim_s=0.5)

    _trimmed(run)
    expected_raw = ["あい", "".join(punctuation)] if prior else ["".join(punctuation)]
    assert run.raw == expected_raw
    assert "".join(run.commits) == "".join(expected_raw)
    assert (run.lines[-1].text, run.lines[-1].window) == (
        "".join(punctuation),
        len(labels) + 1,
    )
    assert sum(line.text == "".join(punctuation) for line in run.lines) == 1
    assert [line.seq for line in run.lines] == list(range(1, len(run.lines) + 1))
    assert run.submitted[-1] == (run.lines[-1].seq, "".join(punctuation), "ja")
    expected_observed = [("あい", 3)] if prior else []
    assert run.observed == [*expected_observed, ("".join(punctuation), len(labels) + 1)]


@pytest.mark.parametrize("close", [True, False], ids=["vad-close", "sentinel"])
def test_punctuation_only_remainder_after_published_pieces_reaches_no_consumer(
    monkeypatch: pytest.MonkeyPatch, close: bool
) -> None:
    labels = ("話", "し", "ます", "、", "。", "！")
    run = _drive(monkeypatch, labels, close=close, trim_s=0.5)

    _trimmed(run)
    assert run.trimmed[:3] == list(labels[:3])
    assert run.raw == ["".join(labels)]
    assert "".join(run.commits) == "".join(labels)
    assert _texts(run) == list(labels[:3])
    assert [(seq, text) for seq, text, _ in run.submitted] == [
        (line.seq, line.text) for line in run.lines
    ]
    assert run.observed == [("".join(labels[:3]), len(labels) + close)]


def test_a_fully_screened_utterance_leaves_the_next_number_for_clean_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = [BAD, "", BAD, "", "", "", *CLEAN[:4]]
    run = _drive(monkeypatch, labels, script=[True] * 4 + [False] * 2 + [True] * 4)

    _trimmed(run)
    assert run.lines and run.lines[0].seq == 1
    assert "".join(_texts(run)) == "".join(CLEAN[:4])
    assert [line.seq for line in run.lines] == list(range(1, len(run.lines) + 1))
    assert run.observed == [("".join(CLEAN[:4]), 11)]
    assert run.raw == [BAD * 2, "".join(CLEAN[:4])]
    assert run.state.dropped_captions > 0


def test_a_repetitive_piece_does_not_drop_the_clean_remainder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repetition = "繰り返し" * 12
    labels = (repetition, "", GOOD, "次の話です。", "終わります。", "また明日。")
    run = _drive(monkeypatch, labels, trim_s=0.5)

    assert run.trimmed[0] == repetition, "screening probe did not isolate the repetitive piece"
    assert live_stt.caption_defect(repetition)
    _trimmed(run)
    assert "".join(_texts(run)) == "".join(labels[2:])
    assert run.raw == ["".join(labels)]
    assert run.observed == [("".join(labels[2:]), len(labels) + 1)]
    assert run.state.dropped_captions == 1


LOOP = "繰り返し" * 12


@pytest.mark.parametrize("released", [(LOOP, GOOD), (GOOD, LOOP)], ids=["loop-first", "loop-last"])
def test_a_loop_segment_drops_alone_and_its_clean_neighbour_publishes(
    monkeypatch: pytest.MonkeyPatch, released: tuple[str, str]
) -> None:
    """Queue: Screen each segment inside a released piece (tester-1's trace)."""
    labels = (*released, "次の話です。", "終わります。", "また明日。")
    run = _drive(monkeypatch, labels)

    assert run.trimmed[0] == LOOP + GOOD or run.trimmed[0] == GOOD + LOOP, (
        "one trim did not release the loop and its neighbour together"
    )
    assert _texts(run) == [GOOD, "次の話です。終わります。", "また明日。"]
    assert run.state.dropped_captions == 1
    assert run.observed == [("".join(_texts(run)), len(labels) + 1)]
    assert [(seq, text) for seq, text, _ in run.submitted] == [
        (line.seq, line.text) for line in run.lines
    ]


def test_the_clean_segments_of_one_trim_publish_as_one_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = (GOOD, LOOP, "次の話です。", "終わります。", "また明日。", "以上です。")
    run = _drive(monkeypatch, labels, trim_s=1.5)

    assert run.trimmed[0] == GOOD + LOOP + "次の話です。"
    assert _texts(run) == [GOOD + "次の話です。", "終わります。また明日。以上です。"]
    assert run.state.dropped_captions == 1


def test_a_loop_split_across_segments_still_drops_its_piece(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each half passes alone; the published line must pass the screen whole."""
    half = "繰り返し" * 6
    assert live_stt.caption_defect(half) is None
    labels = (half, half, GOOD, "次の話です。", "終わります。")
    run = _drive(monkeypatch, labels, trim_s=1.5)

    assert run.trimmed[0] == half + half + GOOD
    assert _texts(run) == ["次の話です。終わります。"]
    assert run.state.dropped_captions == 1


def test_punctuation_left_by_a_dropped_segment_does_not_publish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = (LOOP, "。", "次の話です。", "終わります。", "また明日。")
    run = _drive(monkeypatch, labels)

    assert run.trimmed[0] == LOOP + "。"
    assert _texts(run) == ["次の話です。終わります。", "また明日。"]


def test_a_never_accepted_utterance_screens_each_trimmed_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = (LOOP, GOOD, "次の話です。", "終わります。", "また明日。")
    run = _drive(monkeypatch, labels, outcomes=[None] * len(labels))

    assert run.trimmed[0] == LOOP + GOOD
    assert [(line.text, line.held) for line in run.lines] == [("".join(labels[1:]), True)]
    assert run.state.dropped_captions == 1


def test_segment_ends_do_not_outlive_their_utterance(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale end inside the next utterance's loop splits it under the screen's reach."""
    first = ("次の話です。", "終わります。", "また明日。", "以上です。")
    second = (LOOP, GOOD, "次の話です。", "終わります。", "また明日。")
    run = _drive(monkeypatch, (*first, "", *second), script=[True] * 4 + [False] + [True] * 5)

    assert run.trimmed[:2] == ["次の話です。終わります。", LOOP + GOOD]
    assert _texts(run)[2:] == [GOOD, "次の話です。終わります。", "また明日。"]


def test_segment_ends_do_not_outlive_a_token_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    loop = "again " * 10
    assert live_stt.caption_defect(loop, "en")
    english = (loop, "We moved the meeting to Friday. ", "Thanks. ", "Bye. ", "See you. ", "Done. ")
    labels = ("次の話です。", "終わります。", "また明日。", "以上です。", "はい。", "いいえ。")
    run = _drive(monkeypatch, labels, outcomes=[None, "en"], reverse=english)

    assert run.trimmed[0] == "次の話です。終わります。", "no segment ended before the rebuild"
    assert _texts(run) == ["We moved the meeting to Friday. Thanks. Bye. ", "See you. Done. "]
    assert run.state.dropped_captions == 1


class _RespelledRetained(_Recognizer):
    """Re-spells retained text once a trim moved the first two blocks out (reviewer-1)."""

    def __init__(self, labels: Sequence[str], respell) -> None:
        super().__init__(labels)
        self.respell = respell

    def decode_segments(
        self, samples: np.ndarray, language: str | None = None
    ) -> tuple[str, list[Segment]]:
        text, spans = super().decode_segments(samples, language)
        if samples.min() < 3:
            return text, spans
        return self.respell(samples, text, spans)


def test_a_later_trim_never_splits_a_segment_an_earlier_one_released(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drift that grows `emitted` past the raw stream placed the next end inside the loop."""

    def respell(samples: np.ndarray, text: str, spans: list[Segment]):
        if samples.max() <= 5:
            return text, []  # two decodes without spans, a supported decoder outcome
        if len(spans) >= 2:
            spans[1].text = "、、、" + spans[1].text
            text = "".join(span.text for span in spans)
        return text, spans

    labels = (GOOD, LOOP, "え", "続きの話。", "最後です。", "ありがとうございます。")
    rec = _RespelledRetained(labels, respell)
    run = _drive(monkeypatch, labels, outcomes=[None] * len(labels), recognizer=rec)

    assert run.trimmed[0] == GOOD + LOOP
    assert _texts(run) == [GOOD + "".join(labels[2:])]
    assert run.state.dropped_captions == 1


def test_each_trim_places_its_segment_ends_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A re-placed old span moves with later drift; one inside the loop leaked its tail."""

    def respell(samples: np.ndarray, text: str, spans: list[Segment]):
        if samples.max() >= 5 and spans:
            spans[0].text = "、" + spans[0].text
            text = "、" + text
        return text, spans

    labels = (LOOP, GOOD, "続きの話。", "別の話。", "最後です。", "ありがとうございます。")
    rec = _RespelledRetained(labels, respell)
    run = _drive(monkeypatch, labels, outcomes=[None] * len(labels), recognizer=rec)

    assert run.trimmed[0] == LOOP + GOOD
    assert _texts(run) == ["".join(labels[1:])]
    assert run.state.dropped_captions == 1


def test_a_never_accepted_utterance_screens_a_later_trims_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While marked nothing publishes, so `published` stays 0 and cannot place a later end."""
    labels = (GOOD, "次の話です。", LOOP, "終わります。", "また明日。", "以上です。", "どうも。")
    run = _drive(monkeypatch, labels, outcomes=[None] * len(labels))

    assert run.trimmed[:2] == [GOOD + "次の話です。", LOOP + "終わります。"]
    assert [(line.text, line.held) for line in run.lines] == [
        ("".join(label for label in labels if label != LOOP), True)
    ]


def test_a_retained_deletion_adds_no_segment_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-placing an old trim's spans after the boundary moved splits a sliver off a piece."""

    def respell(samples: np.ndarray, text: str, spans: list[Segment]):
        if samples.max() >= 5 and spans and len(spans[0].text) > 2:
            spans[0].text = spans[0].text[0] + spans[0].text[2:]
            text = "".join(span.text for span in spans)
        return text, spans

    labels = (LOOP, GOOD, "Aさんが来ました。", "別の話。", "最後です。", "ありがとうございます。")
    rec = _RespelledRetained(labels, respell)
    run = _drive(monkeypatch, labels, recognizer=rec)

    assert run.trimmed[0] == LOOP + GOOD
    assert _texts(run) == [GOOD, "Aさんが来ました。別の話。", "最後です。ありがとうございます。"]
    assert run.state.dropped_captions == 1


@pytest.mark.parametrize("decoded", [(GOOD, LOOP), (LOOP, GOOD)], ids=["loop-last", "loop-first"])
def test_the_speech_end_remainder_screens_each_segment(
    monkeypatch: pytest.MonkeyPatch, decoded: tuple[str, str]
) -> None:
    """Queue: Screen each segment of the speech-end remainder (an untrimmed utterance)."""
    run = _drive(monkeypatch, decoded, trim_s=60.0)

    assert not run.trimmed
    assert _texts(run) == [GOOD]
    assert run.state.dropped_captions == 1
    assert run.observed == [(GOOD, len(decoded) + 1)]


def test_a_long_utterances_last_piece_screens_each_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = ("次の話です。", "終わります。", "また明日。", "以上です。", GOOD, LOOP)
    run = _drive(monkeypatch, labels, trim_s=2.0)

    assert run.trimmed == ["".join(labels[:4])]
    assert _texts(run) == ["".join(labels[:4]), GOOD]
    assert run.state.dropped_captions == 1


def test_a_never_accepted_short_utterance_screens_each_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _drive(monkeypatch, (GOOD, LOOP), trim_s=60.0, outcomes=[None, None])

    assert [(line.text, line.held) for line in run.lines] == [(GOOD, True)]


def test_a_final_decode_its_segments_do_not_partition_screens_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counts that miss part of the text name no boundary inside it."""

    class Unspanned(_Recognizer):
        def decode_segments(
            self, samples: np.ndarray, language: str | None = None
        ) -> tuple[str, list[Segment]]:
            text, spans = super().decode_segments(samples, language)
            return (text + "。" if text else text), spans

    run = _drive(monkeypatch, (GOOD, LOOP), trim_s=60.0, recognizer=Unspanned((GOOD, LOOP)))

    assert _texts(run) == []
    assert run.state.dropped_captions == 1


def test_an_anchored_deletion_does_not_publish_before_a_trim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A decode that drops a published character shrinks emitted without a commit.

    len(utterance) - len(emitted) then grows with no trim behind it; only a trim may
    publish (reviewer-1 found the same gap through whitespace-bearing spans).
    """
    script = iter(
        ["あいうえお", "あいうえおか", "あいえおかき", "あいえおかきく", "あいえおかきくけ"]
    )

    class Rec:
        def decode_segments(self, samples, language=None):
            return next(script, "あいえおかきくけ"), []

    run = _drive(monkeypatch, CLEAN[:5], trim_s=0.5, recognizer=Rec())
    assert all(p.trims == p.forced_trims == 0 for p in run.processors)
    assert all(line.window == len(CLEAN[:5]) + 1 for line in run.lines), (
        "SRC published without a normal or forced trim",
        [(line.window, line.text) for line in run.lines],
    )


def test_two_way_publishes_english_decoded_under_en(monkeypatch: pytest.MonkeyPatch) -> None:
    """The latin screen guards the JA pin; text decoded under <|en|> is supposed to be latin.

    Keyed on ASR_LANGUAGE, which --two-way leaves at ja, it dropped every English caption.
    """
    english = ("Hello ", "there. ", "We ", "moved ", "the ", "meeting ", "to ", "Friday.")
    run = _drive(monkeypatch, CLEAN, outcomes=[None, "en"], reverse=english)

    assert live_stt.ASR_LANGUAGE == "ja"
    assert run.state.dropped_captions == 0
    assert "".join(_texts(run)) == "".join(english[: len(CLEAN)]).strip()
    assert {source for _, _, source in run.submitted} == {"en"}


def test_a_latin_dominant_piece_decoded_under_ja_is_still_screened() -> None:
    assert live_stt.caption_defect(BAD, "ja")
    assert live_stt.caption_defect(BAD, "en") is None
    assert live_stt.caption_defect("繰り返し" * 12, "en")  # the loop rule spans languages


def test_two_way_still_screens_a_latin_piece_decoded_under_ja(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The decode token, never the mode, picks the rule (reviewer-5/6's witness, ported)."""
    labels = (BAD, "", "", "", GOOD, "次の話です。")
    run = _drive(monkeypatch, labels, trim_s=0.5, outcomes=["ja"])

    assert set(run.rec.languages) == {"ja"}
    assert run.state.dropped_captions == 1
    assert BAD not in "".join(_texts(run))
    assert "".join(_texts(run)) == "".join(labels[4:])
