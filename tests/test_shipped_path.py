"""Coverage for the shipped default path: whisper + OpenVINO device + VAC (D-016).

`test_streaming.py` owns the LocalAgreement policy and the VAC loop over fully
stubbed parts. This file owns the path a default `live-stt` run actually takes:
CLI defaults -> `check_models` -> `load_recognizer` -> a REAL `WhisperEngine`
over a fake OpenVINO pipeline -> `worker`'s duck dispatch -> the VAC loop's
publication and status-line contracts.

Running the real engine class against a fake pipeline is the point. The device
rules that D-016 shipped -- NPU by default, no term list sent to any device -- are
then decided by production code at every call, so changing `ASR_DEVICE` or sending
`hotwords` again breaks a test instead of quietly sending a parameter the NPU raises
on.

No test here needs a microphone, a downloaded model, or a usable OpenVINO
install: `openvino_genai` is replaced in `sys.modules` before the engine's
function-local import runs.
"""

import asyncio
import os
import pty
import signal
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import live_stt  # noqa: E402
from streaming import SAMPLE_RATE  # noqa: E402
from tests.session_globals import keep_session_globals
from tests.test_streaming import _StubVad  # noqa: E402  (one VAD stub, two drivers)

TRANSCRIPT = "あいうえおかきくけこさしすせそたちつてと"


# --- fake OpenVINO pipeline ---------------------------------------------------


class _Chunk:
    def __init__(self, start_ts, end_ts, text):
        self.start_ts, self.end_ts, self.text = start_ts, end_ts, text


class _Result:
    def __init__(self, texts, chunks=None):
        self.texts = texts
        if chunks is not None:
            self.chunks = chunks


class _FakePipeline:
    """Stands in for `openvino_genai.WhisperPipeline`.

    Mirrors the one production-relevant refusal of the real binding: the NPU's
    pipeline raises on `hotwords`, so passing it there must fail
    here too rather than pass silently (D-016 (b)).
    """

    instances: list["_FakePipeline"] = []

    def __init__(self, model_dir, device, **kwargs):
        self.model_dir, self.device, self.kwargs = model_dir, device, kwargs
        self.calls: list[dict] = []
        self.result = _Result(["ダミー"], [_Chunk(0.0, 1.0, "ダミー")])
        _FakePipeline.instances.append(self)

    def generate(self, samples, **kwargs):
        if "hotwords" in kwargs and self.device == "NPU":
            raise RuntimeError("'hotwords' parameter is not supported on NPU device")
        self.calls.append({"samples": np.asarray(samples), **kwargs})
        return self.result(samples) if callable(self.result) else self.result


@pytest.fixture
def openvino(monkeypatch, tmp_path):
    """Install the fake binding + a private cache dir; yields the pipeline registry."""
    _FakePipeline.instances = []
    monkeypatch.setitem(
        sys.modules, "openvino_genai", types.SimpleNamespace(WhisperPipeline=_FakePipeline)
    )
    monkeypatch.setattr(live_stt, "OPENVINO_CACHE_DIR", tmp_path / "ov-cache")
    return _FakePipeline.instances


def transcribing_pipeline(pipeline, segment_chars=4):
    """Make `pipeline` transcribe one TRANSCRIPT character per second of audio."""

    def result(samples):
        n = max(1, int(round(len(np.asarray(samples)) / SAMPLE_RATE)))
        text = TRANSCRIPT[:n]
        chunks, at = [], 0.0
        for i in range(0, len(text), segment_chars):
            piece = text[i : i + segment_chars]
            chunks.append(_Chunk(at, at + len(piece), piece))
            at += len(piece)
        return _Result([text], chunks)

    pipeline.result = result


# --- engine + device routing (P1) ---------------------------------------------


@pytest.mark.parametrize("engine_name", sorted(live_stt.WHISPER_ENGINES))
def test_whisper_engine_routes_to_openvino_with_the_requested_device(openvino, engine_name):
    engine = live_stt.load_recognizer(engine_name, "GPU")

    assert isinstance(engine, live_stt.WhisperEngine)
    (pipeline,) = openvino
    assert pipeline.model_dir == str(live_stt.ENGINE_DIRS[engine_name])
    assert pipeline.device == "GPU"


def test_whisper_engine_defaults_to_the_shipped_accelerator(openvino):
    """A default run must place on the NPU, which is what D-016 measured."""
    engine = live_stt.load_recognizer("whisper")

    assert isinstance(engine, live_stt.WhisperEngine)
    assert engine.device == "NPU"
    assert openvino[0].device == "NPU"


def test_sherpa_engines_route_to_their_own_model_directory(monkeypatch):
    seen = {}

    def from_transducer(**kwargs):
        seen["transducer"] = kwargs
        return "k2v2-recognizer"

    def from_nemo_ctc(**kwargs):
        seen["nemo"] = kwargs
        return "parakeet-recognizer"

    monkeypatch.setattr(
        live_stt,
        "sherpa_onnx",
        types.SimpleNamespace(
            OfflineRecognizer=types.SimpleNamespace(
                from_transducer=from_transducer, from_nemo_ctc=from_nemo_ctc
            )
        ),
    )

    assert live_stt.load_recognizer("k2v2") == "k2v2-recognizer"
    assert live_stt.load_recognizer("parakeet") == "parakeet-recognizer"
    assert seen["transducer"]["encoder"].startswith(str(live_stt.ENGINE_DIRS["k2v2"]))
    assert seen["nemo"]["model"].startswith(str(live_stt.ENGINE_DIRS["parakeet"]))
    # The sherpa branch must never reach OpenVINO, whatever device is asked for.
    assert live_stt.load_recognizer("k2v2", "NPU") == "k2v2-recognizer"


# --- device preflight --------------------------------------------------------


def probe_core(
    present,
    *,
    enumerable=False,
    reason="Exception from src/inference/src/cpp/core.cpp:117:\n"
    "Unsupported configuration key: FULL_DEVICE_NAME\n",
):
    """A fake `openvino.Core` answering the way 2026.4 measured on this machine.

    `AUTO` answers its own FULL_DEVICE_NAME and a colon spelling raises, so the
    virtual-device refusal cannot pass here by accident. `enumerable=False` makes
    any `available_devices` read fail: on the host that read starts the GPU
    plugin, whose OpenCL loader crashed an NPU session before it printed a line.
    """

    class Core:
        @property
        def available_devices(self):
            assert enumerable, "check_device enumerated every plugin on the success path"
            return list(present)

        def get_property(self, device, name):
            assert name == "FULL_DEVICE_NAME"
            if device == "AUTO" or device in present:
                return f"fake {device}"
            raise RuntimeError(reason)

    return types.SimpleNamespace(Core=Core)


def test_the_device_preflight_queries_the_requested_device_alone(monkeypatch):
    monkeypatch.setitem(sys.modules, "openvino", probe_core(("CPU", "NPU")))

    assert live_stt.check_device("whisper", "NPU") is None


def test_an_absent_device_still_fails_the_preflight_naming_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "openvino", probe_core(("CPU",), enumerable=True))

    err = live_stt.check_device("whisper", "NPU")

    assert err is not None
    assert "'NPU' is unavailable" in err


def test_an_absent_device_with_an_empty_reason_still_fails_naming_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "openvino", probe_core(("CPU",), reason=" \n "))

    err = live_stt.check_device("whisper", "NPU")

    assert err is not None
    assert "'NPU' is unavailable" in err


@pytest.mark.parametrize("device", ["AUTO", "AUTO:NPU", "HETERO:NPU,CPU", "MULTI:NPU", "BATCH:NPU"])
def test_a_virtual_device_fails_the_preflight(monkeypatch, device):
    """Exact names only: a virtual plugin would certify a target it then relocates."""
    monkeypatch.setitem(sys.modules, "openvino", probe_core(("CPU", "NPU"), enumerable=True))

    err = live_stt.check_device("whisper", device)

    assert err is not None
    assert repr(device) in err


# --- WhisperEngine (P2) -------------------------------------------------------


def test_engine_creates_its_compilation_cache_and_passes_it_to_the_pipeline(openvino, tmp_path):
    cache = tmp_path / "ov-cache" / "CPU"
    assert not cache.exists()

    live_stt.WhisperEngine(tmp_path / "model", "CPU")

    assert cache.is_dir()
    assert openvino[0].kwargs == {"CACHE_DIR": str(cache)}


def test_a_warm_cache_survives_the_next_engine(openvino, tmp_path):
    """Every run after the first finds the cache directory already there."""
    live_stt.WhisperEngine(tmp_path / "model", "CPU")
    live_stt.WhisperEngine(tmp_path / "model", "CPU")

    assert len(openvino) == 2


def _assert_unconditioned_decode(call):
    allowed = {"samples", "language", "task", "return_timestamps"}
    extra = set(call) - allowed - {"repetition_penalty", "num_beams"}
    assert not extra, (
        f"recognizer received a text-conditioning or unqualified option: {sorted(extra)}"
    )


@pytest.mark.parametrize("device", ["NPU", "GPU"])
@pytest.mark.parametrize("language", ["ja", "en"])
def test_no_shipped_device_sends_the_term_list(openvino, tmp_path, device, language, monkeypatch):
    """Both decode methods and model routes stay audio-only on both devices."""
    monkeypatch.setattr(live_stt, "ASR_LANGUAGE", language)
    engine = live_stt.WhisperEngine(tmp_path / "model", device, english_dir=tmp_path / "english")
    samples = np.zeros(SAMPLE_RATE, dtype=np.float32)
    engine.decode(samples)
    engine.decode_segments(samples, language=language)

    calls = [call for pipeline in openvino for call in pipeline.calls]
    assert len(calls) == 2
    for call in calls:
        _assert_unconditioned_decode(call)


@pytest.mark.parametrize("channel", ["hotwords", "initial_prompt", "prompt", "prompt_text"])
def test_the_decode_option_lock_rejects_text_conditioning_channels(channel):
    call = {"samples": np.zeros(1, dtype=np.float32), "language": "<|ja|>", "task": "transcribe"}
    call[channel] = "previous caption"
    with pytest.raises(AssertionError, match=channel):
        _assert_unconditioned_decode(call)


def test_decode_asks_for_japanese_transcription_without_timestamps(openvino, tmp_path):
    engine = live_stt.WhisperEngine(tmp_path / "model", "CPU")
    openvino[0].result = _Result([" こんにちは ", "世界 "])

    assert engine.decode(np.zeros(SAMPLE_RATE, dtype=np.float32)) == "こんにちは 世界"
    call = openvino[0].calls[0]
    assert call["language"] == "<|ja|>"
    assert call["task"] == "transcribe"
    assert call["return_timestamps"] is False


def test_every_decode_carries_the_repetition_penalty(openvino, tmp_path):
    """The only knob that reaches the NPU: `no_repeat_ngram_size` is accepted and
    silently ignored there, so a decode that lost this argument would loop."""
    engine = live_stt.WhisperEngine(tmp_path / "model", "CPU")
    openvino[0].result = _Result(["あ"], [_Chunk(0.0, 1.0, "あ")])
    samples = np.zeros(SAMPLE_RATE, dtype=np.float32)

    engine.decode(samples)
    engine.decode_segments(samples)

    assert [c["repetition_penalty"] for c in openvino[0].calls] == [
        live_stt.ASR_REPETITION_PENALTY
    ] * 2
    assert live_stt.ASR_REPETITION_PENALTY > 1.0


@pytest.mark.parametrize("language", ["ja", "en"])
def test_gpu_mode_searches_with_beams_and_the_npu_keeps_the_penalty(openvino, tmp_path, language):
    """openvino-genai raises on the pair, and on more than one beam on the NPU."""
    samples = np.zeros(SAMPLE_RATE, dtype=np.float32)
    shown = {}
    for device in ("NPU", "GPU"):
        openvino.clear()
        engine = live_stt.WhisperEngine(tmp_path / "ja", device, english_dir=tmp_path / "en")
        engine.decode(samples)
        engine.decode_segments(samples, language=language)
        calls = [call for pipeline in openvino for call in pipeline.calls]
        assert len(calls) == 2
        shown[device] = [
            {k: call[k] for k in ("repetition_penalty", "num_beams") if k in call} for call in calls
        ]
    assert shown == {
        "NPU": [{"repetition_penalty": live_stt.ASR_REPETITION_PENALTY}] * 2,
        "GPU": [{"num_beams": live_stt.ASR_GPU_BEAMS}] * 2,
    }
    assert live_stt.ASR_GPU_BEAMS > 1


def test_the_audio_reaches_the_pipeline_unaltered(openvino, tmp_path):
    """Every other test feeds zeros, so a decode that substituted its input would pass."""
    engine = live_stt.WhisperEngine(tmp_path / "model", "CPU")
    samples = np.linspace(-0.75, 0.75, SAMPLE_RATE, dtype=np.float32)

    engine.decode(samples)

    forwarded = openvino[0].calls[0]["samples"]
    assert forwarded.dtype == np.float32
    assert forwarded.shape == samples.shape
    assert np.array_equal(forwarded, samples)


def test_decode_segments_returns_spans_the_trim_rule_can_use(openvino, tmp_path):
    engine = live_stt.WhisperEngine(tmp_path / "model", "CPU")
    openvino[0].result = _Result(["あいうえ"], [_Chunk(0.0, 2.0, "あい"), _Chunk(2.0, 4.0, "うえ")])

    text, segments = engine.decode_segments(np.zeros(SAMPLE_RATE, dtype=np.float32))

    assert text == "あいうえ"
    assert [(s.start_s, s.end_s, s.text) for s in segments] == [
        (0.0, 2.0, "あい"),
        (2.0, 4.0, "うえ"),
    ]
    # The Japanese pin rides every call, not just the untimestamped one VAC skips.
    call = openvino[0].calls[0]
    assert call["return_timestamps"] is True
    assert call["language"] == "<|ja|>"
    assert call["task"] == "transcribe"


def test_decode_segments_joins_every_text_the_pipeline_returns(openvino, tmp_path):
    """A result split over several texts is one transcript, still matched by its spans."""
    engine = live_stt.WhisperEngine(tmp_path / "model", "CPU")
    openvino[0].result = _Result(
        ["あい", "うえ"], [_Chunk(0.0, 2.0, "あい"), _Chunk(2.0, 4.0, "うえ")]
    )

    text, segments = engine.decode_segments(np.zeros(SAMPLE_RATE, dtype=np.float32))

    assert text == "あいうえ"
    assert [s.text for s in segments] == ["あい", "うえ"]


def test_spans_are_dropped_when_they_do_not_reconstruct_the_transcript(openvino, tmp_path):
    """A cut point that is not in the transcript would lose or repeat text."""
    engine = live_stt.WhisperEngine(tmp_path / "model", "CPU")
    openvino[0].result = _Result(["あいうえ"], [_Chunk(0.0, 2.0, "あい"), _Chunk(2.0, 4.0, "XX")])

    text, segments = engine.decode_segments(np.zeros(SAMPLE_RATE, dtype=np.float32))

    assert text == "あいうえ"
    assert segments == []


def test_spans_are_empty_when_the_pipeline_reports_none(openvino, tmp_path):
    engine = live_stt.WhisperEngine(tmp_path / "model", "CPU")
    openvino[0].result = _Result(["あいうえ"])

    assert engine.decode_segments(np.zeros(SAMPLE_RATE, dtype=np.float32)) == ("あいうえ", [])


# --- check_models marker routing (P4) -----------------------------------------


@pytest.fixture
def model_tree(monkeypatch, tmp_path):
    """A models/ tree with nothing in it; tests create only what they mean to."""
    dirs = {engine: tmp_path / engine for engine in live_stt.ENGINE_DIRS}
    for d in dirs.values():
        d.mkdir()
    monkeypatch.setattr(live_stt, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(live_stt, "VAD_MODEL", tmp_path / "silero_vad.onnx")
    monkeypatch.setattr(live_stt, "ENGINE_DIRS", dirs)
    (tmp_path / "silero_vad.onnx").touch()
    return dirs


WHISPER_MARKER = "openvino_encoder_model.xml"
SHERPA_MARKER = "tokens.txt"


def test_whisper_is_ready_on_its_own_marker(model_tree):
    (model_tree["whisper"] / WHISPER_MARKER).touch()
    assert live_stt.check_models("whisper") is None


@pytest.mark.parametrize(
    "engine_name", sorted(set(live_stt.ENGINE_DIRS) - live_stt.WHISPER_ENGINES)
)
def test_sherpa_is_ready_on_its_own_marker(model_tree, engine_name):
    (model_tree[engine_name] / SHERPA_MARKER).touch()
    assert live_stt.check_models(engine_name) is None


def test_a_sherpa_marker_does_not_satisfy_whisper(model_tree):
    """The two engines ship different files; the wrong one must still report missing."""
    (model_tree["whisper"] / SHERPA_MARKER).touch()
    err = live_stt.check_models("whisper")
    assert err is not None
    assert "whisper/" in err


def test_a_whisper_marker_does_not_satisfy_sherpa(model_tree):
    (model_tree["parakeet"] / WHISPER_MARKER).touch()
    err = live_stt.check_models("parakeet")
    assert err is not None
    assert "parakeet/" in err


def test_a_missing_vad_is_reported_for_every_engine(model_tree):
    live_stt.VAD_MODEL.unlink()
    (model_tree["whisper"] / WHISPER_MARKER).touch()
    err = live_stt.check_models("whisper")
    assert err is not None
    assert "silero_vad.onnx" in err
    assert "models/README.md" in err


def test_both_missing_assets_are_named_in_one_message(model_tree):
    """Reporting one at a time would cost a second failed run to discover the other."""
    live_stt.VAD_MODEL.unlink()

    err = live_stt.check_models("whisper")

    assert err is not None
    assert "silero_vad.onnx" in err
    assert "whisper/" in err


# --- worker duck dispatch (P6) ------------------------------------------------


class _SpanEngine:
    def decode(self, samples):
        return ""

    def decode_segments(self, samples):
        return "", []


class _TextOnlyEngine:
    def decode(self, samples):
        return ""


class _SherpaShapedEngine:
    def create_stream(self):
        raise AssertionError("not reached")

    def decode_stream(self, stream):
        raise AssertionError("not reached")


async def _route(monkeypatch, rec):
    took = []

    async def vac(*args, **kwargs):
        took.append("vac")

    async def feed(*args, **kwargs):
        took.append("feed")

    async def decode(*args, **kwargs):
        took.append("decode")

    monkeypatch.setattr(live_stt, "_vac_segments", vac)
    monkeypatch.setattr(live_stt, "_feed_segments", feed)
    monkeypatch.setattr(live_stt, "_decode_segments", decode)
    state = live_stt.State()
    await live_stt.worker(rec, None, 1600, asyncio.Queue(), state, None)
    assert not state.stopping  # a routing failure would surface as a dead worker
    return sorted(took)


def test_an_engine_with_spans_runs_the_streaming_policy(monkeypatch):
    assert asyncio.run(_route(monkeypatch, _SpanEngine())) == ["vac"]


def test_an_engine_without_spans_runs_the_vad_segment_path(monkeypatch):
    """VAC trims against segment spans, so a text-only engine cannot use it."""
    assert asyncio.run(_route(monkeypatch, _TextOnlyEngine())) == ["decode", "feed"]


def test_a_sherpa_recognizer_runs_the_vad_segment_path(monkeypatch):
    assert asyncio.run(_route(monkeypatch, _SherpaShapedEngine())) == ["decode", "feed"]


# --- VAC over the real engine: publication + learning (P3, P7) ----------------


class _RecordingContext:
    """Records what came back to the learner as evidence."""

    def __init__(self):
        self.observed: list[str] = []

    def observe_ja(self, text):
        self.observed.append(text)


class _RecordingTranslator:
    def __init__(self):
        self.submitted: list[tuple[int, str]] = []

    def submit(self, seq, text, source=None):
        self.submitted.append((seq, text))


def run_vac(monkeypatch, rec, script, window=1600, translator=None, context=None):
    """Drive `_vac_segments` over `script`, one VAD window per entry."""
    vad = _StubVad(script)
    state = live_stt.State()
    lines: list[tuple[str, int, str]] = []
    segments: list[tuple] = []
    monkeypatch.setattr(
        live_stt, "emit_line", lambda tag, seq, text, f: lines.append((tag, seq, text))
    )
    q: asyncio.Queue = asyncio.Queue()
    for _ in script:
        q.put_nowait(np.zeros(window, dtype=np.float32))
    q.put_nowait(None)

    asyncio.run(
        live_stt._vac_segments(
            rec,
            vad,
            window,
            q,
            state,
            None,
            translator=translator,
            on_segment=lambda *a: segments.append(a),
            context=context,
        )
    )
    return types.SimpleNamespace(lines=lines, state=state, segments=segments)


def whisper_engine(openvino, tmp_path, device=None):
    engine = live_stt.WhisperEngine(tmp_path / "model", device or live_stt.ASR_DEVICE)
    transcribing_pipeline(openvino[-1])
    return engine


ONE_UTTERANCE = [True] * 40 + [False]


def test_one_utterance_publishes_exactly_once_through_every_consumer(
    monkeypatch, openvino, tmp_path
):
    engine = whisper_engine(openvino, tmp_path)
    translator, context = _RecordingTranslator(), _RecordingContext()

    run = run_vac(monkeypatch, engine, ONE_UTTERANCE, translator=translator, context=context)

    assert len(openvino[0].calls) > 2, "the utterance must be re-decoded while it is open"
    (line,) = run.lines
    assert line[0] == "SRC"
    assert line[1] == 1
    assert line[2]
    assert translator.submitted == [(1, line[2])]
    assert context.observed == [line[2]]
    assert len(run.segments) == 1


def test_a_second_utterance_takes_the_next_number_on_every_consumer(
    monkeypatch, openvino, tmp_path
):
    engine = whisper_engine(openvino, tmp_path)
    translator, context = _RecordingTranslator(), _RecordingContext()

    run = run_vac(
        monkeypatch,
        engine,
        [True] * 30 + [False] * 5 + [True] * 30 + [False],
        translator=translator,
        context=context,
    )

    assert [seq for _, seq, _ in run.lines] == [1, 2]
    assert [seq for seq, _ in translator.submitted] == [1, 2]
    assert [text for _, text in translator.submitted] == [text for _, _, text in run.lines]
    assert len(context.observed) == 2


def test_an_utterance_that_decodes_to_nothing_publishes_nothing_and_burns_no_number(
    monkeypatch, openvino, tmp_path
):
    engine = whisper_engine(openvino, tmp_path)
    openvino[0].result = _Result([""], [])
    translator, context = _RecordingTranslator(), _RecordingContext()

    run = run_vac(
        monkeypatch,
        engine,
        [True] * 20 + [False] * 5 + [True] * 20 + [False],
        translator=translator,
        context=context,
    )

    assert run.lines == []
    assert translator.submitted == []
    assert context.observed == []
    # Silence is still a completed segment, which is what replay's contract counts.
    assert len(run.segments) == 2


def test_a_silent_utterance_does_not_consume_a_line_number(monkeypatch, openvino, tmp_path):
    """Numbering advances on publication, so a caption's `n` counts captions."""
    engine = whisper_engine(openvino, tmp_path)
    speaking = openvino[0].result
    decodes: list[int] = []

    def result(samples):
        decodes.append(1)
        return speaking(samples) if len(decodes) > 3 else _Result([""], [])

    openvino[0].result = result
    translator, context = _RecordingTranslator(), _RecordingContext()

    run = run_vac(
        monkeypatch,
        engine,
        [True] * 20 + [False] * 5 + [True] * 20 + [False],
        translator=translator,
        context=context,
    )

    assert len(run.segments) == 2  # both utterances closed
    assert [seq for _, seq, _ in run.lines] == [1]  # the silent one burned no number
    assert [seq for seq, _ in translator.submitted] == [1]


# --- captions the recognizer invented (M13.2) ---------------------------------


def fixed_pipeline(pipeline, text):
    """Make `pipeline` return `text` whole, as one span, on every decode."""
    pipeline.result = _Result([text], [_Chunk(0.0, 1.0, text)])


# Every literal below is a caption a live session actually printed, so the two
# thresholds are pinned against the population they were measured on.
RUNAWAY = "私は、" * 148
SPOKEN_ENGLISH = "I think you said the HDMI is broken, right?"


@pytest.mark.parametrize(
    "text",
    [
        RUNAWAY,
        "うん、" * 222,  # 714 characters, the longest recorded
        "この" + "の紙" * 126,  # the loop starts after real speech
        "ご視聴ありがとうございました" + "短い" * 141,  # hallucination, then loop
        SPOKEN_ENGLISH,
        "I don't do...I don't do those covers as many.",
        "Gemini.com",
        "GT",
        "3 months3 months3 months3 months",  # 32 repeated chars: under the bound, still English
        "quantizationは",  # one particle does not make a Japanese caption
        "2025年9月Hirata Kenji",  # the tightest true-English caption in the corpus, 11 vs 2
        # The loops an 8-character unit bound published: each repeats a unit of
        # 9, 12 and 13 characters, so nothing shorter ever saw them.
        "はい、でも" + "いい音があるので、" * 68,  # session 6 n=263, the one that escaped live
        "そうです " + "キーパーソースになります" * 4,  # session 5 n=114
        "私が彼女の人にとって" + "、彼女の人にとってもらえず" * 33,  # session 1 n=227
    ],
)
def test_caption_defect_names_a_reason_for_every_live_failure(text):
    assert live_stt.caption_defect(text)


@pytest.mark.parametrize(
    "text",
    [
        TRANSCRIPT,
        "320",  # digits count on neither side
        "ポンポンポンポン",  # onomatopoeia: 8 repeated characters
        "どうも、どうも、どうも、どうも、",  # a speaker repeating themselves, 16
        "情報源?情報源?情報源?",  # 12
        # The widened bound now reaches phrase-length repetition, so the largest
        # genuine ones in the live corpus are pinned: a speaker hunting for a
        # word, and one saying the same phrase twice. 20 is the corpus maximum.
        "情報源?情報源?情報源?リフォーメーション リソース?リソース?リソース?リソース?あ、ソースか!",
        "同じくらい同じくらいですね どっちでもいいですどっちでもいいです",  # 18
        # Japanese carrying loanwords, which a 1:1 rule would have read as English.
        "A&M Studioですね。",  # the tightest survivor in the corpus, 8 vs 3
        "あ、OK",
        "Discordで送ります。",
        "HDMIはどう?",
        "HTMLあるんで HMADの中で",
    ],
)
def test_caption_defect_passes_what_a_person_actually_said(text):
    assert live_stt.caption_defect(text) is None


@pytest.mark.parametrize("text", [RUNAWAY, SPOKEN_ENGLISH])
def test_an_invented_caption_reaches_no_consumer_at_all(monkeypatch, openvino, tmp_path, text):
    """The drop is upstream of publication, so stdout, the transcript, the term
    learner and the translator are all untouched by construction."""
    engine = whisper_engine(openvino, tmp_path)
    fixed_pipeline(openvino[0], text)
    translator, context = _RecordingTranslator(), _RecordingContext()

    run = run_vac(monkeypatch, engine, ONE_UTTERANCE, translator=translator, context=context)

    assert run.lines == []
    assert translator.submitted == []
    assert context.observed == []
    assert run.state.dropped_captions == 1
    assert len(run.segments) == 1  # the utterance still closed; replay still counts it


def test_a_dropped_caption_burns_no_line_number(monkeypatch, openvino, tmp_path):
    engine = whisper_engine(openvino, tmp_path)
    speaking = openvino[0].result
    decodes: list[int] = []

    def result(samples):
        decodes.append(1)
        return (
            _Result([RUNAWAY], [_Chunk(0.0, 1.0, RUNAWAY)])
            if len(decodes) <= 3
            else speaking(samples)
        )

    openvino[0].result = result

    run = run_vac(monkeypatch, engine, [True] * 20 + [False] * 5 + [True] * 20 + [False])

    assert [seq for _, seq, _ in run.lines] == [1]
    assert run.state.dropped_captions == 1


def test_the_sherpa_path_drops_the_same_captions(monkeypatch):
    """One caption policy, both branches: the VAD-segment path publishes too."""
    monkeypatch.setattr(live_stt, "_decode", lambda rec, samples: RUNAWAY)
    monkeypatch.setattr(live_stt, "emit_line", lambda *a: pytest.fail("published a runaway"))
    state = live_stt.State()
    translator, context = _RecordingTranslator(), _RecordingContext()
    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait((0, 1600, np.zeros(1600, dtype=np.float32)))
    q.put_nowait(None)
    state.segment_queue_depth = 1

    asyncio.run(live_stt._decode_segments(object(), q, state, None, translator, None, context))

    assert state.dropped_captions == 1
    assert translator.submitted == []
    assert context.observed == []


@pytest.mark.parametrize("device", ["NPU", "GPU"])
def test_a_session_term_survives_to_the_translator_but_never_to_the_recognizer(
    monkeypatch, openvino, tmp_path, device
):
    """Both modes learn terms and spend them on the translator alone."""
    engine = whisper_engine(openvino, tmp_path, device=device)
    context = live_stt.SessionContext("東京タワー")

    run_vac(monkeypatch, engine, ONE_UTTERANCE, context=context)

    assert "東京タワー" in context.translator_brief()
    for call in openvino[0].calls:
        _assert_unconditioned_decode(call)


# --- status line (P5) ---------------------------------------------------------


def test_the_settling_caption_only_ever_grows_while_an_utterance_is_open(
    monkeypatch, openvino, tmp_path
):
    """Committed characters are append-only, so the status line never rewrites."""
    engine = whisper_engine(openvino, tmp_path)
    state_ref: list = []
    seen: list[str] = []
    original = live_stt.WhisperEngine.decode_segments

    def watching(self, samples, language=None):
        seen.append(state_ref[0].partial)
        return original(self, samples, language=language)

    monkeypatch.setattr(live_stt.WhisperEngine, "decode_segments", watching)

    vad = _StubVad(ONE_UTTERANCE)
    state = live_stt.State()
    state_ref.append(state)
    monkeypatch.setattr(live_stt, "emit_line", lambda *a: None)
    q: asyncio.Queue = asyncio.Queue()
    for _ in ONE_UTTERANCE:
        q.put_nowait(np.zeros(1600, dtype=np.float32))
    q.put_nowait(None)
    asyncio.run(live_stt._vac_segments(engine, vad, 1600, q, state, None))

    assert seen[0] == ""
    assert any(seen), "partial text must reach the meter before the line is published"
    # Growth, not just non-shrinkage: a partial frozen at the first commit is
    # append-only too, and would leave the caption stalled for the whole utterance.
    assert len(set(seen)) >= 3
    for earlier, later in zip(seen, seen[1:], strict=False):
        assert later.startswith(earlier)
    assert state.partial == ""  # cleared once the numbered line is published


# --- P-017: the last utterance must keep its EN line through shutdown --------


def test_the_final_utterance_keeps_its_en_line_through_shutdown(monkeypatch, openvino, tmp_path):
    # Two short live runs each lost the FINAL turn's EN and nothing else (8 JA/7
    # EN, 7 JA/6 EN), so replay run_session's shutdown ORDER off-mic over real
    # parts: mic stops -> audio sentinel -> worker publishes the still-open
    # utterance and submits it -> ONLY THEN the translation sentinel -> run()
    # drains ahead of it. A sentinel landing one step earlier, or a drain that
    # stops at the sentinel instead of behind the queued turn, loses exactly one
    # EN line: the last. The real CodexTranslator.run/submit_sentinel/queue and a
    # real TranscriptFile are under test; only the codex turn is faked.
    engine = whisper_engine(openvino, tmp_path)
    transcript = live_stt.TranscriptFile(tmp_path / "session.txt")
    t = live_stt.CodexTranslator(output_file=transcript)
    t.enabled = True
    t._proc = None  # _abort_turn early-returns; no turn should fail anyway

    async def session():
        q: asyncio.Queue = asyncio.Queue()
        state = live_stt.State()
        # Turn 1 parks until the sentinel is down, so the shutdown finds one turn
        # IN FLIGHT and caption 2 still QUEUED behind it. Both must survive; a
        # sentinel that stops the drain instead of following the backlog loses the
        # tail, which is the observed symptom. An event, not a sleep: the race is
        # then decided by the code under test rather than by the scheduler.
        release = asyncio.Event()

        async def fake_turn(ja: str) -> str:
            await release.wait()
            return f"[en] {ja}"

        t._turn = fake_turn  # type: ignore[assignment]
        # No trailing False: the second utterance is still OPEN when the mic stops,
        # so it is submitted inside `await worker_task`, one step before the
        # translation sentinel lands -- the tightest ordering the shutdown has.
        script = [True] * 30 + [False] * 5 + [True] * 30
        for _ in script:
            q.put_nowait(np.zeros(1600, dtype=np.float32))
        worker_task = asyncio.create_task(
            live_stt._vac_segments(
                engine, _StubVad(script), 1600, q, state, transcript, translator=t
            )
        )
        translator_task = asyncio.create_task(t.run())

        await live_stt.submit_audio_sentinel(q)  # run_session's finally, in order
        await worker_task
        t.submit_sentinel()
        release.set()
        await asyncio.wait_for(translator_task, live_stt.TRANSLATE_TIMEOUT_S + 5)
        assert t.enabled is True  # the drain finished; close() disables next
        await t.close()
        transcript.close()

    asyncio.run(session())

    lines = (tmp_path / "session.txt").read_text(encoding="utf-8").splitlines()
    tags = [line.split("] ", 1)[1].split(": ", 1)[0] for line in lines]
    texts = [line.split(": ", 1)[1] for line in lines]
    assert tags == ["SRC 1", "SRC 2", "TGT 1", "TGT 2"]  # nothing lost, nothing degraded
    assert all(text and TRANSCRIPT.startswith(text) for text in texts[:2])
    assert texts[2:] == [f"[en] {texts[0]}", f"[en] {texts[1]}"]  # each EN to its own JA


def test_closing_the_terminal_reaches_that_drain_instead_of_killing_the_process():
    """The other half of the same defect: the drain above was never reached.

    With the drain proven correct, only process death explained the two short
    sessions, and SIGHUP's default action is termination -- so closing the window
    killed live-stt outright. JA flushes as it lands while EN needs the drain,
    which is exactly one lost EN line per session, the last one.
    """
    installed = []

    async def install():
        loop = asyncio.get_running_loop()
        loop.add_signal_handler = lambda sig, callback, *args: installed.append((sig, callback))
        state = live_stt.State()
        live_stt._install_signal_handlers(state)
        return state

    state = asyncio.run(install())
    assert {sig for sig, _ in installed} == {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
    for _, callback in installed:
        callback()
    assert state.stopping is True


_HANGUP_CHILD = """
import asyncio, sys
from pathlib import Path
sys.path.insert(0, {root!r})
import live_stt

async def main():
    state = live_stt.State()
    live_stt._install_signal_handlers(state)
    f = live_stt.TranscriptFile(Path({path!r}))
    live_stt.emit_line("SRC", 1, "before hangup", f)
    while not state.stopping:
        await asyncio.sleep(0.01)
    live_stt.emit_line("TGT", 1, "after hangup", f)   # stdout is a dead pty here
    f.close()

asyncio.run(main())
"""


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_the_terminal_close_drains_to_the_transcript_over_a_real_pty(tmp_path):
    """What neither lock above can show: the OS delivering the signal.

    pty.fork gives the child a controlling terminal, so closing the master is a
    genuine hangup. Without SIGHUP handled this child dies of signal 1 with only
    its JA line on disk -- the live symptom exactly -- and without emit_line
    persisting first its EN line raises on the pty instead of reaching the file.

    forkpty warns because a fork under threads can deadlock on a lock the child
    never gets to release. The child here reaches execv in an attribute lookup and
    a list build -- the source string is rendered BEFORE the fork precisely so
    nothing else runs in it -- which is the documented way to stay safe.
    """
    transcript = tmp_path / "session.txt"
    source = _HANGUP_CHILD.format(root=str(Path(live_stt.__file__).parent), path=str(transcript))
    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - replaced by execv
        os.execv(sys.executable, [sys.executable, "-c", source])

    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:  # the child is up once its JA line lands
        if transcript.exists() and "SRC 1" in transcript.read_text(encoding="utf-8"):
            break
        time.sleep(0.01)
    os.close(master)  # <-- closing the terminal

    status = None
    while time.monotonic() < deadline and status is None:
        done, raw = os.waitpid(pid, os.WNOHANG)
        status = raw if done else None
        if status is None:
            time.sleep(0.01)
    if status is None:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        pytest.fail("child never exited after the hangup")

    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0  # not -SIGHUP
    lines = [ln.split("] ", 1)[-1] for ln in transcript.read_text(encoding="utf-8").splitlines()]
    assert lines == ["SRC 1: before hangup", "TGT 1: after hangup"]


class _Screen:
    """stdout double that stops the meter after `ticks` writes."""

    def __init__(self, state, ticks=1):
        self.state, self.ticks, self.writes = state, ticks, []

    def write(self, text):
        self.writes.append(text)
        if len(self.writes) >= self.ticks:
            self.state.stopping = True

    def flush(self):
        pass


def run_meter(monkeypatch, state, audio_q=None, translator=None, columns=80, tty=True):
    screen = _Screen(state)
    monkeypatch.setattr(live_stt, "_STDOUT_TTY", tty)
    monkeypatch.setattr(live_stt, "METER_INTERVAL", 0)
    monkeypatch.setattr(
        live_stt.shutil, "get_terminal_size", lambda *a: types.SimpleNamespace(columns=columns)
    )
    monkeypatch.setattr(sys, "stdout", screen)
    queue = audio_q if audio_q is not None else asyncio.Queue()
    asyncio.run(live_stt.meter(state, queue, translator))
    return screen.writes


class _TickingState(live_stt.State):
    """`stopping` flips True after `ticks` reads, so a meter that writes nothing
    off a TTY still terminates."""

    def __init__(self, ticks=2):
        self._ticks = ticks
        super().__init__()

    @property
    def stopping(self):
        self._ticks -= 1
        return self._ticks < 0

    @stopping.setter
    def stopping(self, _value):
        pass


def run_meter_log(monkeypatch, state, audio_q=None, translator=None):
    """Off-TTY meter run; returns the lines it logged."""
    logged: list[str] = []
    screen = _Screen(state)
    monkeypatch.setattr(live_stt, "_STDOUT_TTY", False)
    monkeypatch.setattr(live_stt, "METER_LOG_INTERVAL", 0)
    monkeypatch.setattr(live_stt.logger, "info", lambda msg, *a: logged.append(msg % a))
    monkeypatch.setattr(sys, "stdout", screen)
    queue = audio_q if audio_q is not None else asyncio.Queue()
    asyncio.run(live_stt.meter(state, queue, translator))
    assert screen.writes == [], "carriage returns would corrupt a redirected stream (L-006)"
    return logged


def assert_meter_stream_pair(monkeypatch, stdout_tty, stderr_tty, draws, logs):
    state = live_stt.State() if stdout_tty else _TickingState(ticks=1)
    state.dropped = 7
    screen = _Screen(state)
    logged: list[str] = []
    monkeypatch.setattr(live_stt, "_STDOUT_TTY", stdout_tty)
    monkeypatch.setattr(live_stt, "_STDERR_TTY", stderr_tty)
    monkeypatch.setattr(live_stt, "METER_INTERVAL", 0)
    monkeypatch.setattr(live_stt, "METER_LOG_INTERVAL", 0)
    monkeypatch.setattr(live_stt.logger, "info", lambda msg, *a: logged.append(msg % a))
    monkeypatch.setattr(sys, "stdout", screen)

    asyncio.run(live_stt.meter(state, asyncio.Queue()))

    expected_screen = [f"{live_stt._LINE_CLEAR}  drop=7"] if draws else []
    expected_log = ["backlog peak: drop=7"] if logs else []
    assert screen.writes == expected_screen
    assert logged == expected_log


def test_a_shared_terminal_draws_the_status_line_without_logging_the_peak(monkeypatch):
    assert_meter_stream_pair(monkeypatch, stdout_tty=True, stderr_tty=True, draws=True, logs=False)


def test_redirected_stderr_keeps_the_status_line_and_logs_the_peak(monkeypatch):
    assert_meter_stream_pair(monkeypatch, stdout_tty=True, stderr_tty=False, draws=True, logs=True)


def test_redirected_stdout_logs_the_peak_without_drawing_the_status_line(monkeypatch):
    assert_meter_stream_pair(monkeypatch, stdout_tty=False, stderr_tty=True, draws=False, logs=True)


def test_redirecting_both_streams_logs_the_peak_without_drawing_the_status_line(monkeypatch):
    assert_meter_stream_pair(
        monkeypatch, stdout_tty=False, stderr_tty=False, draws=False, logs=True
    )


def test_the_meter_never_draws_off_a_terminal(monkeypatch):
    """Carriage returns would corrupt a redirected transcript (L-006)."""
    state = _TickingState()
    state.partial = "あいうえお"
    state.dropped = 7

    assert run_meter_log(monkeypatch, state) == ["backlog peak: drop=7"]


def test_a_clean_session_logs_no_backlog_at_all(monkeypatch):
    """A soak that never fell behind must cost nothing to redirect."""
    assert run_meter_log(monkeypatch, _TickingState(ticks=5)) == []


def test_the_logged_counters_are_the_peaks_not_the_instant_depths(monkeypatch):
    """A depth that has already drained is exactly what a redirected run cannot see."""
    state = _TickingState()
    audio_q = live_stt.AudioQueue()
    audio_q.put_nowait(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))
    audio_q.get_nowait()  # drained before the meter ever looks
    state.max_segment_queue_depth = 3
    translator = types.SimpleNamespace(
        dropped_translations=5, degenerate_captions=1, stale_translations=0
    )

    (line,) = run_meter_log(monkeypatch, state, audio_q, translator)

    assert line == "backlog peak: q=0.50s seg=3 tdrop=5 tskip=1"


def test_the_log_stays_quiet_until_a_peak_actually_moves(monkeypatch):
    """Bounded cadence: one line per thing learned, not one per tick."""
    state = _TickingState(ticks=4)
    audio_q = live_stt.AudioQueue()
    audio_q.put_nowait(np.zeros(SAMPLE_RATE // 4, dtype=np.float32))
    ticked = []

    async def grow(_delay):
        ticked.append(1)
        if len(ticked) == 2:
            state.dropped = 1

    monkeypatch.setattr(live_stt.asyncio, "sleep", grow)

    assert run_meter_log(monkeypatch, state, audio_q) == [
        "backlog peak: q=0.25s",
        "backlog peak: q=0.25s drop=1",
    ]


def test_an_idle_meter_writes_only_the_line_clear(monkeypatch):
    state = live_stt.State()

    assert run_meter(monkeypatch, state) == [live_stt._LINE_CLEAR]


def test_the_meter_shows_each_backlog_counter_only_when_it_is_nonzero(monkeypatch):
    state = live_stt.State()
    audio_q = live_stt.AudioQueue()
    audio_q.put_nowait(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))
    state.segment_queue_depth = 3
    state.dropped = 2
    translator = types.SimpleNamespace(
        dropped_translations=5, degenerate_captions=1, stale_translations=0
    )

    written = run_meter(monkeypatch, state, audio_q, translator)[0]

    assert "q=0.50s" in written
    assert "seg=3" in written
    assert "drop=2" in written
    assert "tdrop=5" in written
    assert "tskip=1" in written


def test_the_meter_hides_a_translator_with_no_dropped_turns(monkeypatch):
    state = live_stt.State()
    translator = types.SimpleNamespace(
        dropped_translations=0, degenerate_captions=0, stale_translations=0
    )

    written = run_meter(monkeypatch, state, translator=translator)[0]

    assert "tdrop" not in written
    assert "tskip" not in written


def test_the_meter_counts_captions_the_recognizer_invented(monkeypatch):
    """skip= is a content decision and drop= is a backlog one; a soak reading that
    conflated them would blame the machine for a caption nobody spoke."""
    assert "skip" not in run_meter(monkeypatch, live_stt.State())[0]

    state = live_stt.State()
    state.dropped_captions = 6
    written = run_meter(monkeypatch, state)[0]

    assert "skip=6" in written
    assert "drop=" not in written


def test_the_meter_separates_declined_captions_from_backlog_drops(monkeypatch):
    """tdrop= means translation fell behind and tskip= means a caption was
    declined as repetition (M13.1); one soak reading must never carry the other."""
    state = live_stt.State()
    translator = types.SimpleNamespace(
        dropped_translations=0, degenerate_captions=4, stale_translations=0
    )

    written = run_meter(monkeypatch, state, translator=translator)[0]

    assert "tskip=4" in written
    assert "tdrop" not in written


def test_the_meter_gives_stale_skips_a_field_of_their_own(monkeypatch):
    """A caption dropped for AGE reached the queue and was not evicted by overflow,
    so it is neither tskip= nor tdrop=; folding it into either corrupts the soak
    reading that tells backpressure apart from a content or timeliness decision."""
    state = live_stt.State()
    translator = types.SimpleNamespace(
        dropped_translations=0, degenerate_captions=0, stale_translations=3
    )

    written = run_meter(monkeypatch, state, translator=translator)[0]

    assert "tstale=3" in written
    assert "tdrop" not in written
    assert "tskip" not in written

    quiet = types.SimpleNamespace(
        dropped_translations=0, degenerate_captions=0, stale_translations=0
    )
    assert "tstale" not in run_meter(monkeypatch, live_stt.State(), translator=quiet)[0]


def test_a_long_caption_is_tail_truncated_to_the_exact_remaining_width(monkeypatch):
    """A wrapped line survives the next line-clear as residue, so the body must fit.

    Pinned as literal bytes rather than a bound: `room` reserves the separator's
    width and the write spends it, so the two constants must move together. A
    bound (`len(body) <= columns - 1`) stays green when the reserve grows by one
    and silently eats a caption character.
    """
    state = live_stt.State()
    state.partial = "".join(str(i % 10) for i in range(200))
    state.dropped = 4

    written = run_meter(monkeypatch, state, columns=40)[0]

    # 8 status + 3 separator + 28 newest caption characters = 39, one column
    # short of 40 because writing the last column wraps the line.
    assert written == f"{live_stt._LINE_CLEAR}  drop=4   2345678901234567890123456789"
    assert len(written) - len(live_stt._LINE_CLEAR) == 39


def test_a_status_without_a_caption_writes_no_separator(monkeypatch):
    state = live_stt.State()
    state.dropped = 4

    assert run_meter(monkeypatch, state)[0] == f"{live_stt._LINE_CLEAR}  drop=4"


def test_a_status_filling_the_line_drops_the_caption_whole(monkeypatch):
    """`room` hitting 0 must suppress the caption, or the status line wraps."""
    state = live_stt.State()
    state.partial = "".join(str(i % 10) for i in range(200))
    state.dropped = 4

    assert run_meter(monkeypatch, state, columns=12)[0] == f"{live_stt._LINE_CLEAR}  drop=4"


def test_a_fully_settled_caption_carries_no_escape_codes(monkeypatch):
    """Nothing withheld means nothing to distinguish, so the body stays plain."""
    state = live_stt.State()
    state.partial = "settled"

    assert run_meter(monkeypatch, state)[0] == f"{live_stt._LINE_CLEAR}   settled"


def test_the_withheld_tail_of_a_caption_is_dimmed(monkeypatch):
    """The reader must be able to tell settled text from text still being revised.

    Showing the tail at all is what took per-character lag from 2.535 s to
    1.187 s p50; dimming it is what keeps that affordable, because the dim run
    is the only part a later decode may rewrite.
    """
    state = live_stt.State()
    state.partial = "settled"
    state.provisional = "tail"

    written = run_meter(monkeypatch, state)[0]

    assert written == f"{live_stt._LINE_CLEAR}   settled{live_stt._DIM}tail{live_stt._UNDIM}"


def test_a_truncated_caption_dims_exactly_the_surviving_tail(monkeypatch):
    """Truncation cuts from the left, so the dim run must be re-found, not stored."""
    state = live_stt.State()
    state.partial = "0123456789"
    state.provisional = "abcde"

    # room = (12 - 1) - 0 status - 3 separator = 8 columns.
    assert (
        run_meter(monkeypatch, state, columns=12)[0]
        == f"{live_stt._LINE_CLEAR}   789{live_stt._DIM}abcde{live_stt._UNDIM}"
    )
    # room = 2: the cut reaches past the settled text entirely. A fresh state,
    # because the screen stub stops the meter it was handed.
    narrow = live_stt.State()
    narrow.partial, narrow.provisional = "0123456789", "abcde"
    assert (
        run_meter(monkeypatch, narrow, columns=6)[0]
        == f"{live_stt._LINE_CLEAR}   {live_stt._DIM}de{live_stt._UNDIM}"
    )


def test_a_japanese_caption_is_cut_to_columns_not_characters(monkeypatch):
    """One kana is TWO terminal columns.

    Cutting by character count fits twice the columns available, the line wraps,
    and `_LINE_CLEAR` erases only the row the cursor sits on -- so the wrapped
    remainder stays on screen as residue for the rest of the session.
    """
    state = live_stt.State()
    state.partial = "あいうえおかきくけこ"  # 10 characters, 20 columns

    # room = (14 - 1) - 3 = 10 columns, which is the newest FIVE kana.
    assert run_meter(monkeypatch, state, columns=14)[0] == f"{live_stt._LINE_CLEAR}   かきくけこ"


# --- CLI flags (P1 defaults, mutual exclusion) --------------------------------


def run_cli(monkeypatch, *argv):
    """Run `main()` with both preflights and the session stubbed out.

    `check_device` is stubbed alongside `check_models` because it is the sibling
    preflight: unstubbed it probes the real accelerator, so these CLI tests would
    pass or fail on whether the host running them happens to have an NPU.
    """
    seen = {}
    monkeypatch.setattr(sys, "argv", ["live-stt", *argv])

    def check_models(engine, two_way=False, _level="local"):
        seen["preflight"] = engine
        return None

    def check_device(engine, device=live_stt.ASR_DEVICE):
        seen["device_preflight"] = (engine, device)
        return None

    async def run_session(args):
        seen["args"] = args

    monkeypatch.setattr(live_stt, "check_models", check_models)
    monkeypatch.setattr(live_stt, "check_device", check_device)
    monkeypatch.setattr(live_stt, "run_session", run_session)
    monkeypatch.setattr(live_stt, "_supervise_session", lambda args: live_stt._run_cli(args) or 0)
    keep_session_globals(monkeypatch)
    live_stt.main()
    return seen


def test_a_bare_run_announces_whisper_on_the_shipped_accelerator(monkeypatch, capsys):
    seen = run_cli(monkeypatch)

    assert seen["preflight"] == "whisper"
    assert (
        "Engine: whisper (local OpenVINO NPU; speech recognition runs offline)"
        in capsys.readouterr().out
    )


def test_the_asr_device_flag_reaches_the_session_and_the_banner(monkeypatch, capsys):
    seen = run_cli(monkeypatch, "--asr-device", "GPU")

    assert seen["args"].asr_device == "GPU"
    assert "local OpenVINO GPU" in capsys.readouterr().out
    # The preflight must be asked about the REQUESTED device, or a run on an
    # absent accelerator clears a check aimed at the default one.
    assert seen["device_preflight"] == ("whisper", "GPU")


@pytest.mark.parametrize("device", ["CPU", "AUTO", "gpu"])
def test_the_asr_device_flag_admits_the_two_modes_alone(monkeypatch, capsys, device):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, "--asr-device", device)

    assert exit_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_a_sherpa_engine_is_announced_as_sherpa_not_openvino(monkeypatch, capsys):
    seen = run_cli(monkeypatch, "--engine", "parakeet")

    assert seen["preflight"] == "parakeet"
    assert (
        "Engine: parakeet (local sherpa-onnx; speech recognition runs offline)"
        in capsys.readouterr().out
    )


def test_every_engine_directory_is_selectable_from_the_command_line(monkeypatch):
    for engine in live_stt.ENGINE_DIRS:
        assert run_cli(monkeypatch, "--engine", engine)["preflight"] == engine


def test_the_engine_choices_are_listed_in_a_stable_order(monkeypatch, capsys):
    """`--help` renders `choices` in iteration order, so an unsorted one drifts."""
    monkeypatch.setattr(sys, "argv", ["live-stt", "--help"])

    with pytest.raises(SystemExit) as exit_info:
        keep_session_globals(monkeypatch)
        live_stt.main()

    assert exit_info.value.code == 0
    assert "{" + ",".join(sorted(live_stt.ENGINE_DIRS)) + "}" in capsys.readouterr().out


def test_an_unknown_engine_is_refused_before_anything_loads(monkeypatch):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, "--engine", "gemini")
    assert exit_info.value.code == 2


def test_the_context_seed_defaults_to_empty_and_is_passed_through(monkeypatch):
    assert run_cli(monkeypatch)["args"].context == ""
    assert run_cli(monkeypatch, "--context", "医療の会議")["args"].context == "医療の会議"


def test_the_translation_leg_is_on_by_default_and_switchable_off(monkeypatch):
    """Parse level only; the source-only degrade itself needs a live session (L-004)."""
    assert run_cli(monkeypatch)["args"].no_translate is False
    assert run_cli(monkeypatch, "--no-translate")["args"].no_translate is True


def test_saving_to_a_path_and_not_saving_at_all_cannot_be_asked_for_together(monkeypatch):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, "-o", "/tmp/x.txt", "--no-save")
    assert exit_info.value.code == 2


def test_a_missing_model_stops_the_run_before_the_session_starts(monkeypatch, capsys):
    started = []
    monkeypatch.setattr(sys, "argv", ["live-stt"])
    monkeypatch.setattr(live_stt, "check_models", lambda *_args: "Missing model files")

    async def run_session(args):
        started.append(args)

    monkeypatch.setattr(live_stt, "run_session", run_session)
    monkeypatch.setattr(live_stt, "_supervise_session", lambda args: live_stt._run_cli(args) or 0)

    with pytest.raises(SystemExit) as exit_info:
        keep_session_globals(monkeypatch)
        live_stt.main()

    assert exit_info.value.code == 1
    assert started == []
    assert "Missing model files" in capsys.readouterr().err
