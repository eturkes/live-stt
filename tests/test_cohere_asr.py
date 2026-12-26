"""cohere_asr.py: the front end, the greedy loop and the detokeniser that openvino.genai lacks.

`cohere_features.json` = four rows of transformers' own extractor (5.27.1,
`CohereAsrFeatureExtractor(dither=0.0)`) over the signal `_signal` draws. The graphs are fakes:
the real ones are 2.3 GB of gitignored weights, and what they hear is measured, never gated. The
graph edits run on a small model of their shape, on the CPU: equal numbers before + after.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import openvino
import pytest
from openvino import opset13 as ops

import cohere_asr

REFERENCE = json.loads((Path(__file__).parent / "cohere_features.json").read_text("utf-8"))
END = 3
SPECIAL = {"<unk>": 0, "<|nospeech|>": 1, "<pad>": 2, "<|endoftext|>": END}
PROMPT = ["<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>"]
SPECIAL |= {piece: 4 + i for i, piece in enumerate([*PROMPT, "<|ja|>", "<|en|>"])}
PIECES = {"▁": 10, "晴れ": 11, "▁It": 12, "▁is": 13, "<0xE3>": 14, "<0x81>": 15, "<0x82>": 16}
VOCAB = SPECIAL | PIECES


def _signal() -> np.ndarray:
    rng = np.random.default_rng(20261225)
    t = np.arange(16000 * 3 + 77) / 16000
    tone = 0.3 * np.sin(2 * np.pi * (120 * t + 900 * t * t))
    return ((tone + 0.02 * rng.standard_normal(len(t))) * np.minimum(1, t)).astype(np.float32)


def test_the_features_are_the_reference_extractors() -> None:
    mel = cohere_asr.log_mel(_signal())
    assert mel.shape == (REFERENCE["frames"], 128)
    assert mel.dtype == np.float32
    for row, expected in REFERENCE["rows"].items():
        np.testing.assert_allclose(mel[int(row)], expected, atol=2e-3)


def test_silence_has_finite_features() -> None:
    assert np.isfinite(cohere_asr.log_mel(np.zeros(16000, np.float32))).all()


class _Request:
    """One graph: records what it was fed, the decoder answering by a script of token ids."""

    def __init__(self, part: str, script: list[int]) -> None:
        self.part, self.script = part, script
        self.calls: list[dict] = []
        self.tensors: dict[str, object] = {}
        self.resets = 0

    def create_infer_request(self) -> _Request:
        return self

    def get_compiled_model(self) -> types.SimpleNamespace:
        names = ("input_ids", "position_ids", "encoder_mask", "beam_idx")
        names += ("cross_key.0", "cross_value.0")
        ports = [types.SimpleNamespace(get_any_name=lambda n=n: n) for n in names]
        return types.SimpleNamespace(inputs=ports)

    def reset_state(self) -> None:
        self.resets += 1
        self.answered = 0

    def set_tensor(self, name: str, tensor: object) -> None:
        self.tensors[name] = tensor

    def infer(self, inputs: dict) -> None:
        self.calls.append({name: np.array(value) for name, value in inputs.items()})

    def get_tensor(self, name: str) -> object:
        if self.part == "encoder":
            return (name, len(self.calls))
        logits = np.zeros((1, self.calls[-1]["input_ids"].shape[1], len(VOCAB)), np.float32)
        logits[0, :-1, END] = 9.0  # every position but the last is noise to the caller
        logits[0, -1, self.script[min(self.answered, len(self.script) - 1)]] = 5.0
        self.answered += 1
        return types.SimpleNamespace(data=logits)


RNG = np.random.default_rng(20261225)
HEAD = RNG.normal(size=(8, 16)).astype(np.float32)


def _attention_model() -> openvino.Model:
    """Two attentions over one boolean mask, then a head: the shape of the published graphs."""
    shape = openvino.PartialShape([1, -1, 8])
    x = ops.parameter(shape, np.float32, name="x")
    cross = ops.parameter(shape, np.float32, name="cross_value.0")
    keep = ops.parameter(openvino.PartialShape([1, -1]), np.int64, name="keep")
    mask = ops.unsqueeze(ops.greater(keep, np.int64(0)), np.int64(1))
    once = ops.scaled_dot_product_attention(x, x, x, mask)
    twice = ops.scaled_dot_product_attention(once, once, cross, mask)
    head = ops.matmul(twice, HEAD, False, False)
    hidden = ops.add(once, np.float32(1))
    results = []
    for node, name in ((head, "logits"), (twice, "cross_key.0"), (hidden, "boundary_hidden")):
        node.output(0).set_names({name})
        results.append(ops.result(node))
    return openvino.Model(results, [x, keep, cross], "attention")  # type: ignore[misc]


def _run(model: openvino.Model, x: np.ndarray, keep: np.ndarray) -> dict[str, np.ndarray]:
    request = openvino.Core().compile_model(model, "CPU").create_infer_request()
    half = request.get_tensor("cross_value.0").element_type == openvino.Type.f16
    request.infer(
        {"x": x, "keep": keep, "cross_value.0": x.astype(np.float16 if half else np.float32)}
    )
    names = [port.get_any_name() for port in model.outputs]
    return {name: request.get_tensor(name).data.copy() for name in names}


@pytest.fixture(scope="module")
def published() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    # Values a half-precision number holds exactly, so the edit itself may change nothing.
    x = RNG.normal(size=(1, 7, 8)).astype(np.float16).astype(np.float32)
    keep = np.array([[1, 1, 1, 1, 1, 0, 0]])
    return x, keep, _run(_attention_model(), x, keep)


def _masks(model: openvino.Model) -> set[str]:
    attentions = (op for op in model.get_ops() if op.get_type_name() == "ScaledDotProductAttention")
    return {op.input(3).get_element_type().get_type_name() for op in attentions}


def test_float_masks_change_every_attention_and_no_number(published) -> None:
    x, keep, numbers = published
    model = _attention_model()
    assert _masks(model) == {"boolean"}
    assert cohere_asr._float_masks(model) == 2
    assert _masks(model) == {"f32"}
    for name, value in _run(model, x, keep).items():
        np.testing.assert_allclose(value, numbers[name], atol=1e-6, err_msg=name)


def test_lean_io_keeps_the_last_row_and_halves_the_cross_tensors(published) -> None:
    x, keep, numbers = published
    model = _attention_model()
    cohere_asr._lean_io(model)
    assert model.input("cross_value.0").get_element_type() == openvino.Type.f16
    lean = _run(model, x, keep)
    assert set(lean) == {"logits", "cross_key.0"}
    assert lean["logits"].shape == (1, 1, 16)
    np.testing.assert_allclose(lean["logits"][0, -1], numbers["logits"][0, -1], atol=1e-6)
    assert lean["cross_key.0"].dtype == np.float16
    np.testing.assert_allclose(lean["cross_key.0"], numbers["cross_key.0"], atol=1e-3)


def _transcriber(monkeypatch, tmp_path: Path, script: list[int]):
    added = [{"id": i, "content": p, "special": True} for p, i in SPECIAL.items()]
    spec = {"model": {"vocab": VOCAB}, "added_tokens": added}
    (tmp_path / "tokenizer.json").write_text(json.dumps(spec), "utf-8")
    graphs: dict[str, _Request] = {}
    asked: list[tuple] = []

    class Core:
        def read_model(self, path: Path) -> list:
            return [path]

        def compile_model(self, model: list, device: str, config: dict) -> _Request:
            path, *edits = model
            part = path.name.split("_")[1]
            asked.append((path.parent, edits, device, config))
            graphs[part] = _Request(part, script)
            return graphs[part]

    monkeypatch.setitem(sys.modules, "openvino", types.SimpleNamespace(Core=Core))
    for edit in ("_float_masks", "_lean_io"):
        monkeypatch.setattr(cohere_asr, edit, lambda model, name=edit: model.append(name))
    made = cohere_asr.CohereTranscriber(tmp_path, "GPU", tmp_path / "cache")
    cache = {"CACHE_DIR": str(tmp_path / "cache")}
    assert asked == [(tmp_path, ["_float_masks", "_lean_io"], "GPU", cache)] * 2
    return made, graphs["encoder"], graphs["decoder"]


@pytest.mark.parametrize("language", ["ja", "en"])
def test_the_prompt_names_the_language_and_the_loop_ends_at_the_end_token(
    monkeypatch, tmp_path, language
) -> None:
    hears, encoder, decoder = _transcriber(monkeypatch, tmp_path, [12, 13, END])
    assert hears.transcribe(_signal(), language) == "It is"

    prompt = [VOCAB[p] for p in ("▁", *PROMPT, f"<|{language}|>")]
    assert [call["input_ids"].tolist() for call in decoder.calls] == [[prompt], [[12]], [[13]]]
    positions = [call["position_ids"].tolist() for call in decoder.calls]
    assert positions == [[[0, 1, 2, 3, 4, 5]], [[6]], [[7]]]
    assert all(call["beam_idx"].tolist() == [0] for call in decoder.calls)
    assert decoder.tensors == {
        name: (name, 1) for name in ("encoder_mask", "cross_key.0", "cross_value.0")
    }
    [heard] = encoder.calls
    frames = REFERENCE["frames"]
    assert heard["attention_mask"].tolist() == [[1] * frames + [0] * (400 - frames)]
    np.testing.assert_array_equal(
        heard["input_features"][0, :frames], cohere_asr.log_mel(_signal())
    )
    assert not heard["input_features"][0, frames:].any()


def test_every_clip_starts_from_a_cleared_decoder(monkeypatch, tmp_path) -> None:
    hears, _, decoder = _transcriber(monkeypatch, tmp_path, [11, END])
    assert [hears.transcribe(_signal(), "ja") for _ in range(2)] == ["晴れ", "晴れ"]
    assert decoder.resets == 2


@pytest.mark.parametrize(
    ("script", "text"),
    [
        ([END], ""),
        ([10, 10, END], ""),
        ([14, 15, 16, 11, END], "あ晴れ"),  # one character over three byte tokens
        ([14, 15, END], "\ufffd"),  # a cut character is marked, never an exception
        ([1, 11, 5, END], "晴れ"),  # special tokens are not text
        ([12, 10, 13, END], "It  is"),
    ],
)
def test_tokens_become_text(monkeypatch, tmp_path, script, text) -> None:
    hears, _, _ = _transcriber(monkeypatch, tmp_path, script)
    assert hears.transcribe(_signal(), "ja") == text


def test_a_decode_loop_ends_at_the_cap_its_seconds_allow(monkeypatch, tmp_path) -> None:
    hears, _, decoder = _transcriber(monkeypatch, tmp_path, [11])
    seconds = len(_signal()) / 16000
    text = hears.transcribe(_signal(), "ja")
    assert len(decoder.calls) == len(text) / 2
    assert 32 + 16 * seconds <= len(decoder.calls) < 33 + 16 * seconds


def test_a_loop_over_the_longest_clip_stays_inside_the_position_tables(
    monkeypatch, tmp_path
) -> None:
    hears, _, decoder = _transcriber(monkeypatch, tmp_path, [11])
    hears.transcribe(np.ones(35 * 16000, np.float32), "ja")
    last = max(int(call["position_ids"].max()) for call in decoder.calls)
    assert 500 < last < 512  # the graph's cosine, sine and causal tables hold 512 rows


@pytest.mark.parametrize("frames", [2, 399, 400, 401, 3500])
def test_the_padding_is_whole_steps_and_never_empty(monkeypatch, tmp_path, frames) -> None:
    hears, encoder, _ = _transcriber(monkeypatch, tmp_path, [END])
    hears.transcribe(np.ones(frames * 160, np.float32), "ja")
    [mask] = encoder.calls[0]["attention_mask"]
    assert len(mask) % 400 == 0 and 0 < len(mask) - frames <= 400
    assert mask.sum() == frames


def test_a_clip_too_short_for_features_is_no_speech(monkeypatch, tmp_path) -> None:
    hears, encoder, _ = _transcriber(monkeypatch, tmp_path, [11, END])
    assert hears.transcribe(np.ones(319, np.float32), "ja") == ""
    assert encoder.calls == []


def test_a_clip_past_the_models_window_is_refused(monkeypatch, tmp_path) -> None:
    hears, encoder, _ = _transcriber(monkeypatch, tmp_path, [END])
    with pytest.raises(ValueError, match="longer than 35 s"):
        hears.transcribe(np.zeros(35 * 16000 + 1, np.float32), "ja")
    assert encoder.calls == []
