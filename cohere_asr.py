"""Cohere Transcribe 2.0 on OpenVINO: 16 kHz samples + a language -> text.

openvino.genai has no pipeline for this architecture, so its log-mel front end, greedy loop and
detokeniser live here. One-way boundary (D-002): no app config, no session state, no terminal.
"""

import json
import math
import re
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
MAX_SECONDS = 35.0  # what the encoder was trained on
HOP = 160
FFT = 512
MELS = 128
PREEMPHASIS = 0.97
# The encoder's input is padded to whole steps of this many 10 ms frames: every new length costs
# the GPU plugin a kernel build.
FRAME_STEP = 400
# A decode loop runs to this cap; the decoder's position tables hold POSITIONS rows.
TOKENS_PER_S = 16
TOKENS_FLOOR = 32
POSITIONS = 512


def _mel_filters() -> np.ndarray:
    """Slaney-scale, area-normalised triangles over 0-8000 Hz, [FFT bins, MELS]."""
    log_step = math.log(6.4) / 27  # the scale is linear to 1000 Hz = mel 15, then logarithmic
    top = 15 + math.log(SAMPLE_RATE / 2 / 1000) / log_step
    mels = np.linspace(0, top, MELS + 2)
    edges = np.where(mels < 15, mels * 200 / 3, 1000 * np.exp(log_step * (mels - 15)))
    low, centre, high = edges[:-2], edges[1:-1], edges[2:]
    hz = np.linspace(0, SAMPLE_RATE / 2, FFT // 2 + 1)[:, None]
    triangles = np.minimum((hz - low) / (centre - low), (high - hz) / (high - centre))
    return np.maximum(0, triangles) * (2 / (high - low))


_FILTERS = _mel_filters()
_WINDOW = np.pad(np.hanning(400), (FFT - 400) // 2)


def log_mel(samples: np.ndarray) -> np.ndarray:
    """The model's input frames, [len(samples) // HOP, MELS], each bin normalised over the clip.

    The reference first adds seeded torch noise of 1e-5, which numpy cannot draw. Left out: a
    mel bin holds ~1e-9 of it, 18 dB under the 2^-24 the logarithm starts from.
    """
    x = np.append(samples[:1], samples[1:] - PREEMPHASIS * samples[:-1])
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, FFT // 2), FFT)[::HOP]
    power = np.abs(np.fft.rfft(frames[: len(samples) // HOP] * _WINDOW)) ** 2
    mel = np.log(power @ _FILTERS + 2.0**-24)
    return ((mel - mel.mean(axis=0)) / (mel.std(axis=0, ddof=1) + 1e-5)).astype(np.float32)


def _float_masks(model) -> int:
    """Boolean attention masks -> 0 | -inf, the same sum; returns how many attentions changed.

    The GPU plugin leaves an attention with a boolean mask out of its fused kernel: plain matrix
    products then build new kernels at each decoder length.
    """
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
            done[key] = ops.select(source, np.float32(0), np.float32(-np.inf)).output(0)
        mask.replace_source_output(done[key])
        count += 1
    model.validate_nodes_and_infer_types()
    return count


def _lean_io(model) -> None:
    """Half-precision cross tensors, one row of logits, no output that nobody reads.

    The GPU computes in half precision: a full-precision tensor between encoder and decoder is
    converted again at every token, and the prompt's six rows of logits serve one argmax.
    """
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


def _for_gpu(model):
    """The published graph as this GPU runs it fastest, at the same text (eval_cohere_gpu.py)."""
    _float_masks(model)
    _lean_io(model)
    return model


class CohereTranscriber:
    """The int8 encoder + the stateful decoder, one clip at a time; not thread-safe."""

    def __init__(self, model_dir: Path, device: str, cache_dir: Path | None = None):
        import openvino  # noqa: PLC0415  -- only the level that uses it pays the import

        spec = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
        vocab: dict[str, int] = spec["model"]["vocab"]
        special = {t["id"] for t in spec["added_tokens"] if t["special"]}
        self._pieces = [b""] * len(vocab)
        for piece, token in vocab.items():
            if token in special:
                continue
            byte = re.fullmatch(r"<0x([0-9A-F]{2})>", piece)
            text = piece.replace("▁", " ").encode()
            self._pieces[token] = bytes.fromhex(byte[1]) if byte else text
        self._prompts = {
            language: [
                vocab[piece]
                for piece in (
                    "▁",
                    "<|startofcontext|>",
                    "<|startoftranscript|>",
                    "<|pnc|>",
                    "<|verbatim|>",
                    f"<|{language}|>",
                )
            ]
            for language in ("ja", "en")
        }
        self._end = vocab["<|endoftext|>"]
        core = openvino.Core()
        config = {} if cache_dir is None else {"CACHE_DIR": str(cache_dir)}
        self._encoder, self._decoder = (
            core.compile_model(
                _for_gpu(core.read_model(model_dir / f"openvino_{part}_model.xml")), device, config
            ).create_infer_request()
            for part in ("encoder", "decoder")
        )
        ports = self._decoder.get_compiled_model().inputs
        names = [port.get_any_name() for port in ports]
        self._cross = [name for name in names if name.startswith("cross_")]

    def transcribe(self, samples: np.ndarray, language: str) -> str:
        """The clip's text; "" where the model hears no speech."""
        seconds = len(samples) / SAMPLE_RATE
        if seconds > MAX_SECONDS:
            raise ValueError(f"a clip of {seconds:.1f} s is longer than {MAX_SECONDS:.0f} s")
        if len(samples) < 2 * HOP:
            return ""  # the features are normalised over the clip: one frame has no spread
        mel = log_mel(samples)
        # The reference carries one masked frame past the clip's end, so the padding never is zero.
        length = (len(mel) // FRAME_STEP + 1) * FRAME_STEP
        padded = np.zeros((1, length, MELS), dtype=np.float32)
        padded[0, : len(mel)] = mel
        mask = np.zeros((1, length), dtype=np.int64)
        mask[0, : len(mel)] = 1
        self._encoder.infer({"input_features": padded, "attention_mask": mask})
        for name in ("encoder_mask", *self._cross):
            self._decoder.set_tensor(name, self._encoder.get_tensor(name))
        self._decoder.reset_state()
        step, heard, position = self._prompts[language], [], 0
        cap = min(TOKENS_FLOOR + TOKENS_PER_S * seconds, POSITIONS - len(step))
        while len(heard) < cap:
            self._decoder.infer(
                {
                    "input_ids": np.array([step], dtype=np.int64),
                    "position_ids": np.arange(position, position + len(step))[None],
                    "beam_idx": np.zeros(1, dtype=np.int32),
                }
            )
            token = int(self._decoder.get_tensor("logits").data[0, -1].argmax())
            if token == self._end:
                break
            heard.append(token)
            position += len(step)
            step = [token]
        text = b"".join(self._pieces[token] for token in heard).decode("utf-8", "replace")
        return text.strip()
