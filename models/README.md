# models/

Local STT model weights. This directory is gitignored, except for this file.

The default engine needs the Japanese Whisper model and the silero VAD, which is
about 735 MB. English decoding (`--two-way` or `--source-lang en`) adds the
large-v3-turbo model, about 790 MB. `--level medium` adds Cohere Transcribe 2.0,
about 2.3 GB. Each sherpa fallback engine adds its own directory. Everything
together is about 5.2 GB.

```
models/
├── silero_vad.onnx                                        # all engines
├── openvino/
│   ├── whisper-ja-760m-int8-ov/                            # --engine whisper (default): Japanese
│   │   ├── openvino_encoder_model.xml / .bin
│   │   ├── openvino_decoder_model.xml / .bin
│   │   ├── openvino_tokenizer.xml / .bin
│   │   ├── openvino_detokenizer.xml / .bin
│   │   └── config.json, generation_config.json, tokenizer.json, ...
│   ├── whisper-large-v3-turbo-int8-ov/                     # English: --two-way, --source-lang en
│   │   ├── openvino_encoder_model.xml / .bin
│   │   ├── openvino_decoder_model.xml / .bin
│   │   ├── openvino_tokenizer.xml / .bin
│   │   ├── openvino_detokenizer.xml / .bin
│   │   └── config.json, generation_config.json, tokenizer.json, ...
│   ├── cohere-transcribe-2-int8-ov/                        # --level medium
│   │   ├── openvino_encoder_model.xml / .bin
│   │   ├── openvino_decoder_model.xml / .bin
│   │   └── tokenizer.json
│   └── cache/                                              # OpenVINO compile cache (generated)
├── lid/
│   └── d2-ecapa/                                           # --two-way language detection
│       ├── voxlingua107.onnx
│       ├── lang_map.json
│       └── manifest.json
├── sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/       # --engine k2v2
│   ├── encoder-epoch-99-avg-1.int8.onnx
│   ├── decoder-epoch-99-avg-1.onnx
│   ├── joiner-epoch-99-avg-1.onnx
│   └── tokens.txt
└── sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8/   # --engine parakeet
    ├── model.int8.onnx
    └── tokens.txt
```

## Download

The default engine needs the silero VAD and the Japanese Whisper model. Run these
commands from the repository root. Each `sha256sum --check` command verifies the
files that live-stt loads. If a check fails, delete those files and do not use
them.

```sh
curl --fail -Lo models/silero_vad.onnx \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
sha256sum --check --strict <<'EOF'
9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6  models/silero_vad.onnx
EOF
```

The Japanese model has no published OpenVINO version, so you must convert it once.
The conversion uses a separate temporary environment with PyTorch, about 2 GB.
The revision in the command is pinned. Each package version is pinned too. PyTorch
and torchvision come from the PyTorch CPU index, as Linux x86-64 files that uv
checks against their SHA-256 hashes. All other packages come from PyPI only, as
they were on the `--exclude-newer` date. The conversion runs with `PYTHONPATH` and
`LD_LIBRARY_PATH` removed. If an OpenVINO archive is on these paths, the
conversion can use it instead of the pinned OpenVINO packages.

```sh
uv venv /tmp/ov-export --python 3.15
uv pip install --python /tmp/ov-export/bin/python --exclude-newer 2026-12-24T00:00:00Z \
  'torch @ https://download-r2.pytorch.org/whl/cpu/torch-2.14.1%2Bcpu-cp315-cp315-manylinux_2_28_x86_64.whl#sha256=94edee897fbd15a73f91aa38e22e2d2b7b60ac3acf6e8afc6b8dad89229c810c' \
  'torchvision @ https://download-r2.pytorch.org/whl/cpu/torchvision-0.29.1%2Bcpu-cp315-cp315-manylinux_2_28_x86_64.whl#sha256=48d50755767f08230ada71213decd6502ec59ebc9c9f67098bc2f81036f24b74' \
  optimum-intel==2.4.1 optimum==2.3.1 transformers==4.57.6 nncf==3.5.0 \
  openvino==2026.5.1 openvino-tokenizers==2026.5.1.0
uvx --from huggingface_hub hf download efwkjn/whisper-ja-760M \
  --revision 00daeaf3b79a85c5c52474147cc80b4370deae7f --local-dir /tmp/whisper-ja-760M
env -u PYTHONPATH -u LD_LIBRARY_PATH \
  /tmp/ov-export/bin/optimum-cli export openvino --model /tmp/whisper-ja-760M \
  --task automatic-speech-recognition-with-past --weight-format int8 \
  models/openvino/whisper-ja-760m-int8-ov
rm -rf /tmp/ov-export /tmp/whisper-ja-760M
```

English decoding needs the large-v3-turbo model too. Download it only if you use
`--two-way` or `--source-lang en`. The revision in the command is pinned.

```sh
uvx --from huggingface_hub hf download \
  OpenVINO/whisper-large-v3-turbo-int8-ov \
  --revision b568445dd5dc8c695bde596f8acbb4694fd6ba64 \
  --local-dir models/openvino/whisper-large-v3-turbo-int8-ov
sha256sum --check --strict <<'EOF'
60713d4ed3a8ac8ee020e11c4737ec276d14cabc6a082537bddf2c00ba6ce070  models/openvino/whisper-large-v3-turbo-int8-ov/openvino_encoder_model.xml
0590a8f35f96d57801c55990028d917821ac721026e34b7f3f59d7561fc908e6  models/openvino/whisper-large-v3-turbo-int8-ov/openvino_encoder_model.bin
aeb09fafbf1c0cbf84baf30f46763436005822faf3b365359b8de0aa04f03047  models/openvino/whisper-large-v3-turbo-int8-ov/openvino_decoder_model.xml
c064991cbafc4381567d29972b7013dc24026de9c326d03eb1e6e4fc44aa959f  models/openvino/whisper-large-v3-turbo-int8-ov/openvino_decoder_model.bin
cba304e7bad54773b9d2cbccfbc8501117ecf2e3c0f4f5331742a0a3c9feed93  models/openvino/whisper-large-v3-turbo-int8-ov/openvino_tokenizer.xml
adfa3d9a2920d0f314121270a960ab331ec0f05838544bb8ecaaa422282a6fd4  models/openvino/whisper-large-v3-turbo-int8-ov/openvino_tokenizer.bin
6e106a14f14b0771b46b7948a99b1d819ff93b2455b7da8f47761ab9dba9dc56  models/openvino/whisper-large-v3-turbo-int8-ov/openvino_detokenizer.xml
f2b3c47825a1089525ff65c0c8e49271e1dee69a401a04fc827ac2de5b7766e4  models/openvino/whisper-large-v3-turbo-int8-ov/openvino_detokenizer.bin
EOF
```

The larger model of `--level medium` is optional. Download it only if you use
that level. It adds about 2.3 GB. It is
[Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0),
under the Apache 2.0 license, which Malbit-M converted to the OpenVINO IR format:
an INT8 encoder and an FP16 decoder. The revision in the command is pinned.

```sh
uvx --from huggingface_hub hf download \
  Malbit-M/Cohere-Transcribe-2-OpenVINO \
  --revision d51d444bd234afe9e396ddeb44854e8be7512d2e \
  --include "int8/openvino_encoder*" --include "int8/openvino_decoder*" \
  --include int8/tokenizer.json --local-dir models/openvino/cohere-download
mv models/openvino/cohere-download/int8 models/openvino/cohere-transcribe-2-int8-ov
rm -r models/openvino/cohere-download
sha256sum --check --strict <<'EOF'
1af46d90fa81a8dbd407615a1dea021fa200811b0c698a3a9e0c7098c82f7047  models/openvino/cohere-transcribe-2-int8-ov/openvino_encoder_model.xml
b86f0b2ba01ec665e850ba8727f49bb9a657ddba27b9c291573274cbe5115275  models/openvino/cohere-transcribe-2-int8-ov/openvino_encoder_model.bin
b6ca8fd31249766dc8dc94834c490798ab4359404fafcdc8e25152cd3cac9380  models/openvino/cohere-transcribe-2-int8-ov/openvino_decoder_model.xml
4ae904237f904871a1d5d7d68c24c00731cab4cc1a8ea559439ac0606fb30b9e  models/openvino/cohere-transcribe-2-int8-ov/openvino_decoder_model.bin
e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5  models/openvino/cohere-transcribe-2-int8-ov/tokenizer.json
EOF
```

The sherpa fallback engines are optional. Download one only if you use
`--engine k2v2` or `--engine parakeet`.

```sh
cd models
base=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
curl --fail -L $base/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01.tar.bz2 | tar xj
curl --fail -L $base/sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8.tar.bz2 | tar xj
cd ..
```

Verify the engine that you downloaded. For k2v2:

```sh
sha256sum --check --strict <<'EOF'
2c7bd08a8a99f9ddd0d9e458456577b1f6279214e51426f114f9eced44c54e1d  models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/encoder-epoch-99-avg-1.int8.onnx
58b18211ae06265466bfa17172dab574df94f76c8bcb61a3640c28ba860e4124  models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/decoder-epoch-99-avg-1.onnx
d38a81d1191c9ed6de6a1719503692e07e3e973e2364adde0abae5eaaded1174  models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/joiner-epoch-99-avg-1.onnx
2c3ac659818a48a0c04010e0593bbc4d7c8a24a054340b01131499c05fd52def  models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt
EOF
```

For parakeet:

```sh
sha256sum --check --strict <<'EOF'
3addd00ef5bd1742078389e540b77394e4a508bdf2f4c9ad1b4a76d93e76598e  models/sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8/model.int8.onnx
732f64c53909f2620c713f4106b487d92e6f54a6915b3cd3d1dbd32f9f4f392a  models/sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8/tokens.txt
EOF
```

The language detector is optional. Download it only if you use `--two-way`. It
adds about 87 MB. The revision in the URL is pinned. Always verify the files
after the download.

```sh
mkdir -p models/lid/d2-ecapa
base=https://huggingface.co/crash-sv/scribe-ecapa-voxlingua107/resolve/13a135951a7352386984030d35531563f3473aaa
for f in voxlingua107.onnx lang_map.json manifest.json; do
  curl --fail --location --retry 3 "$base/$f?download=true" -o "models/lid/d2-ecapa/$f"
done
sha256sum --check --strict <<'EOF'
e2c3c3da39b99e3f9196d15fceef6a65f702320038bbc08813a4f21280255ce8  models/lid/d2-ecapa/voxlingua107.onnx
d593825e7e8ce82c8b50c0810a371a3e69cd0293b52751ddf515f6ee2c592182  models/lid/d2-ecapa/lang_map.json
4ff4dff8bb48fe4b68b5f9551c5bb854154e44c5dd836b120a2aa7b2eecca54b  models/lid/d2-ecapa/manifest.json
EOF
```

The downloaded `manifest.json` gives MD5 sums for two of the three files. Use
the SHA-256 sums above instead. They cover all three files.

## Notes

`models/openvino/cache/` holds compiled OpenVINO models, in one folder per
device: `NPU/` and `GPU/`. live-stt creates them and fills them on the first
run of each model and device. An empty NPU folder costs about 100 seconds of
compile time per model on the next Whisper run on the NPU. A warm run takes
about 7 seconds. With `--asr-device GPU`, the Whisper models compile in seconds.
The first compile of the model of `--level medium` can take minutes. Nobody has
measured it yet. The cache grows to about 2 GB for the default model.

The `NPU/` folder is read-only on purpose. On the development machine, the host
and the dev container have different NPU compilers. A model that the host's
compiler builds transcribes some speech differently, and an earlier host
compiler built models that failed every decode. OpenVINO gives the compiled
models of both compilers the same file names. While the folder is read-only, no
run of live-stt or OpenVINO can replace or delete the tested compiled models.
Only root or your own `chmod` can change it. A fresh checkout starts without this
protection, because live-stt creates the folder writable. If the
folder holds no model for the installed OpenVINO, live-stt compiles one in
memory at every start and saves nothing. If a saved model no longer fits the
installed OpenVINO or NPU driver, the start can fail with
`cannot remove: Permission denied`.

To update the compiled NPU models:

1. Run `chmod u+w models/openvino/cache/NPU`.
2. In the dev container, which has the tested NPU compiler, compile both models
   into an empty folder, check that both decode, and move the new files into
   `models/openvino/cache/NPU`. An agent session does this step. Do not compile
   them on the host, and do not reuse the old files: a cached model loads
   without being compiled again.
3. Run `chmod -R a-w models/openvino/cache/NPU`.

The `GPU/` folder stays writable. A graphics driver update makes its compiled
models stale, and live-stt then compiles them again at the next start. It is safe
to delete.

Both Whisper models are INT8 weight-compressed to the OpenVINO IR format. The
Japanese model comes from `efwkjn/whisper-ja-760M`, which declares no license.
Its owner accepted it for this personal, local-only tool. The English model is MIT
licensed, from `openai/whisper-large-v3-turbo`. The sherpa model layouts need
`sherpa-onnx` and `sherpa-onnx-core` 1.13.4 or later. That floor is the
compatibility bound; `uv.lock` pins the exact qualified runtime.

The language detector is an ECAPA VoxLingua107 model. It is Apache-2.0 licensed,
from `crash-sv/scribe-ecapa-voxlingua107`. It reads raw audio, runs on the CPU
with ONNX Runtime, and shares nothing with the Whisper model.

Engine selection rationale is in `.claude/rules/asr-pipeline.md`. D-016 covers
the Whisper default and its device. D-010 covers the choice between the two
sherpa engines.
