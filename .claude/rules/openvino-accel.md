---
paths:
  - "live_stt.py"
  - "replay.py"
  - "tests/eval_*.py"
  - "tests/build_*.py"
  - "tests/gen_replay_goldens.py"
  - "tests/test_replay.py"
  - "tests/test_session_environment.py"
  - ".envrc"
  - "models/README.md"
---

# OpenVINO accelerator path

Device-selection law (exact names, static shapes, `EXECUTION_DEVICES` readback) is machine-scoped in
the user-level OpenVINO doc. This file carries what is specific to this repo and this container.

## The whisper prelude — both halves, every time, in this order

```sh
source <intel-accel>/env.sh  # NPU driver farm; <intel-accel> = farm dir, named in the user-level OpenVINO doc
source .envrc                # from the repo root: PYTHONPATH + LD_LIBRARY_PATH
```

- **Without `env.sh` the NPU aborts**: `Cannot load library ".../libopenvino_intel_npu_compiler_loader.so"`.
  The PyPI wheel does not carry the NPU compiler loader; the farm does.
- **The `PYTHONPATH` half has two sources, either alone a pin bypass**: the host login profile
  sources the host GenAI tarball's `setupvars.sh`, and `env.sh` itself prepends
  `openvino_genai_container/python`. The container tree ships `py_openvino_genai` for CPython
  3.10-3.13 and none for 3.14 → `ModuleNotFoundError: No module named
  'openvino_genai.py_openvino_genai'`. **The host tree (2026.5.1) ships cp311-cp315 → silent**:
  `.venv-host`'s python under the login env imports `openvino` + `openvino_genai` 2026.5.1 whole
  from the tarball (`_pyopenvino.cpython-314`, `libopenvino.so.2026.5.1`), no error; with
  `PYTHONPATH` + `LD_LIBRARY_PATH` unset, the venv's 2026.4.1.
- **Container tree: `import openvino` still succeeds and is the trap.** OpenVINO extends
  `__path__`, so its `__init__` comes from the shadowing tree while `_pyopenvino` resolves to the
  venv's cp314 build; `openvino_genai` extends nothing and dies on its relative import. A stray entry can also surface as
  a confusing `AxisSet` ImportError rather than a missing module.
- **The `LD_LIBRARY_PATH` half: a tarball at the wheel's own version swaps in its genai build.**
  `py_openvino_genai` finds `libopenvino_genai.so.<ver>` through `RUNPATH`, which `LD_LIBRARY_PATH`
  outranks, and both tarballs put their runtime dirs there (host profile, `env.sh`). Sonames carry
  the patch version, so the swap needs an exact match — 2026.4.1 wheels against the 2026.4.1
  container tarball map its 8.4 MB genai + 3.8 MB tokenizers builds
  beside the wheel's core, where the wheel ships 13.3 MB + 4.2 MB manylinux builds; a patch apart,
  nothing swaps (today's 2026.4.1 wheels beside the host's 2026.5.1 tarball). 2026.5.1 wheels there
  do swap: `LD_LIBRARY_PATH` alone maps the tarball's `libopenvino_genai.so.2026.5.1.0` +
  `libopenvino_gguf_frontend.so` → the trap goes live on the host with the wheel move. `.envrc` drops
  every entry holding `libopenvino.so*` or `libtbb.so*` and keeps the farm. Proof =
  `/proc/self/maps` after an NPU decode: every `libopenvino.so*`, `libopenvino_genai.so*`,
  `libopenvino_tokenizers.so` + `libtbb*` path sits under the venv, the NPU compiler loader under
  the farm's pin, correctly outside it.
- direnv applies `.envrc` in hooked interactive shells ALONE: the host's interactive zsh hooks it
  (the current `.envrc` allowed there → a host `uv run live-stt` picks `.venv-host` unprefixed),
  while agent Bash and plain bash hook none → **the live CLI cleans its own session**:
  `_session_env` hands the supervised child the environment minus every `PYTHONPATH` entry
  holding an `openvino/` package and every
  `LD_LIBRARY_PATH` entry holding `libopenvino.so*`/`libtbb.so*` — the `.envrc` rule, with the
  farm kept. A container `source env.sh` + `uv run live-stt` therefore reaches the NPU on the
  wheel's genai, and a host `uv run live-stt` needs nothing. It strips entries rather than the
  whole `PYTHONPATH`, because `tests/test_audio_startup.py` reaches the child through that seam.
  Everything outside the supervisor — `replay.py`, evaluators, pytest, agent Bash — still takes
  both prelude halves: `source .envrc` after `env.sh`, from the repo root, whose `$PWD` case also
  picks the venv. `gate.py` clears `PYTHONPATH` itself and runs no whisper step, so the gate needs
  no farm.
- **An `.envrc` edit costs a host `direnv allow`**: the allow-hash covers its bytes, and a blocked
  `.envrc` exports no `UV_PROJECT_ENVIRONMENT`, so a host `uv run` falls back to `.venv` and
  rebuilds it with host paths (`toolchain.md`) → every `.envrc` edit ships with the host's
  `direnv allow`: `flatpak-spawn --host` reaches it (direnv = linuxbrew's), proof =
  `direnv exec <host repo> printenv UV_PROJECT_ENVIRONMENT` → `.venv-host`. The container hooks
  no direnv.

`tests/test_session_environment.py` sources the tracked prelude in clean Bash over fixture paths:
both layer spellings, versioned/unversioned core + TBB, retained farm + unrelated dirs, empty paths,
and shell-wide versus child-selective `PYTHONPATH` removal. LD results must equal `_session_env` AND
the fixture's expected survivors, so two identically-broken filters cannot pass. Shipped plants
break each shell filter, swap its venv or retain `PYTHONPATH`; each reddens, clean twins pass. The
core-glob plant leaves the existing child-only lock green; the shell lock fails. No driver, native
library, accelerator prelude or model loads inside this check.

## Trees, layers, hardware

- Core Ultra 7 268V: Arc 140V iGPU (`8086:64a0`, `xe`, `/dev/dri/renderD128`) + AI Boost NPU 4
  (`8086:643e`, `intel_vpu`, `/dev/accel/accel0`).
- Two GenAI trees exist and only one loads in the container (paths → the user-level OpenVINO
  doc): the HOST build `openvino_genai` needs `GLIBC_2.43` against the container's 2.41;
  `openvino_genai_container` is what `env.sh` selects. Never confuse the unusable tarball with the
  deployment path.
- **The deployment path is the PyPI wheels.** `openvino` / `openvino-genai` publish cp314
  manylinux_2_28 wheels, so the project's own py3.14 `.venv` enumerates `['CPU','GPU','NPU']` and
  compiles + infers on each. Only `LD_LIBRARY_PATH` / `OCL_ICD_VENDORS` / `ZE_ENABLE_ALT_DRIVERS`
  matter, and all three are container shims (host exception: `OCL_ICD_VENDORS`, `## Host OpenCL
  loader` below): the host carries `libze_loader.so.1`,
  `libze_intel_npu.so.1`, `libze_intel_gpu.so.1` and `libOpenCL.so.1` system-wide with glibc 2.43, so
  **on the host OpenVINO is an ordinary `pyproject.toml` dependency installed by plain `uv sync`** —
  no farm, no `env.sh`, no second environment; `.envrc` keeps the host tarball off its library path.
- `intel-accel/` is a reversible container-only symlink farm over the host Intel drivers, with a
  pinned Ubuntu IGC that avoids the host IGC's newer-glibc requirement and a pinned NPU compiler
  pair. Its targets on the container's host mount dangle harmlessly on the host and stay outside
  project repos. After a host Intel-driver update, rebuild with the farm's `make_farm.py`
  (the user-level OpenVINO doc), then rerun the self-test AND the whisper golden on an empty cache
  (`## Model cache`).
- **The NPU compiler pair = the qualified pin, never presumed from the newest release.** UMD >=1.38
  dlopens `libopenvino_intel_npu_compiler_loader.so` from its own dir, and that loader loads the
  compiler beside it. The pin = driver 1.38's `intel-driver-compiler-npu` .deb pair (rev
  `d8047fb`, glibc 2.38, loads on both layers): cold whisper decodes pass, both models, with UMD
  1.38.0 under 2026.4.0 + 2026.4.1 wheels and UMD 1.39.1 under 2026.4.1 + 2026.5.0 + 2026.5.1
  wheels. **The host's own pair passes too**: `/usr/lib64`, placed with the 2026.5.1 tarball,
  build `2026.5.0-1-88f8c6bf7c4`, UMD 1.39.1, 2026.4.1 + 2026.5.1 wheels. **Failing pairs** — each compiles (~100 s) a whisper
  decoder whose first decode fails, `zeFenceHostSynchronize` (760M) /
  `zeCommandQueueExecuteCommandLists` (turbo) `ZE_RESULT_ERROR_UNKNOWN`, while the self-test's
  trivial model passes: the 2026.4.1 archives' bundled 2026.5.0 compiler (`a4b1ef7632b`; UMD
  1.38, 2026.4.0 + 2026.4.1 wheels, container), NPU driver 1.39.1's OWN .deb pair
  (`npu_ud_2026_44_rc1`, `2026.5.0-23302-88f8c6bf7c4`; UMD 1.39.1, 2026.5.0 wheels, container)
  and the 2026.5.0 host tarball's pair (UMD 1.39.1, 2026.4.1 + 2026.5.0
  wheels, host). Rev `88f8c6bf7c4` sits on both sides → a version or rev string decides nothing, a
  cold whisper decode does. `make_farm.py` links `intel-accel/npu-compiler/` ahead of every
  other copy and warns once the host UMD leaves its `UMD_VERSION` list → a driver update re-pins
  only to a pair that passes a cold whisper decode.
- **`/usr/lib64` is the user's** (user ruling 12-01: the user hand-places OpenVINO files, other
  projects use that install; no override, no system change) → the host's compiler changes with each
  such install, and the host runs on the container-compiled blobs of the read-only `cache/NPU`
  (`## Model cache`). **A passing pair still transcribes differently**: whisper compiled by the
  host's pair vs the pin, 2026.5.1 wheels, NPU: paired per-call −0.008 / −0.013 / −0.021 s at
  5 / 12 / 25 s (6 of 6 rotations), 760M FLEURS-ja 0.0469 → 0.0479 (9 of 300 hypotheses moved),
  retention hypothesis moved at equal CER 0.0532, turbo FLEURS-ja 0.0499 → 0.0495, en 0.0255 →
  0.0257, `envac` 0.0874 → 0.0884; the pin's blobs decode every NPU hypothesis byte-identically
  across 2026.4.1 → 2026.5.1 → shared blobs come from the pin.

## Placement + benchmarking

- `openvino_genai.WhisperPipeline` wraps its compiled model without exposing it, so there is no
  `EXECUTION_DEVICES` to query: placement is an **exact-target inference** — `requested_device="NPU"`
  plus a successful decode — and `check_device` admits exact names alone, since a virtual spelling
  would relocate silently. That refusal is explicit: `get_property("AUTO", "FULL_DEVICE_NAME")`
  answers `'AUTO'`, so a probe alone would certify it. `ASR_DEVICE` is therefore a bare name.
- **Never infer acceleration from a requested provider.** sherpa-onnx 1.13.2 and 1.13.4 do not expose
  Intel/OpenVINO at all, and `provider="openvino"` logs unsupported then silently falls back to CPU.
  Record the ACTUAL execution device in every accelerator benchmark.
- Decode cost varies ~20 % run to run on identical inputs; treat any single trace as one sample and
  carry a scale ladder as the margin around it.
- Energy is unmeasurable here: RAPL `energy_uj` is mode 400 `nobody:nogroup` in this container and
  unreadable even under sudo → NPU-vs-GPU perf/W is a host measurement.

## Wheel version

**Wheels capped `<2026.5` (user ruling 12-01, `pyproject.toml`). 2026.5.1 passes every cell that
lifts the cap; the move waits on the `cache/NPU` refresh, the user's command** (`.agent/deferred.md`
→ *OpenVINO past 2026.4 re-qualified*): 2026.5.1 names every NPU blob anew → moved first, each start
would compile ~100 s per model in memory. 2026.4.1 → 2026.5.1, the pin, private caches:

- Cold, both layers, NPU + GPU: 760M `long` golden matches, turbo decodes English; 0 `[ERROR]` lines
  (2026.5.0 printed 8 on STDOUT per NPU compile, decoding unaffected).
- NPU accuracy: 0 of 600 FLEURS hypotheses moved over both models, retention 0.0532 byte-identical,
  `envac` 0.0874 at equal S/D/I.
- NPU speed: paired per-call 760M (6 ABBA rotations × 12 calls, retention prefixes) −0.011 s [−0.023,
  +0.022] / −0.063 [−0.073, −0.019] / −0.116 [−0.147, −0.065] at 5 / 12 / 25 s, 6 of 6 rotations
  faster at 12 + 25 s; turbo `envac` update p50 0.472 → 0.431, max 1.196 → 0.681 s.
- GPU: 760M FLEURS-ja 0.0471 → 0.0470, retention 0.0523 → 0.0532; turbo FLEURS-en 0.0247 → 0.0242,
  `envac` 0.0882 → 0.0895, update p50 0.253 → 0.240 s.

**2026.5.0 stays out**: equal accuracy, slower on the NPU: the same paired A/B +0.019 / +0.061 /
+0.127 s, turbo `envac` update p50 0.461 → 0.608 s, turbo ~3× per decoded token.

## Model cache`).
- **The NPU compiler pair = the qualified pin, never presumed from the newest release.** UMD >=1.38
  dlopens `libopenvino_intel_npu_compiler_loader.so` from its own dir, and that loader loads the
  compiler beside it. The pin = driver 1.38's `intel-driver-compiler-npu` .deb pair (rev
  `d8047fb`, glibc 2.38, loads on both layers): cold whisper decodes pass, both models, with UMD
  1.38.0 under 2026.4.0 + 2026.4.1 wheels and UMD 1.39.1 under 2026.4.1 + 2026.5.0 + 2026.5.1
  wheels. **The host's own pair passes too**: `/usr/lib64`, placed with the 2026.5.1 tarball,
  build `2026.5.0-1-88f8c6bf7c4`, UMD 1.39.1, 2026.4.1 + 2026.5.1 wheels. **Failing pairs** — each compiles (~100 s) a whisper
  decoder whose first decode fails, `zeFenceHostSynchronize` (760M) /
  `zeCommandQueueExecuteCommandLists` (turbo) `ZE_RESULT_ERROR_UNKNOWN`, while the self-test's
  trivial model passes: the 2026.4.1 archives' bundled 2026.5.0 compiler (`a4b1ef7632b`; UMD
  1.38, 2026.4.0 + 2026.4.1 wheels, container), NPU driver 1.39.1's OWN .deb pair
  (`npu_ud_2026_44_rc1`, `2026.5.0-23302-88f8c6bf7c4`; UMD 1.39.1, 2026.5.0 wheels, container)
  and the 2026.5.0 host tarball's pair (UMD 1.39.1, 2026.4.1 + 2026.5.0
  wheels, host). Rev `88f8c6bf7c4` sits on both sides → a version or rev string decides nothing, a
  cold whisper decode does. `make_farm.py` links `intel-accel/npu-compiler/` ahead of every
  other copy and warns once the host UMD leaves its `UMD_VERSION` list → a driver update re-pins
  only to a pair that passes a cold whisper decode.
- **`/usr/lib64` is the user's** (user ruling 12-01: the user hand-places OpenVINO files, other
  projects use that install; no override, no system change) → the host's compiler changes with each
  such install, and the host runs on the container-compiled blobs of the read-only `cache/NPU`
  (`## Model cache`). **A passing pair still transcribes differently**: whisper compiled by the
  host's pair vs the pin, 2026.5.1 wheels, NPU: paired per-call −0.008 / −0.013 / −0.021 s at
  5 / 12 / 25 s (6 of 6 rotations), 760M FLEURS-ja 0.0469 → 0.0479 (9 of 300 hypotheses moved),
  retention hypothesis moved at equal CER 0.0532, turbo FLEURS-ja 0.0499 → 0.0495, en 0.0255 →
  0.0257, `envac` 0.0874 → 0.0884; the pin's blobs decode every NPU hypothesis byte-identically
  across 2026.4.1 → 2026.5.1 → shared blobs come from the pin.

## Placement + benchmarking

- `openvino_genai.WhisperPipeline` wraps its compiled model without exposing it, so there is no
  `EXECUTION_DEVICES` to query: placement is an **exact-target inference** — `requested_device="NPU"`
  plus a successful decode — and `check_device` admits exact names alone, since a virtual spelling
  would relocate silently. That refusal is explicit: `get_property("AUTO", "FULL_DEVICE_NAME")`
  answers `'AUTO'`, so a probe alone would certify it. `ASR_DEVICE` is therefore a bare name.
- **Never infer acceleration from a requested provider.** sherpa-onnx 1.13.2 and 1.13.4 do not expose
  Intel/OpenVINO at all, and `provider="openvino"` logs unsupported then silently falls back to CPU.
  Record the ACTUAL execution device in every accelerator benchmark.
- Decode cost varies ~20 % run to run on identical inputs; treat any single trace as one sample and
  carry a scale ladder as the margin around it.
- Energy is unmeasurable here: RAPL `energy_uj` is mode 400 `nobody:nogroup` in this container and
  unreadable even under sudo → NPU-vs-GPU perf/W is a host measurement.

## Wheel version

**Wheels capped `<2026.5` (user ruling 12-01, `pyproject.toml`).** 2026.5.0 qualifies — cold `long`
golden + 3 FLEURS-en turbo decodes on NPU + GPU, both layers, with the pin — yet decodes slower on
the NPU at equal accuracy (`tests/eval_asr_screen.py`, private warm caches, one session; per-call = 6 paired rotations in
ABBA order): live-path
update p50 Japanese 0.507 → 0.565 s (retention VAC), English 0.461 → 0.608 s and max 0.615 → 1.149 s
(`envac`, 150 clips); decode per token (perf_metrics, 2 processes per arm) 760M ~3.0-3.8 → 4.0-4.3
ms, turbo ~3.7-4.7 → 13.4-14.3 ms, encoder flat; paired per-call 760M (6 ABBA rotations, retention
prefixes) +0.019 / +0.061 / +0.127 s at 5 / 12 / 25 s, 0 of 6 rotations faster at 12 + 25 s. GPU
760M paired per-call 3-4 % faster. Accuracy: NPU retention + `long` golden byte-identical, 760M FLEURS 0 of 150 JA and
1 of 150 EN hypotheses moved, `envac` 0.0874 → 0.0877; GPU retention 0.0523 → 0.0532, `envac`
0.0882 → 0.0895. Its cold NPU compile prints 8 `[ERROR] … function-outliner-vertical-fusion …`
lines on STDOUT (2026.4.1: none), decoding unaffected. Lifting the cap = `.agent/deferred.md` →
*OpenVINO past 2026.4 re-qualified*.

## Model cache

`models/openvino/cache` = `OPENVINO_CACHE_DIR`, one subdir per device (`WhisperEngine` passes
`<cache>/<device>`). **`cache/NPU` is read-only — dir 555, blobs 444/440 — and only the user's
explicit command opens it (user ruling 12-01).** Scope: no unprivileged process can write, replace
or delete there, and OpenVINO + live-stt never change modes; root, the owner's `chmod` or a rename
of `NPU/` inside the writable `cache/` can, and `WhisperEngine` mkdirs a missing `cache/NPU`
writable → the protection = this machine's provisioned dir, not a fresh checkout's. The cache
key ignores the compiler: every pair wrote the same blob names per wheel version, the decoders
differing in bytes → one host cold compile would replace the pin's blob under its own name, for both
layers: by one that transcribes differently with the host's present pair (above), by one that fails
its first decode with the pair before it. Contents = 760M + turbo for 2026.4.1, compiled by the pin (encoders
`12958991…`, `14247010…`; decoders `28554764…`, `51792350…`); the host imports them at the same
wheel version (both models decode there). **Refresh** = the user runs `chmod u+w
models/openvino/cache/NPU`; an agent compiles both models in the CONTAINER (farm pin) into an EMPTY
private cache — a warm same-key blob imports and never recompiles — verifies the `long` golden +
an `<|en|>` turbo decode there, moves those blobs into `cache/NPU` over the stale ones, then
`chmod -R a-w` it. Agents change its mode on that command alone.

- **Read-only behaviour, measured (2026.4.1):** a warm load imports and decodes, writing nothing;
  an empty dir compiles in memory (NPU 760M ~100 s, GPU both models in seconds), decodes and writes
  nothing. A STALE
  blob raises at load, because OpenVINO deletes before recompiling: `filesystem error: cannot
  remove: Permission denied [<blob>]` — measured on the host's GPU blobs after its graphics-driver
  update; NPU = the same core path, unmeasured.
- **`cache/GPU` stays writable**: host graphics-driver updates stale its blobs (the host rebuilt 3
  after one) and both layers' GPU compilers work. Some blob names collide across layers with
  different bytes (farm IGC vs host IGC: `56065207…`, `68779320…`) → alternating layers rebuild
  each other's GPU blobs: 1 per model, 2-5 s, both ways, decoding right (2026.5.1).
- **A cache hit hides the compiler.** A warm run imports blobs and never compiles, so a compiler,
  driver or wheel change qualifies on an EMPTY cache — a private dir through
  `live_stt.OPENVINO_CACHE_DIR`, never the shared one. Cold compile ~100-110 s per model on the
  NPU, warm load + decode ~6 s.
- **A wheel move either keeps a blob's name or renames it**: 2026.4.0 → 2026.4.1 kept the names and
  rejected + deleted the old decoder blobs on load (under the read-only `cache/NPU` that path
  raises `cannot remove`); 2026.5.0 + 2026.5.1 name every NPU blob anew, a plain miss that compiles
  in memory at every start until a refresh.

## Host OpenCL loader

- **Exit 139 usually means SIGSEGV (128 + 11), a native crash: Python prints no traceback, and
  buffered output can die with it.** Confirm the signal and read the stack in the host coredump from
  the container: `journalctl -D <host mount>/var/log/journal -o cat --since …`
  (`ptrace_scope`=1 rules out py-spy on host processes).
- The host ocl-icd loader crashes in `clGetPlatformIDs` (`readdir64`) on this host's layout — an ICD
  under `/usr/share/OpenCL/vendors`, no `/etc/OpenCL/vendors` — whenever a process starts the GPU
  plugin, and `Core().available_devices` starts every plugin. **`check_device` therefore asks the
  requested device alone** (`get_property(device, "FULL_DEVICE_NAME")`) and never enumerates, the
  failure path included, so the NPU default's preflight never starts the GPU plugin. Proof,
  container, the host loader preloaded under that layout with `OCL_ICD_VENDORS` unset: a bare
  `clGetPlatformIDs` exits 139 (positive control), and the whisper golden dumps core on the
  enumerating code and runs + passes on the probing one — under that layout `WhisperPipeline` on
  `NPU` does not re-enter the crashing OpenCL path, nothing broader. Startup
  cost is unmoved: 6 interleaved pairs, `check_device` paired median −14 ms, process start →
  `load_recognizer` returned −7 ms (3 of 6 faster).
- `--asr-device GPU` still starts that loader on the host by design → it needs
  `OCL_ICD_VENDORS=/usr/share/OpenCL/vendors`, proven over one full live session (set by hand).
  **`check_device` now sets it itself** (`name_opencl_vendors`, before the GPU probe): unset variable +
  no `/etc/OpenCL/vendors` + a `/usr/share/OpenCL/vendors` dir → name the latter; an explicit value
  (the container farm's) wins. In-process is early enough — ocl-icd reads it at its first call:
  container, host loader preloaded, variable unset → `GPU` unavailable; set in-process before the
  probe → `check_device` passes. Every GPU entry point probes first (CLI, `replay.py`, the trace and
  golden builders, `test_replay`'s readiness check), so a host pytest run no longer starts the
  crashing loader through the GPU golden. The host session itself is unverified (L-004,
  `live-smoke.md` item 10). An empty `/etc/OpenCL/vendors` avoids the crash in the container repro;
  its effect on the host GPU platform is untested.
