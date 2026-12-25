# live-stt — spec

## Intent

Personal real-time Japanese→English live captioner, one user, one machine. Japanese appears while I
speak (partials on the meter status line); one settled piece of speech = one numbered `SRC n:` line =
one translation turn, `TGT n:` ~1 s later; a long utterance publishes piece by piece as its segments
settle; every run saves a transcript.

- **Three levels of hearing and translation, chosen per run.** **Local**, the default. **Medium** = a
  larger, more accurate recogniser on this machine's GPU, with the translation model Local uses.
  **Best** = the most accurate transcription and the best translation model, at high cost, for when I
  really need this tool performing the best it possibly can.
- Local hearing stays fully local, no API keys, no cloud fallback ever: silero VAD → VAC controller
  → whisper int8 on the Intel NPU via OpenVINO — whisper-ja-760M for Japanese, large-v3-turbo for
  English. The NPU setup stays the default and the multitasking mode; `--asr-device GPU` switches to
  the most powerful, performant and accurate setup this machine supports, for sessions where
  live-stt has the machine to itself and may use nearly all of its memory.
- Translation rides my ChatGPT/Codex subscription through a persistent `codex app-server` (zero
  marginal cost). Absent or failing codex degrades to JA-only — a hard requirement.
- The CLI's UX is settled and approved. Remaining work = make the shipped path as robust and as
  performant as possible.
- Bar = performance + correctness for one known user on one known machine. Skip robustness and
  flexibility aimed at unpredictable users or use-cases.
- **Expanding to two-way**: translate Japanese→English AND English→Japanese, direction chosen per
  utterance. It arrives incrementally and **the shipped one-way tool stays usable the whole time** —
  I need live-stt working while that feature is built. `--source-lang en` is today's transcribe-only
  half of it.

## Artifacts

Container work carries `UV_PROJECT_ENVIRONMENT=.venv` (`toolchain.md`).

- `live_stt.py` — the app; the constants at its top are the whole config surface.
  `uv run live-stt` · `uv run live-stt --list-devices` · `--engine k2v2|parakeet` ·
  `--asr-device NPU|GPU` · `--playback` · `--save-audio` · `--save-log`. Smoke, no mic:
  `--list-devices` → rc 0 + the device table; `--two-way --source-lang en` → rc 2,
  `live-stt: error: --two-way cannot be used with --source-lang`; `python -c "import live_stt"` →
  rc 0. Mic + terminal paths → `live-smoke.md` (L-004).
- `streaming.py` — model-independent growing-audio buffer + LocalAgreement-2 policy; injected
  decoder.
- `cohere_asr.py` — `--level medium`'s recogniser: 16 kHz samples + a language → text on OpenVINO.
- `gate.py` — THE gate, 8 blocking steps, hermetic. `uv run --no-sync python gate.py` (`--only NAME`,
  `-v`). Green = 8 pass, the pytest step skipping exactly the 2 whisper replay goldens (NPU + GPU
  mode), which need the accel prelude. Each step run appends a row to the gitignored
  `gate-ledger.tsv`; `--classify product|gate|flake|planted` labels its reds (`toolchain.md`).
- `.agent/spec-lint` — this file's shape check, a template copy that a refresh replaces whole; the
  gate's `spec-lint` step runs it.
- `replay.py` — WAV/Opus → real `worker` replay, the "did the output change" harness (D-014).
  `uv run python replay.py WAV [--engine E] [--asr-device D] [--json]`; goldens in
  `tests/replay_goldens.json`. Smoke = the two whisper replay goldens under the accel prelude (the
  gate's pytest step); a fresh clone holds no WAV to replay.
- `cer.py` — shared `normalize`/`alignment`/`align` scoring primitive, pure stdlib.
- `session_report.py` — what a live session did, re-derived from `transcripts/*.txt` + the stderr
  log (`--save-log` → `transcripts/<start>.log`, or `2> stt.log`; both keep the status line, and a
  bare run reads `transcripts/*.log` + `stt.log`); no hardware, weights or network,
  and it imports the shipped screen rather than restating it. Answers include drop attribution, one
  row per `backlog peak:` drop increase. `uv run python session_report.py [--log F] [--json]
  [--source-lang L | --two-way]`. Smoke: a bare run → rc 0, `N sessions, … captions` over the
  saved transcripts.
- `tests/` — fast locks (`uv run pytest -q`) + eighteen on-demand evaluators, inventory and per-file
  contract in `evidence-artifacts.md`: `eval_cer.py`, `eval_long_form.py`, `eval_backpressure.py`,
  `eval_retention.py`, `eval_asr_screen.py` (the GPU-mode recogniser screen),
  `eval_playback_silence.py` (playback's digital-silence arms), `eval_translate_repeat.py`,
  `eval_translator_ab.py` (the translation leg's model × effort latency screen),
  `eval_thread_isolation.py` (what a translator thread can reach), `eval_levels.py` (`--level best|medium` over
  two real-time sessions: CER, latency, fallbacks),
  `eval_power_cut.py` (slow NPU decodes against the laptop's power cut) need weights, a corpus or the real translator; `eval_playback_routing.py` drives `--playback` against a private
  PipeWire graph (sudo + PipeWire tools, no audio hardware), `--e2e two-way --asr-device GPU
  --translate` included;
  `eval_latency.py`, `eval_two_way_settled.py`, `eval_term_census.py`, `eval_en_pairing.py` and
  `eval_lag.py` replay committed traces and run in under a second in a fresh clone;
  `eval_anchor_scenarios.py` scripts decode runs over committed caption text in ~7 s. Each runs as
  `uv run python tests/<name>.py`, `eval_long_form.py` adding `--with soundfile`; flags per script in
  `evidence-artifacts.md`.
- `tests/lag_sessions.json` + `tests/build_lag_trace.py` — the text-free reduction of the two live
  sessions the translation-lag claim rests on, and its regenerator. `transcripts/` is gitignored, so
  this is what keeps those numbers re-derivable once the recordings are gone.
  `uv run python tests/build_lag_trace.py [--check]`.
- `transcripts/<local-start-time>.txt` — gitignored, one file per run, saving ON by default.
- `README.md` — the user doc; it, `models/README.md` and the CLI strings in `live_stt.py` are the
  repo's human-facing set (`human-docs.md`).
- `.agent/archive/` — the closed record, read on demand: `milestones-m1-m14.md` (M1-M14),
  `polish-register.md`, `phase-history.md`, the closed review ledgers `review-*.md`, plus four
  evidence records.
- [Audio-hang post-mortem](postmortems/2026-09-11-audio-driver-hang.md) — SoundWire kernel Oops,
  Linux session containment, regression evidence, and the successful user-run live check.

## Decisions

Detail → `.claude/rules/`, which each `D-###` names.

- **D-009** Three levels, chosen per run (user ruling 12-24), all built (`--level`); Best + Medium each
  owe one run on the live machine (a queue row). **Local**, the default = hearing on this machine, no
  API key, for latency + reliability, never privacy: audio may leave the machine. **Medium** = Cohere
  Transcribe 2.0 on this laptop's GPU, whisper's partials staying on the NPU (user ruling 12-25: free,
  no account, no uplink), translation as at Local. **Best** = the most accurate measured recogniser + the best
  measured translator = `gpt-6.3-astra` for both, one turn from the audio (measured 12-25: the hearing
  decides the English; ChatGPT's and Google's live voice models are refused). Bounds (user
  rulings 12-24): `gpt-6.3-astra` is too costly below Best; a cheaper GPT model is welcome; no
  further subscription; API prices at Best alone; Gemini Carbon never (slow, not worth its cost);
  Google's terms bind → Antigravity never serves as a recogniser backend; a free Gemini API key
  hears public audio alone. Codex absent or failing → source-only degrade; Local never falls back to
  the cloud, and above it the local text stands behind every piece within 12 s. Shape + evidence →
  `levels.md`. **D-011** translation at Local +
  Medium = persistent `codex app-server`, `gpt-6.1-terra` at `low` (user ruling 11-05: JA→EN quality
  edge, speed unresolved; `translation-leg.md`).
- **D-016** Whisper int8 on OpenVINO **NPU** is the shipped recogniser — whisper-ja-760M for
  Japanese, large-v3-turbo for English (user ruling after the checkpoint re-open). The recogniser
  takes no term list and the channel is deleted: the NPU rejects `hotwords`, and on the GPU term
  biasing cost whisper-ja-760M accuracy (reading-level CER 0.0596 → 0.0791 with a user `--context`,
  `asr-pipeline.md`). Engine selection
  stays closed, and
  so are its two constructor properties: `NPU_TURBO` buys a paired −2.3 ms per update for a ~126 s cold recompile and
  `NPUW_LLM_GENERATE_HINT="BEST_PERF"` SIGSEGVs loading its own cached blob — both REFUSED, never
  re-derive (`asr-pipeline.md`). **D-010** sherpa k2v2/parakeet stay as the `--engine` CPU fallback
  (VAD-segment decode, no partials). Domain-term misrecognition (症例数 heard as 小レース) rides `--context`
  into the translator glossary alone (user ruling 10-07; the GPU measurement confirmed it).
- **GPU mode = `--asr-device GPU`** (user request + rulings 10-18/10-19; NPU stays default): the
  NPU's models — whisper-ja-760M, turbo for English — on the GPU, recogniser unbiased, cadence
  unchanged. The screen behind it found no larger model better on the live path — Japanese:
  whisper-ja-1.5B, large-v3, Qwen3-ASR-1.7B, Cohere Transcribe (wins short read clips, loses
  continuous speech; no timestamps), Haas-ja v1.0 + v1.5 (win every read clip, lose the narration;
  v1.0 loses the user's own meetings too), fp16 weights; English: large-v3 (whole-clip gain gone through
  the VAC path, 0.0900 vs turbo 0.0882) — and refused a 0.5 s
  cadence and term biasing on measured losses (`asr-pipeline.md` `## GPU mode`). What the GPU buys is
  speed at equal accuracy: decode 0.667 → 0.293 s p50, first glimpse 1.237 → 0.822 s, settled
  2.353 → 1.969 s (`tests/vac_decode_trace_gpu.json`). `check_device` names the host's OpenCL vendor
  dir before the GPU probe.
- **OpenVINO wheels stay inside one qualified minor**, now 2026.5 from 2026.5.1 on: a new minor
  decodes, scores and times on both devices first (2026.5.0 was slower on the NPU, user ruling 12-01)
  and lands with its compiled NPU models (`openvino-accel.md`). The host's own
  install stays for other projects; the project's wheels never load it (`.envrc`, `_session_env`).
- **The compiled NPU models are read-only** (user ruling 12-01): no live-stt or OpenVINO run can
  change `models/openvino/cache/NPU`; it changes only after the user's explicit `chmod`. A compile by
  the host's hand-placed NPU compiler lands under the same blob names and transcribes slightly
  differently (its predecessor's failed every decode), so both layers run on container-compiled
  blobs; `cache/GPU` stays writable, since graphics-driver updates stale its blobs
  (`openvino-accel.md`).
- **JA-tuned checkpoint** (user rulings): decided AFTER the
  boundary-artifact fix, re-measured under the fixed policy; `whisper-ja-760M` won every JA leg and
  is ADOPTED: it decodes Japanese and turbo stays resident for English (`--two-way`, `--source-lang
  en`); its undeclared licence is acceptable for this personal, local-only tool. NPU, one harness,
  fixed processor, turbo → 760M: FLEURS-ja 0.0499 → 0.0469, retention 0.0592 → 0.0532, long-form
  §01+§03 0.2486 → 0.2153, FLEURS-en 0.0255 → 0.0482, quiet per-update p90 0.761 s. kotoba-v2.0 eliminated
  on every arm (EN 0.9945, retention 0.2238); 1.5B by the first WIN leg (FLEURS-ja 0.0560 > 0.0499),
  its VAC/long-form/jfk arms deliberately not run (whole-clip decode p50 1.751 s vs turbo 0.776 s).
- **D-002** one file: `live_stt.py` + `streaming.py` + `cohere_asr.py` (one model's front end + decode
  loop). A further split needs a cohesive one-way subsystem boundary named out loud. **D-006** never re-densify `live_stt.py` for "LLM readability".
- **D-014** deterministic WAV replay is the regression harness. **D-015** `observe_en` learns an
  English rendering keyed on the JA string the recogniser produced.
- **D-007** pre-commit via `.githooks/` + `core.hooksPath`, not the `pre-commit` framework.
- **D-017** security scanning splits by hermeticity: ruff `S` (in `ruff-check`) + a `detect-secrets`
  `secrets` step run offline in the gate; `pip-audit` + a `gitleaks` history scan stay in the L-018
  recipe. Update automation = `.github/dependabot.yml` (`uv`, weekly, grouped), the only
  `.github/` file — CI stays REJECTED. The CI ruling, scan scoping + its coverage limit →
  `toolchain.md`. Room audio is the untrusted input: every translator thread is isolated (no tool,
  no MCP server or AGENTS.md of the user's codex config), a codex that does not confirm it gets no
  caption, and a turn starting any tool item fails (`translation-leg.md`); no C0/DEL/C1
  control in recogniser or translator text reaches the terminal or the transcript
  (`asr-pipeline.md`).
- **The published line grammar is `SRC n:` / `TGT n:`, in every mode** (user ruling) — `SRC` names
  the line that was spoken, `TGT` the line that was translated, screen and transcript alike. Two-way
  makes language tags unstable — an English utterance would publish `EN` first — so the tags name
  roles instead. `session_report.py` keeps reading legacy `JA`/`EN` transcripts, mapping `JA` to
  source and `EN` to translation: the first live session's saved transcript is in that grammar and a
  queued unit closes by comparing against it. An utterance whose language was HELD rather than
  detected marks its source line `SRC n <!>: text`; the `TGT` line stays unmarked.
- Two-way rejects a contradictory invocation at parse time rather than silently winning (user
  ruling): `--two-way` with `--source-lang` errors, because one asks for a per-utterance decision and
  the other pins every utterance, and `--two-way` with `--engine k2v2|parakeet` errors, both sherpa
  models being Japanese-only. This SUPERSEDES the queue row's "`--source-lang` stays the manual
  override and pins the label outright when given". `--source-lang` without `--two-way` is unchanged.
- The status line shows the whole latest decode: committed text normal, the tail LocalAgreement-2
  still withholds **dimmed**. Time-to-FIRST-GLIMPSE 2.353 → 1.237 s p50, 6.402 → 2.476 s max, at zero
  compute and zero CER cost (whisper-ja-760M trace; turbo's read 2.535 → 1.187, 8.157 → 2.385).
  Time-to-SETTLED is unchanged at 2.353 s and the dim tail is rewritten on 90 of 180 updates
  (`redraws`, `eval_latency.py`) — quote the two numbers separately. The published line and the transcript stay committed-only + append-only.
- **The published boundary is aligned, never counted** (user ruling reopened the closed
  duplication): a decode that re-spells published text no longer re-commits or skips a character, ambiguous
  end-of-prefix rewrites and the thin-rewrite limits excepted.
  NPU retention CER turbo 0.0609 → 0.0592, whisper-ja-760M 0.0626 → 0.0532; the `whisper/long`
  golden lost its duplication; mechanism, trim rules + ambiguous cases → `asr-pipeline.md`. A
  decode re-spelling most of the published tail moves the boundary only once the next decode agrees,
  or at utterance end (user ruling); taking it at once is REFUSED, a reversion then re-committing
  published text. It ships with a measured residual where the old count wins (18 of 315,805
  scenario scripts against ~64,000 the other way; user ruling restated the "no script" bar). A published
  mark a decode drops gives back the character the nearer end spent on it, at >= half tail agreement
  or for a lone mark; extending the give-back into `_thin`'s count is REFUSED (user ruling: 197
  scenario scripts lost against 18 at seed 11). A decode re-telling the shown end past the located
  boundary skips that run unless it spells it twice or the publishing decode heard it next
  (`_past_retelling`, user ruling 10-08: attempt); the one real-decode loss and the residuals →
  `asr-pipeline.md`.
- **Long utterances publish at settled segments** (user ruling; supersedes UNCAPPED): each trim
  that moves committed text out of the VAC buffer publishes it at once as its own `SRC n` line + turn,
  the remainder at speech end; no length cap exists. Voice → `SRC` per character on
  `retention_probe` p50 13.15 → 5.67 s, max 33.46 → 10.29 s (`eval_latency.py`, whisper-ja-760M;
  turbo's trace read 13.08 → 5.55, 33.20 → 11.98). The screen judges each segment a trim or the
  final decode released, latin rule included (user ruling), then the surviving line whole; the
  learner observes once per utterance; mechanics → `asr-pipeline.md`.
  A decode re-telling what a trim just moved out loses that head, the retained text (what the
  trimming decode heard past the cut) being the evidence; a trimming decode that spelled the phrase
  twice across its last segment boundary keeps the first copy only where a decode of the audio
  before that boundary hears it (`_echo`, user ruling: audio-verified).
- A runaway caption (each published piece is one, and so is each segment released inside it) is
  **DROPPED whole**, never collapsed or truncated; the screen sits at
  PUBLICATION, upstream of every consumer. `repetition_penalty`=1.2 ships despite retention CER
  0.0583 → 0.0609 on turbo; it costs whisper-ja-760M nothing (0.0557 → 0.0532).
  `CAPTION_REPEAT_UNIT_CHARS`=13; `CAPTION_REPEAT_MAX_CHARS`=40 is CLOSED —
  adjudicated over 1409 live captions and REFUSED, the tripling invariant flooring it at 40 and
  excluding the whole 31..36 admissible band. Language gate is **text-side only**
  (`latin > 4 × japanese`, on text DECODED under `ja` — a two-way piece decoded under `en` skips it);
  a whisper LID gate is measured, feasible and REFUSED.
- **Weight-space programming is screened and not run** (user ruling 12-09): an LLM that edits the
  recogniser's weights without training has nothing to fix — whisper-ja-760M shows no decode loop,
  live or on the English-speech reproducer, and the repetition penalty costs it no accuracy.
  Re-open on phantom captions from a quiet empty room (`live-smoke.md` item 9) or on a model whose
  loops the penalty cannot brake; the editor is then Antigravity CLI (`agy`) on Gemini models (user
  ruling 12-09). Evidence + the method's record → `asr-pipeline.md`.
- EN-leg recovery = **respawn (app-server EOF) + cooldown re-probe (3-strike disable)**, one
  mechanism, arm picked by `_alive()`, for the whole session: a wait doubling from 5 to 60 s, reset by a
  recovery (user ruling 12-24), marked in the transcript; a missing codex binary alone ends it.
- A queued caption whose translation would land long after it was spoken is **published
  source-only**: `TRANSLATE_MAX_STALENESS_S`=15.0, read at DEQUEUE and only AFTER the recovery block,
  since `run()` alone drives `_recover()` and an earlier check would strand a down leg behind a stale
  queue. One `logger.warning` plus one `-- translation skipped (stale): n` transcript note per
  caption, counted in `stale_translations` and shown as the meter's own `tstale=` — a third
  category, never folded into `tdrop=` (backlog eviction) or `tskip=` (content). Over the two
  committed live sessions the bound drops 8 of 696 and 0 of 143, every drop inside one
  wedge-and-recover cascade (`translation-leg.md`).
- Capture holds `AUDIO_HEADROOM_S`=**8 s** and a slow decoder CATCHES UP rather than stacking (user
  ruling): an update due while more than `VAC_BACKLOG_S`=0.5 s of capture is queued waits for the
  drain, so the cadence stretches to the decode. That pair is the mechanism + fix measured on the
  09-24 capture's drops; shapes, numbers and the `live` backpressure arm → `asr-pipeline.md`.
- **A hot laptop stalls every level, and live-stt says so**: beside other programs, a light load
  included, the firmware cuts the chip from 20 W to 6 W for ~110 s, one NPU decode then takes 10-46 s and
  captured audio is lost, above Local too → the meter logs the cut and its end, nothing more (`openvino-accel.md`).
- **`--playback` captions what the computer plays** (user request: a Zoom call), default OFF:
  PortAudio's exact-name `pipewire` input (PipeWire's ALSA plugin) under
  `PIPEWIRE_ALSA='{ stream.capture.sink=true }'`, no target → WirePlumber links the default
  output's monitor and re-links it when the default changes (headphones plugged in mid-call);
  everything downstream of the callback is the mic path's. libpulse `@DEFAULT_MONITOR@` is REFUSED:
  it pins the output of the moment. `--device` with it is a parse error; a host without the device
  fails before any model loads. One session captures one input: mixing the mic into a call stays
  out of scope (user ruling). Mechanism + evidence → `asr-pipeline.md`.
- Capture resamples through ONE band-limited soxr stream per session (`Resampler`), drained at stop;
  the per-block linear recipe survives as `linear_resample` for the hash-pinned corpora alone. No
  CER change on 300 clean clips (0.1131 → 0.1113, CI spans 0); shipped as the correctness fix
  (`asr-pipeline.md`).
- silero hears a LEVELED copy of each window (`LeveledVad`, user ruling 10-09): gain toward
  `VAD_TARGET_DBFS`=−25 off the p90 window RMS of the last 10 s, capped at 16×; whisper, ring, LID
  and `--save-audio` keep raw audio. A quiet far-field meeting had opened the VAD on 124 of 2,672 s.
  Gain stays exactly 1.0 on all 21 pinned clips; the FLEURS LID census re-cut under it (user ruling:
  regenerate), 0 false routes at 2 s. A quiet empty room is unmeasured (`live-smoke.md` item 9).
- Transcripts save by default; `-o PATH` overrides, `--no-save` opts out. `--save-audio` (opt-in)
  adds the capture recording `transcripts/<start>.opus` (Ogg Opus, ~13 MB/h), the real-audio input `replay.py` reads.
  `--save-log` (opt-in) = the user's `2> transcripts/<start>.log` built in: fd 2 moves to
  `transcripts/<start>.log` at the session stamp, the `.txt`/`.opus` stem; log-only, never a tee;
  preflight errors stay on the terminal, and the redirect holds until exit (`asr-pipeline.md`). A bare
  `session_report.py` run reads `transcripts/*.log` (user ruling).
- Linux live/device entry points isolate the audio session with deadlines and an inherited lock
  (L-010). This contains kernel audio hangs; it does not patch the SoundWire driver. Capture and the
  SRC/TGT drain remain in the session, validated by regression tests and the user-run live check.
- Source language is a flag, Japanese by default (`--source-lang ja|en`). `en` transcribes
  English directly and retires the text-side latin screen, which exists only because the
  recogniser is pinned to Japanese; the repetition screen still runs. `en` is transcribe-only:
  `TRANSLATOR_INSTRUCTIONS` pins the leg Japanese→English and declares every turn "one block
  of transcribed Japanese speech", so English input has no defined behaviour there.
  **Two-way translation SHIPS behind `--two-way`, default OFF**: with the flag absent the process
  constructs today's JA pipeline, builds ONE translation leg and decodes under `ASR_LANGUAGE`. The
  architecture the research picked is law — an EXPLICIT language token per utterance, settled by a
  standalone ECAPA LID on ONNX Runtime CPU (`asr-pipeline.md`), routes each decode to whisper-ja-760M
  (`ja`) or a resident large-v3-turbo (`en`, loaded only for `--two-way` or `--source-lang en`; user ruling), the settled
  label also selecting one of two immutable direction-specific threads (`translation-leg.md`), the
  reverse one opening LAZILY on its own first turn. The flag decides HOW MANY legs exist and nothing
  else, so no `--two-way` conditional sits inside `CodexTranslator`. One app-server is behind both
  directions → its EOF disables both, while a poisoned turn replaces only its own direction's
  thread, and `TRANSLATOR_INSTRUCTIONS_EN` is UNMEASURED (`translation-leg.md`). Under
  the flag a turn renders wholly DIM and commits nothing until its label is accepted, and **no caption
  is ever withheld** — an utterance that never accepts publishes under the held label. Every decode
  names its language explicitly and each `StreamingProcessor` decodes under the token it was built
  with; the session fallback is `ASR_LANGUAGE` in every mode, so one-way `--source-lang en` decodes
  under `"<|en|>"` rather than a literal Japanese token.
- Personal-tool posture: `.claude/rules/` binds over the template copies (`CLAUDE.md`,
  `.agent/law/`, `.claude/agents/`): each override is a ruling tag in the rules file owning its
  subject, keyed on the clause it overrides, which a refresh re-reads before acting on the template's
  words (`orientation.md`); `assurance-posture.md` owns the assurance ones.
- **The full gate runs before the commit, not behind it** (user ruling 11-04): foreground on the
  unit's final tree, the commit taking that tree whole, so `gate-ledger.tsv`'s `tree` for that run
  equals `HEAD^{tree}`; re-open once the gate passes ~2 min. **A text-only commit skips it** (user
  ruling 12-23): changed paths all `*.md` → the steps that read Markdown, then the hook's whole
  suite (`toolchain.md`). **Test form binds forward** (user ruling 11-04): a new contract predicate
  gets a seeded property test, and no fuzz target exists until the repo writes its own parser, decoder or native code
  (`assurance-posture.md`).
- MAINTAIN has no phase close → each request session is its own (user ruling): the commit closing a
  funded row deletes it from `.agent/deferred.md` and from `Tasks` together, and a `- [x] <sha>` row
  lives only between the commits of one session. Every open `Tasks` row is one queue row, rank and
  title verbatim, in queue order — a find on the unit's path lands as a queue row with its acceptance
  check plus a `Tasks` row, in one commit — save a paused session's one `- [ ] RESUME: …` note
  (`pause.md` | `pause-now.md`), deleted at resume close, and a routing session's one
  `- [ ] ROUTE: …` row (`route.md`), deleted before its last commit. `tests/test_law_consistency.py`
  locks the pairing.
- One session per `maintain.md` body (`auto/` | `steered/`) — Request, Queue, Code review,
  Security review, Dependency upgrade — the body naming the `.agent/deferred.md` rows it funds or
  the maintenance task it wants, each closing gate-green (`uv run --no-sync python gate.py`, or the
  text-only checks) with this file current — plus, where the request touches decode quality, a CER
  number the commit body records. The standing MAINTAIN work is the security review and dependency upgrade, whose recipe is L-018
  (`packaging-deps.md`); Dependabot files the advisories between requests.
- **Live-stt in its current form must stay usable through every unit** (user ruling): a feature
  that takes more than one unit lands behind a default-off flag and the shipped JA→EN path is green
  at every commit.
- **Out of scope, do not redebate:** config files / YAML / TOML for tunables · multi-mic mixing ·
  speaker diarization · web UI · auth / multi-user · metrics beyond the backlog/drop counters ·
  package split beyond `streaming.py` · CI mirroring the local hook · NPU for the sherpa fallbacks ·
  perf/W (RAPL unreadable in-container).

## Tasks

- [ ] **1** Live-mic validation pass
  - User-only (L-004); accept → `.agent/deferred.md` → *Live-mic validation pass*: the user runs
    `live-smoke.md` and reports, each item landing verified or defective.
  - Never met a mic: M14's `_respawn` arm, the `-- translation disabled` marker, the SIGHUP shutdown,
    `LeveledVad` on quiet (−44 dBFS) far speech + an empty room, GPU mode, `--playback` on the host.
    Live-validated: `_probe`, `live-smoke.md` items 2, 5 + 6, the publication screen's latin arm,
    the VAD segment drain and the `--save-log` peak timeline; items 1, 3, 4 + 7-13 stay
    the user's to run.
- [ ] **2** Playback leveling across digital silence
  - Waits on a real call (user ruling): `live-smoke.md` item 11 with `--save-audio` showing
    exact-zero runs between talkers, then the user's ruling on the shape; accept →
    `.agent/deferred.md` → *Playback leveling across digital silence*.
- [ ] **3** Python 3.15 interpreter
  - Blocked: onnxruntime has no cp315 wheel, sherpa-onnx only past its major version; accept → `.agent/deferred.md` → *Python 3.15 interpreter*.
- [ ] **4** Export recipe at the latest transformers
  - Blocked upstream: optimum-intel caps transformers below the latest (2.4.1: below 5.16); accept →
    `.agent/deferred.md` → *Export recipe at the latest transformers*.
- [ ] RESUME: the auto/maintain Queue body, verbatim in `.scratch/body.md` = the finish line in force; the
  user's later rulings verbatim + the resume checklist (order, commands, final-message list, cleanup) =
  `.scratch/tasks.md`, its last block = authoritative
  - Next: `tests/eval_levels.py` both legs on a cool, quiet machine = Best's owed acceptance; the
    user's word on a GPU time → `tests/eval_levels.py --level medium`, beam search.
- [ ] **5** Cloud hearing beside the local recogniser
  - Both levels are built; owed = one run each of `tests/eval_levels.py`: Best on a cool, quiet laptop,
    Medium (`--level medium`, loads the GPU) at a time the user names; accept →
    `.agent/deferred.md` → *Cloud hearing beside the local recogniser*.
- [ ] **6** Beam search on the GPU
  - Decodes there since openvino-genai 2026.5.0, unmeasured; loads the GPU → at a time the user names;
    accept → `.agent/deferred.md` → *Beam search on the GPU*.
- [ ] **7** A failure under --save-log shows on no screen
  - Accept → `.agent/deferred.md` → *A failure under --save-log shows on no screen*.
- [ ] **8** Translation that fails at startup stays off
  - Accept → `.agent/deferred.md` → *Translation that fails at startup stays off*.
- [ ] **9** Best refuses a piece that holds both languages
  - Accept → `.agent/deferred.md` → *Best refuses a piece that holds both languages*.
- [ ] **10** English words fill the glossary under --two-way
  - Accept → `.agent/deferred.md` → *English words fill the glossary under --two-way*.
- [ ] **11** A muted or dead microphone looks like a quiet room
  - Accept → `.agent/deferred.md` → *A muted or dead microphone looks like a quiet room*.
- [ ] **12** Time-sensitive tests
  - Accept → `.agent/deferred.md` → *Time-sensitive tests*.
- [ ] **13** Medium after a slow decode, a long piece and in the report
  - Accept → `.agent/deferred.md` → *Medium after a slow decode, a long piece and in the report*.

Queue → `.agent/deferred.md`: rank = funding order, acceptance written at deferral time, the funded row = that unit's whole contract; a `steered/maintain.md` Queue body names the rows it funds, and the `auto/maintain.md` Queue body funds every row.

## Phase

MAINTAIN — the whole product (user ruling): the one-way JA→EN captioner plus two-way behind its default-off `--two-way` flag
