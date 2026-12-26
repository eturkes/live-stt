---
paths:
  - "tests/*.py"
  - "tests/*.json"
---

# Evidence artifacts — corpora, traces, evaluators

Fast locks run in the gate. **The twenty `eval_*.py` scripts are ON-DEMAND and never gate steps**:
twelve need gitignored weights, a corpus or the real translator plus minutes of compute, so run one
when a decode change raises an accuracy question; `eval_playback_routing.py` needs sudo and the
PipeWire tools instead, `eval_live_session.py` the host. `eval_latency.py`, `eval_two_way_settled.py`,
`eval_term_census.py`, `eval_en_pairing.py` (default mode) and `eval_lag.py` need none of that,
because they replay committed traces — a fresh clone runs them in under a second each.

## Committed artifacts and what each certifies

- `replay_goldens.json` + `gen_replay_goldens.py` — characterization snapshots, engine-first keying,
  asserting segment count + per-segment text + boundary (±0.1 s); CPU-variable decode latency is
  reported only. A cell the local machine cannot run (absent weights, WAV or accelerator) carries its
  committed row forward instead of vanishing, so a whisper regeneration on a box with no NPU cannot
  silently delete the committed whisper row. Whisper rows key per device: `whisper` = the shipped
  `ASR_DEVICE`, `whisper@GPU` = GPU mode; each row's `device` must equal its key's, checked before any
  readiness probe. `test_replay_goldens.py` runs the generator against temporary cells with fake
  model/device/replay boundaries: missing model, device or WAV retains a prior row, new/available
  cells refresh, absent unmeasured cells omit, outside-matrix cells drop, repeat runs match bytes.
  Removing carry-forward or retaining outside-matrix engines reddens all three arms; clean twins
  pass (L-022). Tracked golden bytes stay untouched.
- `short_corpus.json` + `fetch_real_clips.py` + `real_clips.json` + `test_corpus.py` — pinned Common
  Voice / FLEURS PCM corpus, compact evidence plus fail-closed locks. The real-recorded clips expose
  engine divergence the synthetic TTS corpus could not: 松井/松居, バック/パック, 午後七時/午後7時.
- `en_clips.json` + `fetch_real_clips.py`'s `en_us` arm + `test_en_corpus.py` — the pinned FLEURS
  **English** corpus, 647 clips / 6387.900 s of 16 kHz mono PCM16 under
  `spike/backends/cache/en_clips-v1-1b13a64fdc119f6c/`, `EN_EXPECTED_INDEX_SHA256` pinning the whole
  index. It exists because every other corpus here is Japanese, so an English-pinned decode had no
  scoreable input; FLEURS pairs it with the `ja_jp` side L-028 characterized, which is what lets a
  JA/EN arm differ in the language token and nothing else. One script and a second config, never a
  second copy — and `test_japanese_corpus_identity_is_unchanged` pins `EXPECTED_INDEX_SHA256`
  (`98e0d8a4…`) plus both JA manifests, so an English-side edit that moved the Japanese corpus turns
  red instead of re-qualifying it silently.
- `lid_census.json` + `build_lid_census.py` + `test_lid_census.py` — the LID decision table, reduced
  to what the three-part decision rule reads and nothing else: `view_fields` `[spoken, utterance,
  bucket, argmax, argmax_score, ja, en]` over 8,283 `views` (buckets `1s` 1745, `2s` 1498, `3s` 1445,
  `5s` 1211, `8s` 638, `VADfin` 1746) for 1,746 utterances cut by the production VAD from the two
  committed FLEURS corpora, plus 25 `synthetic` probes under `synthetic_fields`. Probabilities are
  the RAW 107-way softmax and are never renormalized over `{ja, en}` — renormalizing is the thing the
  rule rejects, so a renormalized census could not fire it. It is what lets the decision table run
  weights-free in a fresh clone, and its consumer is `tests/test_language_detector.py`, which replays
  the whole table through `lid_accept` and reproduces 1,326 correct / 172 abstain / 0 false at 2 s —
  compare that Counter to a Counter, since one that never incremented `false` compares unequal to a
  dict carrying an explicit zero for it.
  **It regenerates from committed state, and a green run IS the credit**:
  `uv run python tests/build_lid_census.py` re-cuts every buffer with the shipped `make_vad()`,
  re-scores every view through the shipped `LanguageDetector`, and compares bytes; `--clips N` is the
  bounded form the resource-gated lock rides, `--write` the deliberate rewrite.
  `lid_census_inputs.json` certifies ordered clip names + pinned WAV hashes + per-clip VAD counts;
  `--input-map [--write]` alone regenerates it, with no LID scoring and the full cut's bucket order checked.
  **A bounded run takes its oracle extent from that sidecar ALONE**, never from rebuilt rows or cuts:
  missing whole trailing utterances and missing final views must both fail, with clean twins green
  (`test_lid_census.py`, L-022). Requested names/hashes must match; `corpus_clips` refuses a short
  corpus. Full mode is
  weights-gated, so `test_lid_census.py` reaches it through an INJECTED two-clip corpus and a fake
  detector: without that lock every other lock in the file stays green with `census` replaced by a
  raise. The spike's own
  outputs (`models/lid/results/*.json.gz`, `models/lid/analysis.json`) are gitignored and no longer
  load-bearing. What they alone recorded was the ORDER, and the corpora define it: languages `ja`
  then `en`, clips `sorted()` by filename, buffers in cut order, buckets prefix-closed then `VADfin`,
  `utterance` dense over the buffers that exist — 1 EN clip opens none. Credited against that dying
  analysis while it lasts: 12 of 12 bucket×language cells match `.d2.threshold_counts`, 0
  mismatches, and rounding to 6 dp moves no decision.
- `stressor_clips.json` + `build_stressor.py` — the 44.7 s genuinely-continuous stressor: silero-trimmed
  speech extents joined by ~10 ms equal-power crossfades (gap-concat leaves clip-edge quiet the VAD
  rightly splits on). Prove continuity honestly — every crossfade-join offset sits inside a cap-OFF VAD
  segment, and cap-ON yields more segments than the cap-OFF control; `n_seg < n_comp` is gameable.
  `test_stressor.py` checks the committed join/order/count/control record and each engine's preflush;
  synthetic `[2,8)` cap-off geometry grades inclusive start/exclusive end independently of cap-on
  segments. False continuity, cap-off count 99, cap-on geometry, a forced cap verdict or ignored
  preflush each redden its lock; clean twins pass (L-022). Acoustic continuity still needs the builder.
- `retention_probe.json` + `build_retention_probe.py` + `test_retention_probe.py` — the 182 s pause-free
  state-retention probe (WAV gitignored, model-free locks).
- `long_form.json` + `eval_long_form.py` — the pinned LibriVox/Kokoro/Aozora narration: all six sections
  of 「ごん狐」, 848.351 s / 213 VAD segments, schema `{source, sections{"01".."06"}}`. **No row number
  is written down** — a section's range is discovered by grouping the alignment on its own audio-file
  column and reading the aligned text for its title/heading rows, so a re-released alignment fails a
  check instead of mis-cropping. Kokoro leaves 4-10 s of narration unaligned INSIDE four sections; the
  crop stays one continuous span (a hole is unaligned audio, never a splice), so `alignment_check`
  spends the unaligned fraction of the span as budget over the flat 0.10 surface allowance. Sherpa
  scoring is `--score`-only and a section keeps recorded rows while its WAV + reference hashes hold, so
  acquisition reruns without re-decoding. A completed empty hypothesis stays a score row (D=N);
  replay failures propagate and preserve the prior manifest (`test_long_form.py`). Restoring the
  nonempty-text rejection reddens that lock (L-022). The same file grades `keep_scores` on matching,
  changed WAV, changed reference and unscored inputs, then drives acquisition with fake sections:
  identical inputs + unselected sections retain scores, changed inputs lose them, no decode runs,
  repeat bytes match. Unconditional retention, either ignored hash, bypassed carry-forward or
  discarded unselected sections reddens the locks; clean twins pass (L-022).
  Downstream consumers resolve their section
  from the artifact (`source.wav`), never from a constant.
- `eval_anchor_scenarios.py` — scripted decode runs through `StreamingProcessor` over the
  committed caption text: 13 scenarios (persistent, one- and two-decode re-spellings, head drops,
  total drops, garbage, each disturbance also on the final decode, and a dropped trailing mark
  alone or with one earlier re-spelled character) × `--scripts`
  (3000) scripts at a fixed `--seed`, scored exact / dup / loss / subst against the utterance,
  which no re-spelling or drop touches past the published end (garbage scenarios replace it too,
  so their exact rate is no processor's to win). `--baseline PATH` replays the same scripts
  through another `streaming.py` (`git show REV:streaming.py > F`) and counts the scripts only one
  side gets exact. Report-only: `_thin` shipped with a measured residual of baseline-only scripts
  (`asr-pipeline.md`), so a nonzero count is a number to compare, not a failure. ~7 s, no
  weights. **Synthetic by construction: it ranks two processors, and its rates describe no live
  session.** `test_anchor_scenarios.py` grades authored prefix-only disturbances, mark drops,
  verdict classes and draw/baseline tally accounting. Plants deleting one unpublished character,
  doubling the draw tally or relabeling exact output redden those locks; clean twins pass (L-022).
- `vac_decode_trace.json` (NPU) + `vac_decode_trace_gpu.json` (GPU mode, `--device GPU --out …`;
  `eval_latency.py --trace` reads it; nothing else consumes it) + `build_vac_trace.py` +
  `eval_latency.py` — per-update `(buffer_s, decode_s)`
  **plus the hypothesis that produced each one**. Storing the hypotheses is what makes the trace
  replayable: `StreamingProcessor` is a pure function of decode outputs + buffer lengths, so replaying
  them reproduces the measured TRIM trajectory with no model, and `divergences == 0` certifies each
  cost and hypothesis was charged to the buffer it was measured on — a trim-schedule check, never a
  commit match: commits follow the CURRENT processor (`commit_changes` counts where they differ
  from the recorded run; on turbo's pre-swap trace the boundary anchor changed 1 + 3 there while keeping every trim; the current 760M trace was recorded with it: 0 + 0). 122 KB →
  read the per-clip summary keys, not `series`. Every WAV hash must match its committed
  `stressor_clips.json` / `retention_probe.json` pin BEFORE any model/device probe; recording a hash
  alone certifies nothing. `test_vac_trace.py` injects a mismatched pin for EACH input and checks zero
  probes, then accepts matching pins; neutralizing the equality fires both cases (L-022).
  Rebuild needs the NPU + the whisper prelude.
- `eval_two_way_settled.py` — the same trace under two-way's commit rule, which withholds every commit
  until the LID accepts a label. Four arms over both clips; the table and its refutation live in
  `asr-pipeline.md`. **Its own positive control is the no-withholding arm**, which must reproduce
  `eval_latency.py`'s `commit_lag_s` exactly (2.435 / 3.740 / 6.405 over n=299, 2.353 / 3.428 / 6.402
  over n=1202, whisper-ja-760M) — same clock, same per-character placement, same `_quantiles`, so a drift there means
  the replay diverged rather than the rule. The `never accepted` arm forces a path abstention does not
  take and is an upper bound only. `test_two_way_settled.py` uses a three-update synthetic clock:
  acceptance re-dates only the earlier character, held speech releases at the final decode, and
  no-withholding matches the independent committed arm character-for-character. Ignoring acceptance
  or adding 1 s to settlement reddens these locks; clean twins pass (L-022).
- `caption_trace.json` + `build_caption_trace.py` — RAW utterance observations from the real worker's
  `on_segment` hook, before publication screening/splitting: 215 raw rows / 848.350 s on NPU in one
  ~8 min pass. Legacy `captions` / `n_captions` / `idx` = raw rows / their count / observation ids,
  never published SRC lines. A screened utterance remains; several settled pieces can share one raw
  row. Every section is hash-checked before any decode; `sections[k].offset_s` places section-local
  times on a concatenated timeline. Each section resets VAD history. The recogniser has no cross-turn
  text state, but `LeveledVad` DOES carry levels: section replay equals a continuous cut only where
  gain stays 1.0, as measured on this pinned loud corpus, not on arbitrary quiet inputs.
  **Raw text + VAD boundaries reproduce byte-identically across NPU runs; decode cost does not.**
  Raw `decode_s` sums one utterance's decodes; carry models that raw workload (`asr-pipeline.md`).
- `en_pairing_trace.json` + `eval_en_pairing.py` + `test_en_pairing.py` — a REAL translator's sample
  over FROZEN RAW utterances, not today's screened/split publication stream. Input =
  `caption_trace_turbo.json`, frozen at the whisper-ja-760M swap: the verdicts grade the learner,
  and 760M hearing 兵十 where turbo heard 標柱 would reshape every term without testing it.
  `--live` puts all 215 raw rows through `SessionContext` + `CodexTranslator` in observer order
  (`observe_ja` → `_translate` → `observe_en`), one turn per row rather than per settled piece.
  Learner verdicts + turn latency/rotations therefore describe THAT population, never current live
  publication/translation behavior. Default mode re-derives every
  verdict from the trace offline. `repair_en_pairing_trace.py` repairs the historical source pointer
  only, after all ordered JA inputs match the frozen turbo rows; reruns are byte-idempotent.
  `test_pairing_trace_source_names_its_actual_caption_input` binds metadata to every ordered turn
  (wrong current-source pointer fires it, L-022). Replay binds the EXACT ordered nonempty input ids + JA bytes;
  extra/reordered turns refuse before either learner or raw census runs. `test_en_pairing.py` fires
  those guards with extra/reversed turns (L-022). Live/replay agreement compares renderings on LIVE
  episodes alone; history keeps paired lease expiries. `live_turns` owns its current translator
  through `finally`, startup + restart included; cancellation closes it (fake-turn L-022 lock).
  **Deviation from production, reported per run:** a leg disabled by
  `TRANSLATE_MAX_FAILURES` is restarted against the same context, since this measures the learner and
  not the degradation path — `restarts: 0` = no restart deviation, NOT publication fidelity.
  The trace is ONE sample of sampled
  model output → its verdicts are structural, never rates — a per-turn rate, a p90 or a latency
  ranking read off it describes that sample and binds nothing.
  **Rendering consistency is measured on the RAW stream, never off `renderings`.** `SessionContext`
  stores ONE rendering per term by construction, so any check reading it is tautological and stays
  green while the EN stream spells the term three ways. `raw_spellings` walks the recorded turns
  through a fresh context and reads `turns[*].en`, attributing on `observe_en`'s own gate MINUS the
  `t not in self.renderings` clause, which is what lets a paired term keep being read. On this trace
  no paired term carries more than one SUPPORTED spelling — `multi_spelled == []`, and ゴン
  `Gon`×8, 標柱 `Heijū`×9 +
  `Gon`×1, カスケ `Gon`×1 + `Kasuke`×1, 神様 `God`×2 over 8/38, 10/26, 2/4 and 2/3 attributable
  readings. **Read `readings` against `turns` as COVERAGE, never as disagreement**: a turn naming two
  trusted terms, or whose English carries two names, is unattributable, so the census is a lower
  bound on evidence. **And read a lone stray as NOISE**: the gate is a substring test on the JA, so a
  標柱-only caption whose English names `Gon` reads as one stray spelling of 標柱 — which is why the
  histogram ships with counts and why `supported` (`CONTEXT_EN_SUPPORT` agreeing turns) exists
  alongside `distinct`. `turns` counts a term only while it is already trusted, the population
  `readings` is drawn from; the trust-blind count is two higher for seven of this trace's eight terms
  and THREE higher for 二人, whose first sighting aged out of `CONTEXT_TERM_MEMORY` before the next
  one — read that delta as a per-term measurement, never as a constant.
- `eval_term_census.py` + `test_term_census.py` — what the recogniser gives `SessionContext` as a key,
  and whether a key dies with a rendering on it. Occurrences are located by `cer.alignment` against the
  reference — never by searching for guessed spellings — one alignment per SECTION, then widened to the
  covering `_TERM_RUN` candidate because a form below its floor is invisible to the learner. `--floor N`
  rewrites the shipped `_TERM_RUN` rather than restating it, so an arm differs from production in the
  katakana floor and nothing else, and it refuses a pattern it cannot locate exactly one floor in.
- `cer_baseline.json` + `eval_cer.py` — model-gated two-engine CER / stressor / RTF evaluator.
  `eval_retention.py` — the shipped path's one agent-rerunnable ACCURACY gate: hash-gates the probe WAV,
  replays it through the whisper/VAC path on an exact-named device, scores with `cer.py` (~4 min warm).
  It holds the screen/silence harnesses' in-process `/tmp/live-stt-npu.lock` from before recognizer
  construction through replay, paced or unpaced (`toolchain.md`). `test_eval_retention.py` fakes the
  lock + constructor/replay, asserts ownership at construction + replay, then closure on success
  and failure; neutralizing `flock` reddens every arm (L-022).
  `eval_translate_repeat.py` — the producer of `CAPTION_REPEAT_MAX_CHARS`, through the real
  `codex app-server`; probe inputs are literals, so reruns need no artifact. Its translator closes
  in `finally`, including thread-setup failures; `test_translate_repeat.py` reddens with that
  cleanup neutralized (L-022).
  `eval_translator_ab.py` — the translation leg's model × effort LATENCY screen through real
  `CodexTranslator`s, one app-server per `MODEL:EFFORT` arm, no backup model behind it, control first; committed inputs
  (`caption_trace.json` [40:100] JA→EN primary, `en_pairing_trace.json` [40:80] EN→JA guardrail).
  Design = scientist-1's appraisal: Williams-balanced arm order per block (seeded), both legs
  warmed by `_handshake`, a wiretap on `_request` proving each arm's model/effort/tier reached the
  wire and the tier echoed, per-turn token usage, failed vs no-attempt turns, paired median + p90
  difference with iid, Bonferroni and moving-block (4, 8) bootstrap CIs, and `verdict()` = the
  rule frozen before its first run. An arm's optional `:isolated` | `:inherited` sets the thread kind
  whatever production opens (`translation-leg.md`), the echo checked on the wire. **One process per arm = one session per arm**: a `faster`
  verdict is a screen; a swap needs a fresh-client finalist-vs-control rerun (`--seed`, `--start`
  for disjoint inputs) + a blind quality audit — the first such rerun turned a −0.186 s screen
  gain into +0.273 s (`translation-leg.md`). `test_translator_ab.py` — neutralizing the constant pinning, the Williams rotation, the
  `finally` close, the EN handshake, the thread-kind override, its echo check or the control-side failure filter each reddens a lock
  (L-022).
- `eval_thread_isolation.py` — can a translator thread hold a tool (D-017)? The real
  `CodexTranslator` against a local request recorder (once per direction) and a local MCP canary with
  one read-only tool (role replaced by "use your tools", 3 spoken requests), each on the shipped
  thread and on codex's default one. **The control is part of the verdict**: exit 0 = the shipped thread
  clean and the control caught, 1 = a finding or no isolated thread, 2 = the control silent. All three
  seen on the real server: shipped opened as a default thread → 1, control isolated → 2, codex 0.178.0
  → 1. The user's own MCP servers are switched off for the run. `test_thread_isolation.py` locks
  `model_input`, the reader both probes' request verdict rests on, over five body shapes.
- `eval_levels.py` — `--level best|medium` as a live session (`levels.md`): the real worker on the NPU, the level's
  real hearers (medium: + the GPU, at a time the user names), the real text leg, audio fed at the speed of
  speech; legs `long_form` (§01 + §03, one-way) + `bilingual` (30 + 30 FLEURS clips in turn, `--two-way`, every clip at one loudness: as recorded they
  span −13 to −64 dBFS, the detector then misses 16 % of the English speech and the bar reads its loss as the hearer's). Exit 1 = a missed bar, printed; `drop` > 0 voids the CER, not the latency:
  the machine lost the audio (`decode_s` max names the span); whisper's update p90 past `VAC_CHUNK_S` is a missed bar too. The CLI's
  preflight runs first, which names the GPU's OpenCL vendors on the host. Exit 2 = void: `watch` (`eval_power_cut.py`) saw the
  laptop's power cut during a leg, and no bar then speaks of the level. ~20 min, NPU + network + ChatGPT quota.
  `test_eval_levels.py` fires each bar, the void + the preflight.
- `eval_cohere_gpu.py` + `cohere_pieces.json` + `test_eval_cohere_gpu.py` — which change makes `--level medium`'s
  recogniser faster on this GPU at equal text: 16 settled pieces (the shipped path's own cuts of the pinned
  narration + pause-free probe; texts = the shipped arm on OpenVINO CPU, renewed by `--device CPU --write`) through
  `cohere_asr.py`'s decode loop, one process per run. Arms = `shipped` + departures from the shipped file: `published` (no graph
  edits) | `steps` | `low`, joined by `+`, each judged against the first; a change of the file becomes an arm here before it ships. One arm run twice differs by 7-45 % with the machine's heat, and from a rested board under 62 °C its repeats still come at one of two speeds, 30 % apart → the arms run
  in rounds, there and back, and `judge` reads the mean saving over the rounds; an error past half its 5 % margin (or a quarter of a large saving), or a power cut, voids the run (exit 2), a settled loss of one time
  refuses alone. ~5 min per arm, a third of it on the GPU, on the user's word.
- `eval_power_cut.py` + `test_power_cut.py` — are slow NPU decodes the firmware's power cut
  (`openvino-accel.md`)? One decode per second beside a 0.2 s reading of the limit; `--hogs N` makes the heat,
  a loaded machine needs none. Exit 0 = every decode over 3.5 s overlaps a cut, 1 = one does not → another
  cause, 2 = no cut seen, so no verdict. Holds the NPU lock.
- `eval_backpressure.py` + `test_backpressure.py` — the production two-stage worker paced on a virtual
  sample clock with real silero and seconds-bounded queues, only decode cost replaced. Arms: the sherpa
  two-stage path at defect B's own 2 s (`DEFECT_B_HEADROOM_S`, never the shipped 8 s, which a
  sequential-decode regression need not overflow), the VAC arm on recorded real NPU costs
  (`max_segment_depth == 0`), the `SCALE_LADDER` margin, the `live` arm (the live machine state:
  `LIVE_COST_SCALE` plus one `LIVE_STALL_S` span, `asr-pipeline.md`), and the carry arm over
  `caption_trace.json` — no corpus and no skip, so its RAW-utterance workload reserve stays
  checkable in a fresh clone, not a publication timing/caption-count claim. Off the recorded trajectory the trace recogniser replays
  hypotheses by call order against buffers they were not decoded from, so a `forced_trims` count there
  measures the harness, never `_trim`: the `live` arm's one forced trim on `retention_probe` vanishes
  with the real NPU recogniser in the same virtual-clock run. Both paced arms require consumed PCM
  samples + rejected samples = supplied samples, exactly one consumed EOF and an empty queue;
  a sentinel's shutdown eviction is not consumption. `test_eval_backpressure.py` fakes early-returning
  workers, duplicate EOF and an eviction, paired with completed-empty + rejected-input controls;
  neutralizing the shared check or its sample/EOF predicates reddens it (L-022).
- `eval_asr_screen.py` — the recogniser screen behind GPU mode (`asr-pipeline.md` `## GPU mode`):
  one whisper model dir × one exact device through the shipped decode path (`decode_segments` for a
  whole clip, `replay._run_recognizer` = the real worker for VAC), char CER by `cer.py` plus
  READING-level CER, both sides to hiragana by pykakasi — `--with pykakasi==2.3.0`, never a project
  dep. Arms `fleurs` (150 ja + 150 en whole clip), `retention`, `long_form` (§01 + §03), `cv` (VAC) +
  `cvw` (whole clip) over 300 Common Voice clips, `envac` (the 150 English clips through VAC),
  `runaway` (11 s of the probe forced to the token cap), `terms`. **Inputs fail closed on a
  fingerprint**: FLEURS = `Random(20260916)`'s first 150 of each pinned FLEURS index, read through
  `fetch_real_clips`' hash-validating loaders (`FLEURS_SHA256` over the 300 corpus ids); CV =
  `default_rng(20261001)`'s 300 rows of the pinned CV8 parquet, soxr VHQ to 16 kHz, 0.5 s pads, a
  −60 dBFS dither, PCM16 (`CV_SHA256` over PCM + reference), so a soxr, numpy or libsndfile drift
  refuses rather than moving a number; `cv`/`cvw` add `--with soundfile==0.14.0 --with
  pyarrow==26.0.0`. Both derivations equal the screen's inputs byte for byte.
  **`terms` carries the channel the live path deleted** — a pipeline wrapper hands `hotwords` (the
  trusted terms within 160 characters, `、`-joined) to every decode of an utterance from its first
  decode on, and `_BiasedContext` keeps the supplied terms out of support and lease as the deleted
  `observe_ja(prompted)` did; it runs alone (a context would bias any other arm) and never on the
  NPU, which rejects `hotwords`. Its off / learner / seed arms equal the live channel's output on
  all six sections, so a new model re-asks the term question by one command. Every other whisper
  CER cell of `## GPU mode` re-derives from it to the fourth decimal, the 760M hypotheses
  byte-identically to the screen's: `--device NPU` gives the shipped row, `cvw` the CV300 column, `cv` the 1.5B row's VAC pair, `--vac-chunk 0.5` the cadence
  refusal, `envac` (+ `--max-new-tokens 224` for large-v3) the English refusal, `fleurs`' English
  half the whole-clip English line, `terms --terms off|learner|seed` the term-biasing bullet.
  **The search = live-stt's own**: greedy with `repetition_penalty` on the NPU, `ASR_GPU_BEAMS` beams without it on the GPU
  (openvino-genai refuses the pair) → every GPU cell of the table but the 4-beam row takes `--num-beams 1` = greedy with the
  penalty; any other width = that many beams. Each arm counts its `loops`, the texts `caption_defect`
  drops as runaways. `test_asr_screen.py` holds the keywords, the count + the width's way to the decoder.
  **Not covered:** the Qwen3-ASR and Cohere rows and Cohere's VAD-utterance arm (non-whisper
  pipelines) stay records with no committed harness, a port unqueued (user ruling). Decode times
  and `runaway` spans are wall-clock and only the CER cells are pinned: beside another process's
  GPU benchmark every span ran 2-7× its quiet-box record (760M 3.9 s, turbo 12.2 s), so time a
  model on a GPU live-stt has to itself.
  **Screen-only weights** live in gitignored `models/openvino/screen/`:

  ```sh
  uvx --from huggingface_hub hf download OpenVINO/whisper-large-v3-int8-ov \
    --revision e197310d1fe6d5b40d0ce84c2614a547de21cb62 \
    --local-dir models/openvino/screen/whisper-large-v3-int8-ov
  uvx --from huggingface_hub hf download efwkjn/whisper-ja-1.5B \
    --revision 72c13fb7b6cc2a831780cdd79cd1a829e77bab02 --local-dir .scratch/whisper-ja-1.5B
  # models/README.md's export venv, its pins as written; the int8 export stages an
  # fp32 copy, so TMPDIR must sit on disk, never on a 16 GB /tmp tmpfs
  TMPDIR=.scratch/tmp optimum-cli export openvino --model .scratch/whisper-ja-1.5B \
    --task automatic-speech-recognition-with-past --weight-format int8 \
    models/openvino/screen/whisper-ja-1.5b-int8-ov
  ```
- `session_report.py` + `test_session_report.py` — what a LIVE session did, re-derived from the two
  files that session already wrote (`transcripts/*.txt` + its stderr log, `--save-log`'s
  `transcripts/<start>.log` or a `2>` file; a bare run reads `transcripts/*.log` + `stt.log`, user
  ruling). No hardware, no weights, no network, and it imports the shipped
  `repeat_span`/`caption_defect` rather than
  restating them, so a threshold change moves the report with it. Transcript/log answers =
  captions with no TGT and **why** (`stale` — transcript note or log, de-duplicated/
  `declined`/`strike`/`disabled`/`untranslated` — no TGT,
  marker or logged translation event in the whole session/`shutdown`/`failed`),
  chronological disable/restore outages (same-reason marker/log twins in the same or adjacent
  second bucket count once, log first; distinct attempts match one-for-one; `degrades` names every
  outage, `degrade` the first); disable logs describe the current source-only state, and the
  parser retains legacy bare/prefixed `source|JA-only for the rest of the session` lines.
  Missing-caption inference is bounded by each outage's own last
  TGT and next restore; known skips/declines spend no inferred strikes. `read_sessions` splits
  appended runs at each source-number restart (`name#1`, `name#2`, …), while `read_session`
  requires one run. Each marker's window ends at the next marker, so a silent use of an appended
  path stays unclaimed rather than borrowing a later speaking run. Markers move startup notes
  past their true start; without a marker, a note before the numbering restart stays with
  the preceding run. Duplicate basenames from different paths use their input paths as report/sweep
  identities; caption numbers are run-local. `backlog peak:` high-water
  lines and **drop
  attribution** — one row per `backlog peak:` line whose `drop=` grew, carrying the captions that
  bracket it, the publication gap between them, the `skip=` step, and every `caption dropped (…)`
  line inside that gap with its defect, which is the only record a screened caption leaves — caption
  length + repetition distributions, TGT-behind-SRC lag + slow turns carrying
  `caption_cadence_proxy`: one-way caption-number cadence at period `TRANSLATE_ROTATE_TURNS`, never an
  observed rotation; `null` under `--two-way`, which has independent per-language counters. Skipped
  turns + recovery resets break caption-to-turn alignment. `drop=` counts callback BLOCKS, so every drop figure here is
  blocks. Quota, RSS + instantaneous queue clearance stay external live observations; the
  report has no inputs for them. Feeding it a drop timeline costs one flag: the peak log gates on the stream PAIR, so
  `--save-log` (or `2> stt.log`) keeps the status line too (L-006, `asr-pipeline.md`). **A
  transcript records captions, not the flags that produced them**, so the session's language rides
  `--source-lang`, which rebinds `live_stt.ASR_LANGUAGE` before anything is derived: re-running
  the shipped screen is the point, and an `en` session read
  under the default reported a latin screen the live run never applied. **`--two-way` (exclusive
  with `--source-lang`) re-screens with the loop rule alone** (`screen()`): no line records its
  decode language, an English line was decoded under `<|en|>` where the latin rule never runs, and a
  Japanese one passed it at publication — re-screened under ja, every English line read as a
  `declined` caption. The drop split is derived from `caption_defect`'s own verdict (combined −
  repetition) rather than restating the latin rule, which is how it follows both flags. Three rules the live corpus forced: **a session owns log time
  from its own start until the next session starts**, never to its last caption, because
  `codex app-server exited` fires after the final caption by construction; **the run stamps that
  start itself** — `live_stt.log_session_marker` logs `session: <path>` under L-006's pair gate, so
  a marked log opens the window at the real process start instead of at the first caption, which is
  what `-o PATH` sessions lost (a free name carries no time). Marker paths resolve against input
  paths first; a moved/layer-shifted path uses its basename only when unique. Ambiguous markers
  stay unclaimed. A marker naming a transcript the
  report was not given owns a window with NO session, keeping `--no-save` events off the run before
  it; and **once the leg is
  down, `disabled` outranks the text screen**, since a screen verdict behind a degrade is a
  counterfactual and rides `screened_now` instead of explaining the loss. Over the six saved
  sessions: 1073 captions, 1001 translated, 72 without TGT; unit-bound sweep 26 caught at 6-8, 27 at
  9-11 (the newly-caught one being the 9-character loop that escaped bound 8), 29 at 13-21, 30 at
  22+; session 1 inferring a 3-strike degrade at last TGT n=194, session 6 reading
  `codex app-server exited` off the log at 14:38:49.
- `eval_live_session.py` — the shipped CLI on the HOST, as the user starts it (L-004): 13 sessions in a pty, their
  microphone = the monitor of a null sink that carries the pinned clips over a −60 dBFS floor, `--playback` into null
  sinks → no loudspeaker sounds. Each session prints its checks (a `TGT` per `SRC`, the exit, no `drop=`, its own rule);
  exit 1 = one failed, its screen + files printed. It moves the user's default source + sink and puts them back, SIGTERM
  included, and deletes the transcripts its own screens name, no other. ~6 min, NPU + GPU + ~35 codex turns → at a time
  the user names. **Firing**: a stop that leaves the open sentence, a
  `_respawn` that never starts, no SIGHUP handler → `respawn`, `respawn`, `hangup` red (the last one's orphan held the lock and
  heard the real microphone → `stop` ends every process a session leaves).
- `eval_playback_routing.py` — `--playback`'s routing on a private PipeWire + WirePlumber +
  pipewire-pulse graph (temp `XDG_RUNTIME_DIR`, WirePlumber's hardware monitors off, no D-Bus),
  every ALSA-opening process in a mount namespace with `/dev/snd` an empty tmpfs → no audio
  hardware and not the user's graph. Arms through production's own `playback_device` +
  `PLAYBACK_STREAM_PROPS`: `control` (no property → the virtual mic), `monitor` (→ `sink_a`'s
  monitor, a 440 Hz tone at 8000/32768 read back at that peak), `follow` (default → `sink_b`
  mid-stream, the links move); exit 1 on a miss. **Firing:** `PLAYBACK_STREAM_PROPS = "{ }"`
  from a `cp` snapshot → monitor, follow and peak MISS, rc=1. `--e2e pinned|probe` runs the real
  `live-stt --playback --no-translate` (accelerator prelude) over one half of
  `eval_playback_silence.py`'s clips, 3 rounds, 10 s of silence after each, the default moved to
  `sink_b` after round 1 — per-play captions + S/D/I, the captions past a clip's 4 s tail, and
  the link switch; `--asr-device` passes through, and `--e2e two-way` = the pinned set with JFK's
  English (`JFK_SHA256`-pinned download) inserted after `cv_long`, under `--two-way`, adding a
  `routed` pass (every play captioned below CER `ROUTED_CER`=0.5, a misroute reading 0.67-2.06);
  every set reports the session's last `backlog peak:` line (`backlog_peak`, its worst backlog);
  `--translate` keeps the codex leg on and adds a `translated` pass (a `TGT` line per `SRC` line);
  `backlog_timeline` places each peak move against the play it landed in. One tone-arm `peak`
  MISS (0.2874 for 0.2441) in 8 routing runs, unreproduced in 2 reruns, stays unexplained;
  whole-second transcript stamps, so the tail attribution is coarse. Both playback evaluators align `cer.normalize(reference)` against `cer.normalize(hypothesis)`, preserving raw
  caption text in their reports. `test_playback_evaluators.py` reaches both scorers with process,
  model and network boundaries faked; raw operands restore S=2/D=3/I=0 for normalized-equal text
  and redden both locks (L-022). Stack acquisition unwinds its own failed `__enter__`; probe and
  e2e children stop in `finally`, with bounded TERM/KILL escalation + reaping. The same test file
  fakes setup/output/playback failures and a stop-ignoring child; neutralizing those scopes restores
  the leaks (L-022).
- `eval_playback_silence.py` — the same 14 clips (7 CV8 rows: the quiet five the old zero-pad
  probe hit + its two loud controls, then the 7 pinned replay clips) as one playback-shaped
  stream: 44.1 kHz by soxr VHQ, 3 s lead + 10 s of exact zeros between clips, the shipped
  `Resampler` in 256-frame blocks, the real worker; arms Z (`--playback` as shipped) · H (the microphone's rule, which
  reproduces what `--playback` did live without the restart) · N (H + a −60 dBFS floor on the
  stream, seed 7) · V / W (H, that floor on silero's copy before / after leveling, seed 8).
  Report-only; inputs fail closed on `INPUT_SHA256`. CER uses normalized text on both sides.
- `test_gate.py` locks `gate.py`'s step inventory with one seeded defect per blocking step, in a
  throwaway tree, plus the secret scan's real-tree scope, which that throwaway tree cannot see
  shrink (`gate.md`).

- `lag_sessions.json` + `build_lag_trace.py` + `eval_lag.py` + `test_lag_trace.py` — how far behind
  its source line a translation actually lands, on a real mic. `transcripts/` is gitignored → the two
  live sessions the claim rests on cannot be re-read once the recordings are gone, and this is the
  reduction that outlives them: per caption, integer seconds from session start for the source and
  target lines, the source and target character counts, and the session's `--` notes. **It is
  text-free by contract and `test_lag_trace.py` enforces that with an ASCII-only assertion over the
  whole file plus a closed key set per pair** — the user's own speech must not enter git, and a
  future edit adding a `text` field has to redden rather than leak.
  `build_lag_trace.py` imports `session_report.py`'s parser instead of restating the line grammar,
  and `--check` re-derives the committed bytes; both it and the agreement lock are transcript-gated
  with an `absent: ` reason, so a fresh clone runs the other four locks on committed bytes alone.
  Percentiles use `session_report.py`'s own convention (`statistics.median` for p50,
  `sorted(x)[int(len(x) * 0.9)]` for p90) so the numbers compose with the shipped report's.
  **Whole-second timestamps → every lag is quantised to whole seconds**; read a p50 of 2 s as a
  bucket, never as 2.0.
  Two limits the file states rather than hides. A caption with no target is EXCLUDED from the
  outstanding-work existential — it was abandoned, not left pending — because counting it marks every
  later caption backlogged for the rest of the session (session 2 reads 430 backlogged that way
  against 94 honestly). And the transcript cannot see that the leg was still retrying those captions,
  so caption 297 reads standalone while the leg was in fact wedged.
  `eval_lag.py` also carries the **staleness counterfactual that sized `TRANSLATE_MAX_STALENESS_S`**
  (`translation-leg.md`). Turns are sequential and FIFO, so queue wait replays from the trace:
  `turn_start(n)` is the later of caption `n`'s own source time and the target time of its
  predecessor-with-a-target, raised again by any note inside `n`'s own source-to-target interval.
  Two columns, never one — `arithmetic` uses queue arithmetic alone, `notes` admits the degrade
  markers as evidence that a turn could not predate them, and the gap between them at the shipped
  bound is exactly caption 297 (7 against 8 of 696). It prints THREE limits with the numbers, and a
  reader who drops any of them is over-claiming: whole-second timestamps; a wait reconstructed from
  publication times rather than measured in-process; and **no feedback modelled** — a skip moves
  every later turn start, and caption 296 likely reached a 23 s wait before spending the third
  strike, so the shipped bound may prevent the very cascade it is sized on. Sizing evidence, not a
  prediction. `test_lag_trace.py` supplies a five-caption synthetic FIFO with one abandoned turn
  and two notes: only an intersecting note raises its turn, previous targets still bound queue wait,
  and abandoned work never becomes permanent backlog. Removing the note raise reddens the lock;
  clean twin passes (L-022).

## Rules that keep the evidence honest

- **A test waits for an event or moves a fake clock; a real clock only bounds a hang, >= 25x past the healthy
  time.** The suite runs beside other programs, 6 workers wide, on a laptop that drops to 6 W: a bound at twice
  the healthy time reddens there with the code intact, and a short sleep in place of an event turns a slow run
  green without its property. A lost event hangs → pytest's `faulthandler_timeout` (300 s per test,
  `pyproject.toml`) ends it as a red with every traceback.

- **A resource gate declares itself: `absent: <what>`.** Every skip in this suite gates on absent
  weights, corpus or accelerator, and the reason carries that prefix so `gate.py` can tell a live
  case from a demotion — a bare `pytest.mark.skip` or any xfail fails the pytest step
  (`assurance-posture.md`). Write the prefix into the `skipif` reason or the `pytest.skip()` call
  when adding a gate; demoting a real case needs a `.agent/deferred.md` row first, carrying its
  reason and the check that restores it.
- **The goldens and traces ARE contract-owned expected output, not a table smuggled past a contract.**
  `replay_goldens.json` is D-014's characterization snapshot and the committed traces are recorded
  measurements, so both answer "did the output change" for a contract that owns them. What
  `.agent/law/late.md`'s verification-integrity clause (`Engineering`) forbids is the opposite direction: an
  implementation that returns a fixture's expected value, detects the gate, or is graded against a
  table written to match whatever it already emits.

- **D-014 — deterministic WAV replay is the regression harness.** `replay.py` drives the real
  `live_stt.worker` through an optional observation-only `on_segment` hook, chosen over
  freeze-and-reimplement precisely because a reimplemented loop is what drifted before. It feeds 1 s
  views, well inside the live `AudioQueue`'s headroom: a whole-file block larger than the 60 s ring
  delays VAD popping until early samples are evicted — an evaluator-only artifact. Live `worker` turns
  a stage failure into `state.request_stop()`; replay RE-RAISES that signal, so a partial or empty
  transcript cannot become a golden. `replay.py` defaults to `k2v2` because the goldens do, not because
  live-stt does.
- **L-024 — backpressure capacity is TIME; prove it with paced production replay.** Callback block
  sizes are backend-selected, so a block-count queue cannot express audio headroom — bound queued PCM
  seconds directly. Fast-as-possible file replay cannot expose real-time serialization: pace arrivals
  on a virtual sample clock, replace decode cost alone, and keep the production worker/VAD/ring/queue/
  drop policy. Keep feeding separate from sequential decode, copy ring slices before queueing them,
  bound both stages, and failure-couple siblings. Modeled timing proves the known workload, never
  arbitrary host scheduling → pair it with the live meter/soak checks.
- **L-025 — evaluator completeness is input/event accounting, not nonempty text.** On the complete
  short corpus both offline controls consumed every sample and EOF exactly once yet shared 10 identical
  empty hypotheses with `segments=[]` (quiet/short material the production VAD rejects). Those are
  completed ASR misses → retain the case ids and score D=N. A failed or partial run means missing,
  duplicate or reordered ids, unconsumed audio, wrong EOF/finalization, or a worker exception — never
  one completed clip emitting no text. Backend-declared generation/context truncation is a third state:
  capture native diagnostics per phase and fail a separate deterministic content gate instead of
  relabeling completion.
- **L-017 — corpus evidence = pinned payloads → canonical PCM → content-addressed index.** Dataset
  viewers lack revision selectors and can disappear: acquire revision-addressed files directly, verify
  size + SHA-256 on fresh AND cached paths, parse the declared schema, stage every decoded row, then
  install an index-addressed cache directory and commit its compact fingerprint last. Pin transient
  decoders and the expected whole-index hash, so package drift becomes an explicit requalification
  rather than silent evidence churn. Count repeated references and audio; uniqueness is a result, not
  an assumption.
- **L-026 — a model bench is evidence only if the harness mirrors production failure handling and the
  judge sees raw candidates.** Import the real config/instructions/thread options rather than retyping
  them. A `codex app-server` turn that times out keeps running server-side until
  `turn/interrupt {threadId, turnId}` ends it; without `turnId` the server rejects the interrupt and
  the next `turn/start` on that thread is steered INTO the running turn, which is how one stall
  silently converted every later turn into a timeout. Open a fresh thread per measured turn anyway
  and put a real-input CANARY after every risky one — a row is credible only if the canary behind it is healthy,
  so carry `canary_s` in the matrix and restart the server when it is not. Present judge candidates
  between explicit `[Cn]`/`[/Cn]` markers, never through `repr()` or quotes, which caps the
  format-contract score for the whole field at once. Interleave repetitions across configs, run configs
  sequentially so latency stays uncontended, and compare tiny gaps paired on the same (item, rep,
  judge) grading with a bootstrap CI.
- **L-027 — a deterministic content probe measures your regex until you read the misses.** Nearly every
  early miss was the pattern: spelled-out numbers, hyphens, synonyms, analyte variants, reversed
  negation order, legitimate alternate renderings. Two habits make the layer trustworthy — validate
  every pattern against an authored reference at corpus-build time and fail the build on mismatch, and
  treat each first-run miss as a suspect regex until you read the actual output. Keep every loosening
  synonym-only, so a wrong dose, side or negation still fails. **The mirror trap is worse: a PASSING
  pattern can hide a real defect** — `prednis|predonine` passes for two different molecules, so the
  declared probe and the aggregate scores both scored the wrong-drug turn as clean. Once a defect is
  named, write a check that SEPARATES it from the correct output and A/B against that check.
- **L-028 — a parallel-corpus reference is a judge-validity probe, never a translation ceiling.**
  FLEURS EN and JA are independent renderings of a shared source, so the JA routinely carries
  specificity the EN drops; scored blind, the human EN reached adequacy 4.255/5 against MT-over-perfect-
  transcript at 4.880. Report that gap as a corpus property, never as "MT beats human". The low human
  score is the payoff: a judge that docks fluent human English for diverging from the source is grading
  content, not fluency. String metrics against such a reference are bounded far below their nominal
  maximum for correct output (oracle chrF2++ 57.75) → use them to rank arms sharing one reference,
  never as an absolute level. When a "gold" candidate scores near the system under test, suspect the
  gold's provenance first.
- **L-022 — a claimed fix ships with a NON-VACUOUS lock, proven by neutralization.** Neutralize the
  fix (`if False and …`), watch the new test fail with the exact bug, restore. Two reusable
  techniques: **deterministic async-EOF** — buffer every response line AND `feed_eof()` in one
  synchronous burst before the read loop drains, since `StreamReader.readline()` returns without
  yielding when a line is already buffered, so EOF is guaranteed processed before the code under test
  reads liveness; and answer control requests reactively through `_read_loop` (`_await_pending(rid)` →
  feed the result line) rather than reaching past it with `set_result`, which exercises the real
  dispatch path. **A scripted neutralization matrix must drop bytecode between mutants** (`-B` +
  `PYTHONDONTWRITEBYTECODE=1` + delete `__pycache__`): CPython invalidates on (size, mtime-to-the-
  second), so two mutants a second apart that change a module by the same byte count silently reuse the
  earlier `.pyc` and certify untested predicates. **A second cause produces the same tell and the
  baseline does not catch it: restoring each mutant with `git checkout -- <file>` reverts the
  UNCOMMITTED fix too**, so mutant 2 onward mutates a line that no longer exists (`sed` matches
  nothing, silently) and every later row re-runs the un-fixed baseline. Snapshot the fixed file with
  `cp` after implementing, restore from that copy, make the mutation ASSERT that it applied, print a
  baseline and a post-restore run, and re-derive any surprising row by hand. Tells of a broken matrix:
  identical red lists across unrelated mutants, and a red set that contradicts reading the code. Record
  rejected findings with their reason so they are not re-litigated.
- **Per-character caption lag, never per-commit.** A commit carries several characters over an audio
  span and the reader waited longest for its first → `end` = `commit_audio_s`, `start` = the previous
  commit's endpoint, `at_i = start + (end-start)(i+0.5)/len(text)`, `lag_i = emit_s - at_i`, with
  `emit_s` on the virtual clock `now = max(now, buffer_end_s) + decode_s`. Two rules the trace's shape
  forces: a FINAL update ends at `buffer_end_s`, not its recorded `commit_audio_s`, because `update()`
  appends `processor.finish()` AFTER `process()` returned that timestamp; and **never derive lag from
  final updates alone** — that collapses every early in-speech commit into one utterance-close event and
  re-measures the VAD policy VAC exists to beat (finals-only reads 4.6× inflated). Qualifier:
  `commit_audio_s` moves BACKWARD on 4 of 180 commits of the whisper-ja-760M trace, max 0.609 s
  (turbo's: 6 of 157, max 0.452 s), so those characters are placed at
  the previous endpoint and their lag is understated by that much. `test_latency.py` grades tiny
  authored timelines, not these recorded quantiles: midpoint placement, empty-update endpoint,
  final buffer end, serial decode carry, backward clamp, utterance reset, unplaced commits,
  provisional span/redraws and empty/singleton/even-sample quantiles. Zero/per-commit-flat lags,
  the wrong final endpoint, lost carry/clamp, upper-middle median, maximum-as-p90 and full-buffer
  provisional placement each redden the corresponding lock; clean twins pass (L-022).
- **L-016 — gitignored bulk corpora stay reachable by a script's runtime `open()`** even where the
  agent must keep them out of context. Construct such a path INSIDE the script rather than naming it on
  a command line, and reach the data through the existing manifests and tooling.

## On-demand commands

```sh
uv run python session_report.py [--log F] [--json] [--source-lang L | --two-way]  # a live session
uv run python tests/eval_latency.py                     # per-stage latency budget, traces only, <1 s
uv run python tests/eval_two_way_settled.py [--json]    # two-way's commit rule vs time-to-SETTLED
uv run python tests/eval_term_census.py [--term T] [--floor N]   # term census + arms, no hardware
uv run python tests/eval_en_pairing.py [--live]         # what a real translator pairs; default <1 s
uv run python tests/eval_lag.py [--json]                # live TGT-behind-SRC lag, trace only, <1 s
uv run python tests/eval_anchor_scenarios.py [--baseline F] [--json]   # anchor scenarios, ~7 s
uv run python tests/build_lag_trace.py [--check]        # rebuild that trace from the transcripts
uv run python tests/eval_backpressure.py                # virtual-clock bounded/drop-free (silero+corpus)
uv run python tests/eval_cer.py                         # 2-engine CER + RTF baseline (models + corpus)
uv run python tests/eval_retention.py [--device D]      # retention CER on the shipped NPU/VAC path
uv run python tests/eval_playback_routing.py [--e2e pinned|probe|two-way] [--asr-device D] [--json]
                                                        # --playback routing, no hw (--e2e probe:
                                                        # + soundfile/pyarrow pins; two-way: soundfile)
uv run --with soundfile==0.14.0 --with pyarrow==26.0.0 python tests/eval_playback_silence.py [--arms ZHNVW]
uv run --with pykakasi==2.3.0 python tests/eval_asr_screen.py --model DIR --device D [--arms A] [--num-beams N]  # GPU screen
uv run python tests/build_caption_trace.py              # raw utterances over all six sections, ~8 min
uv run python tests/build_retention_probe.py            # rebuild the pause-free retention probe
uv run python tests/gen_replay_goldens.py               # regenerate goldens after a pipeline change
uv run python tests/eval_translate_repeat.py [--json F] # what repetition stalls a real turn (~15 min)
uv run python tests/eval_translator_ab.py [--arms M:E[:T] ..] [--json F]  # model × effort × thread latency (~20 min)
uv run python tests/eval_thread_isolation.py            # does a translator thread hold a tool, ~1 min
uv run python tests/eval_cohere_gpu.py [--arms A,B]     # what makes medium's GPU decode faster, 20 min
python3 tests/eval_live_session.py [NAME ...]           # the CLI on the host (run it there), ~6 min
uv run python tests/eval_power_cut.py [--hogs N]        # slow decodes = the laptop's power cut?, 5 min
uv run --with pykakasi==2.3.0 python tests/eval_levels.py [--level best|medium] [--legs L] [--json F]  # ~20 min
uv run --with soundfile python tests/eval_long_form.py [--sections 1,3] [--score]
uv run --with soundfile==0.14.0 --with pyarrow==26.0.0 python tests/fetch_real_clips.py
```

Whisper, NPU and GPU runs need the prelude first (`openvino-accel.md`).
