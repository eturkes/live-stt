# live-stt — deferral queue

The funding menu, read on demand. Unattached → `.agent/spec.md` stays the sole attached state, and
its `Tasks` = one open `- [ ]` row per row below, same rank and title, then the pointer here. Rank =
funding order. Acceptance is written at deferral time while the evidence is fresh, and the funded row
is that unit's whole contract (`assurance-posture.md`). A `steered/maintain.md` Queue body names
the rows it funds, and the `auto/maintain.md` Queue body funds every row in rank order; closing a
row deletes it from this file and from `.agent/spec.md`'s `Tasks` in one
commit. `tests/test_law_consistency.py` locks that pairing and rejects naming a row by `rank N`
anywhere else, since a rank retargets onto a different unit the moment an earlier row dies.

1. **Live-mic validation pass** — user-only (L-004): M14's `_respawn` arm, the degrade marker and
   the SIGHUP shutdown have never met a mic (`_probe` has); standing debt = `live-smoke.md` items 1,
   3, 4 (latency feel), 7 (Ctrl+C mid-decode), 8 (`-o`), 9 (quiet far speech + empty room), 10 (GPU
   mode), 11 (`--playback` in a real call) and a multi-hour soak. No tier applies: the row ships
   nothing, and a defect it finds becomes its own row with its own tier.
   **Accept:** the user runs `live-smoke.md` and reports; each item lands verified or defective.

2. **Playback leveling across digital silence** — `--playback` hears EXACT zeros whenever nothing
   plays, and `LeveledVad` admits no window <= `VAD_LEVEL_FLOOR_DBFS`, so its 10 s history never
   ages and a quiet talker after a loud one is heard at the loud one's gain 1.0: live, 5 quiet CV
   clips (speech p90 −37..−43 dBFS) between loud ones with 10 s zero gaps, 3 plays each — cv489 lost
   whole, cv894 lost `先月`, cv904 gained `はい。`; loud clips kept every caption, none landing past a clip's 4 s tail. Every arm tried
   trades quiet against loud (`asr-pipeline.md`); `LeveledVad` is a user ruling → the fix
   needs the user's ruling first. Tier `kernel` (decode-quality mechanism, no downstream re-check).
   **Re-open condition (user ruling):** a real call recorded with `--save-audio` (`live-smoke.md`
   item 11) holds digital-silence runs between talkers (exact zeros at capture; ~−240 dBFS
   decoded from the Opus recording) — the regime this row fixes; until then the row
   waits, unfunded.
   **Accept:** a playback-mode-only change (mic path byte-identical by construction: the replay
   goldens and retention CER 0.0532 unmoved) recovers cv489, cv894 and cv904 in
   `tests/eval_playback_silence.py`'s shipped arm with no loud clip losing a character against
   today's shipped arm, confirmed by one `tests/eval_playback_routing.py --e2e probe` and one
   `--e2e pinned` run; the user rules the shape before it ships.

3. **Python 3.15 interpreter** — `.python-version` pins `3.14` while CPython 3.15 is the latest
   release: onnxruntime publishes no cp315 wheel at its latest release (1.32.0); sherpa-onnx only from 2.0, a major
   version past the lock's 1.13. Tier `data`: the full gate re-checks the
   interpreter at every commit, the whisper replay goldens and retention CER on demand.
   **Accept:** every package in `uv.lock` resolves a cp315 wheel → `.python-version` 3.15, `.venv`
   re-synced, `tests/fetch_fleurs_parallel.py` rerun so its Python stamp re-qualifies on a
   byte-identical rebuild, the full gate green under the accelerator prelude with zero skips,
   retention CER 0.0532 re-derived on the NPU.

4. **Export recipe at the latest transformers** — `models/README.md`'s whisper-ja-760M export pins
   `transformers==4.57.6` under Python 3.15. optimum-intel 2.4.1 (the latest) caps
   `transformers<5.16` against transformers 5.27.1; under optimum-intel 2.2.0's cap (`<5.6`) the
   newest admitted, 5.5.4, exported a model whose retention hypothesis differs from the shipped
   weights' by one inserted `。` (CER 0.0532 either way). The pinned recipe decodes
   byte-identically to the shipped weights on 150 + 150 FLEURS clips and on retention. Tier `data`:
   the export serves no run until its decode compares byte-identical to the shipped weights'.
   **Accept:** an optimum-intel release admitting the latest transformers moves `transformers==`
   once an export under the moved pin into scratch, run through
   `tests/eval_asr_screen.py --arms fleurs,retention --device NPU` (private `OPENVINO_CACHE_DIR`),
   decodes every hypothesis byte-identically to the shipped weights; any differing hypothesis → a
   re-export ruling for the user with the D-016 JA legs re-measured.

5. **Cloud hearing beside the local recogniser** — the Medium + Best levels of D-009, unbuilt; evidence =
   `asr-pipeline.md` `## Cloud hearing`. Shape for both, told to the user: the local recogniser keeps the
   live partials + takes over on any cloud failure; each settled piece's audio goes to the level's hearer.
   **Best** = `gpt-6.3-astra` hears + translates (one turn returns both lines), Japanese and English in
   one session. **Medium's hearer is open:** Cohere Transcribe 2.0 on this machine (free, no cloud; 28 %
   nearer to astra than 760M on the one recording run; needs an OpenVINO port) | astra at the standard
   service tier (half of `priority`'s usage; the user holds astra to Best → his pick alone) | a paid
   Gemini key (loses continuous speech to 760M, API prices → weak). Tier `kernel` (decides what is
   published).
   **Owed checks, in order:** (a) `gemini-4-live-translate`, speech in → English out, against terra on
   public audio: quality, delay, price (user request); (b) whether codex's realtime voice over WebRTC
   (`thread/realtime/start`) runs on a ChatGPT login (user request); (c) astra's delay at the standard
   tier, 10-20 public clips; (d) Cohere Transcribe 2.0 on Google Colab over FLEURS-ja 150, retention,
   long-form + the user's kept spans; (e) astra against terra on translation, blind; (f) astra on English
   speech. Then the user picks Medium's hearer.
   **Accept, per level built:** a default-off flag; with it off the process is byte-identical in behaviour
   (replay goldens + suite); on, over the long-form sections through the real worker and app-server: a
   `TGT` per `SRC`, reading-level CER of the heard Japanese within 0.005 of that hearer's clip record
   (astra 0.0412), piece settled → `TGT` p50 <= 4 s, p90 <= 6 s; English under `--two-way` heard no worse
   than turbo (FLEURS-en 0.0247 whole clip); a cut uplink (`translation-leg.md`'s network-namespace
   recipe) loses no `SRC` line and falls back within one turn timeout; every failure path locked by a
   red-first test; README + `live-smoke.md` name the flag, a rehearsal on the real mic + room included.
   Medium ships only where its hearer beats 760M at reading level on both continuous legs, or stands at
   least 25 % nearer to astra's transcripts over the user's kept spans.

6. **Beam search on the GPU** — openvino-genai decodes `num_beams=2` on the GPU from 2026.5.0,
   timestamps on and off (invocation alone; the NPU still raises, and `repetition_penalty` is forbidden
   beside beams), so GPU mode's one refused lever can be measured (`asr-pipeline.md` `## GPU mode`).
   Loads the GPU → at a time
   the user names. Tier `data` (a screen; shipping it = the same row's verdict).
   **Accept:** `tests/eval_asr_screen.py`'s Japanese legs + `envac` on the GPU with `num_beams` 2 and 4
   against greedy, whisper-ja-760M and turbo, loops counted (`caption_defect`), since beams drop the
   repetition penalty: beams ship in GPU mode only on a reading-level win on both continuous legs with no
   loop more and update p90 inside the 1 s cadence, else refused with the numbers.
