---
paths:
  - "live_stt.py"
  - "streaming.py"
  - "tests/eval_live_session.py"
---

# Live smoke — agent-covered vs user-only (L-004)

This is the fixed procedure a "**Did not verify (L-004)**" disclaimer points at. Each item names the
`live_stt.py` observable that decides pass/fail. An item's number = its id: a gap = an item an agent covers now.

**Agent-covered, so do not send these to the user:**

- **The shipped CLI on the host = `tests/eval_live_session.py`** (`evidence-artifacts.md`): the host's PipeWire, terminal, NPU, GPU
  and codex login, a virtual microphone. `--list-devices` · `--device N` · one-way + `--two-way` · the saved transcript,
  `-o`, `--no-save`, no file without speech · Ctrl+C inside a sentence + inside sherpa's long decode · a closed window ·
  a killed codex · GPU mode · `--level medium | best` · `--playback` with the default output moved. All pass.
  `Listening` comes 5.7-6.2 s after the start in GPU mode, 8.7 s at `best`, 23.6 s at a first `medium`.
- **The last `TGT` after Ctrl+C is the load-bearing half**: 4 of 7 sessions lost it while Ctrl+C killed the app-server with the
  terminal's process group (`translation-leg.md`). A missing final `TGT`, or `-- translation disabled: codex app-server
  exited` at the foot of a transcript, is that regression, one case apart: a SECOND Ctrl+C forces the stop and leaves the same
  marker ~2 s after the last `SRC`.
- The two-engine replay/CER gates own short-transcript stability, continuous >10 s decode behaviour and the full-file
  narration path; `eval_retention.py` the shipped path's accuracy. Paced production replay owns the 44.722 s / 20 ms-callback
  / decode-RTF 0.20 backpressure case + all 7 short clips, and on real NPU per-update cost both pause-free clips: `drop=0`,
  `forced_trims=0`, audio queue peak 1.000 | 1.240 s of the 8.000 s headroom, longest contiguous decode 1.003 | 1.107 s
  (whisper-ja-760M) = the longest single one, so updates never bunch. The `live` arm replays the machine state that dropped
  audio live (×1.75 decode cost + one 3.53 s blocking span) drop-free under the catch-up rule, and the long-form carry arm
  confirms the reserve with no corpus at all.
- Pure tests own drain-on-shutdown, sentinel landing, stage-failure cancellation and translator degradation;
  `test_shipped_path.py` forks a real pty, closes the master, and asserts exit 0 with both lines in the transcript.

**User-only boundary:** how the delay feels, voices in a real room, the microphone's mute key, a pulled plug, real
headphones, a real call beside live-stt, the memory of a multi-hour soak.

**Setup:** models downloaded; `codex` installed on the PATH of the machine running live-stt; `codex
login` there once for the EN leg (without it: `Translation: unavailable (source-only until it answers, see log)`,
TGT checks N/A). One utterance = speech + a >=0.5 s pause (`VAD_MIN_SILENCE_S`).

## Live-mic pass

2. **Capture + backlog** — `uv run live-stt --save-log`, speak, and KEEP the log
   (`transcripts/<start>.log`). Pass: `SRC n:` lines print; `q=` / `seg=` are absent or brief and
   clear after each utterance; any `drop=N` fails.
   **VALIDATED on a real mic in the slow machine state** (60 min, battery + `low-power`, 534
   captions): no `drop=`, `q=` peak 1.18 s, cleared after each utterance. The 6 sessions
   logged since (5.5 h, two-way + playback among them): no `drop=` either, `q=` peak 3.24 s.
   On a slow machine state (battery, `low-power`) `q=` may climb past 2 s during a long utterance or a runaway
   caption and must clear once it ends, partial captions updating less often meanwhile (catch-up rule + 8 s headroom,
   `asr-pipeline.md` `## Real-time cost`). A `too hot and cut its processor power` line on the screen + in the log
   explains stalls + drops: the laptop's firmware, not a defect (`openvino-accel.md`); on battery in the `low-power`
   profile that warning must stay absent.
   **A drop's evidence = its log, kept from the start**: `backlog peak:` + `caption dropped (…)` lines land in the file while the
   status line stays on screen (the peak log gates on the stream PAIR, L-006), and a bare `uv run python session_report.py`
   attributes every drop increase to the captions bracketing it and to any screened caption inside that gap.
   `2> stt.log` records the same lines, and several runs can share that one file: each stamps `session: <transcript path>`
   when it starts, `-o PATH` included. The peak re-logs whenever the rendered string moves → up to 1/`METER_INTERVAL` = 10
   lines/s written synchronously in the meter thread, unmeasured under a real drop storm.
4. **Latency + endpointing (VAC cadence, NOT the old 0.6 s VAD-segment rule)** — one sentence, then stop.
   Pass: partial text grows on the meter status line *while you are still speaking* (first characters
   ~1.0-1.4 s in), the trailing DIM run being the unconfirmed tail, which may be rewritten between
   ticks while the normal-intensity run never is; then the numbered `SRC n:` line lands after you
   stop — speech past ~8 s also publishes settled pieces as their own lines while you talk, each with
   its own `TGT`; a brief mid-sentence pause does not split it; committed characters are never
   rewritten or duplicated once shown, across piece lines included. On
   `--engine k2v2|parakeet` the old rule still applies: no partials, `SRC n:` ~0.6 s after you stop.
   Cadence measured on the item-2 session's typescript (1,541 distinct partial renders): partial text
   changes every 1.01 s p50 / 1.83 s p90 / 2.94 s max — the 1 s cadence stretched by catch-up on
   `low-power` decodes — and the first partial leads its `SRC` line by 4.46 s p50. Latency feel and
   the never-rewritten criterion stay the user's.
5. **Translation cadence** — Codex up. Pass: each `TGT n:` trails its `SRC n:` by ~2-3 s, shared `n` keeps
   pairs matched. **VALIDATED** on the item-2 session: 533 of 534 translated, p50 2 s / p90 3 s / max 8 s; the one miss
   was a DNS lookup failure in codex's websocket connect at a thread rotation (host `~/.codex/logs_2.sqlite`), the leg
   translating the next caption. Of 29 sessions over 10 min, 25 end on their last `TGT`, 3 in an outage of the uplink, 1 on a
   second Ctrl+C (inferred).
9. **Quiet speech + an empty room (`LeveledVad`)** — **VALIDATED.** Three meetings at p90 −42.6, −40.4 and −39.3 dBFS
   (512-sample window RMS over windows above −70 dBFS; 10-09's shape read −43.8), gain above 1 on 99 % of the windows: 1,021
   captions in 105 min, the first `SRC` 15-17 s after the start stamp, model load included, with speech from the recording's
   first second on. The empty room, 600 s through the laptop's microphone at p50 −54.0 | p90 −52.5 dBFS, gain 16× on every
   window: 0 detector openings, 0 captions, no drop. Phantom captions from an empty room re-open the recogniser
   weight edit (`asr-pipeline.md`).
10. **GPU mode beside a video call** — `uv run live-stt --asr-device GPU --save-log` while the call shows pictures: the
   browser's compositing + video decode share the GPU, unmeasured. Pass: `q=` clears after each utterance; a climbing `q=` or any
   `drop=` → restart in NPU mode, which nothing else on the box contends for. Beside another process's GPU benchmark forced
   decodes stretch 2-7×, turbo's runaway span past the 8 s headroom (`asr-pipeline.md` `## GPU mode`), so a slow or
   dropping GPU session is first a contention question.
11. **Audio playback (`--playback`)** — on the host, in a Zoom call
   (speaker `Same as System`) or a Teams call, app or browser (speaker = the system default
   output), `uv run live-stt --playback --save-audio --save-log`, `--two-way --asr-device GPU` for
   a bilingual call.
   **VALIDATED but for real headphones**: three calls + web seminars, 215 min, 2,278 captions to the end of each,
   no `drop=` in the two that kept a log; the default output moved between two null sinks + back on the host, the
   links following inside 0.7 s, a caption on each.
   Pass: startup prints `Playback: the default output, through pipewire @ <rate> Hz …`; the other
   participants' Japanese publishes `SRC n:` lines and `TGT n:` follows; connect headphones (wired:
   Speaker → Headphones sink, which WirePlumber refuses as the default while the jack is empty; Bluetooth: a bluez sink)
   mid-call and captions continue; the pauses between talkers publish nothing. A quiet participant who starts less than 3 s
   after a loud one can lose a caption or its head (`asr-pipeline.md`, the restart after a silence), not a capture defect;
   `replay.py --playback` re-derives it from the recording. Agent-covered by `tests/eval_playback_routing.py` on a private
   PipeWire 1.4.2 stack, no hardware: device listing, the monitor link, the default-output switch, and the real
   NPU session over both clip sets, 21 plays each, run twice. **The bilingual GPU form too**
   (`--e2e two-way --asr-device GPU`, run twice): the real `live-stt --playback --two-way
   --asr-device GPU --no-translate` over the pinned clips with JFK's English after `cv_long`, 3
   rounds — every play captioned, JFK in English at S0 D0 I0 in 6 of 6 plays, `cv_kana` after it
   back in Japanese, 42 captions, none past a tail, the links following the switch,
   `backlog peak: q=1.52s` with no `drop=`, exit 0. **With `--translate`** (the `gpt-6.1-terra`
   leg): 42 of 42 `SRC` lines translated each, every other pass unchanged, and **translation adds no
   start-up stall**: session peak `q=0.34-0.47s` with it (2 runs), 0.40 s without; first play alone,
   3 s after `Listening`, 0.34-0.81 s (11 runs) against 0.30-0.57 s (11). codex spends no measurable CPU between
   `Listening` and the first decode; without the GPU's cached JIT kernels every arm pays +0.2 s
   alike. On AC in the `performance` profile, host GPU driver 26.40: battery + older
   drivers unmeasured, and a driver update that stales `cache/GPU` is the first suspect if a 5 s
   first decode returns.
12. **Quality level (`--level best`) in the room** — a rehearsal with the microphone + the
   network of the real session: `uv run live-stt --level best --two-way --save-audio --save-log`, 10 min, two
   people, Japanese + English, other heavy programs closed (a power cut stalls every level). Pass: startup prints `Hearing: gpt-6.3-astra via codex app-server`; the status
   line is all dim; `SRC n` + `TGT n` land together ~3-4 s after a pause, in the order of the speech, English
   speech under a Japanese `TGT`; `local=` stays absent or grows by a few per hundred lines. Then switch the
   network off for a minute: every line keeps coming within 12 s, `-- hearing disabled` lands in the
   transcript, and `-- hearing restored` within ~a minute of its return. `session_report.py --two-way` lists the
   pieces the local text stood in for. Agent-covered: a 90 s cut uplink, spoken commands, real-time
   sessions over recorded speech (`levels.md`).
13. **Quality level (`--level medium`) in the room, then beside a video call** — `uv run live-stt --level medium --save-audio
   --save-log`, 10 min of real talk each. Pass: startup prints `Hearing: Cohere Transcribe 2.0 on OpenVINO GPU`; `SRC n` lands within
   ~2 s of a pause and its `TGT` ~2 s later; `local=` stays absent; `q=` + `drop=` as at `local`; the call's
   picture stays smooth.
14. **A silent microphone** — `uv run live-stt --save-log`, then press the microphone mute key for 10 s and
   press it again. Pass: ~3 s after the mute one line `-- the microphone gives no sound at all: is it muted?`, one line
   `-- the sound is back` after it (the desktop's mute switch: both lines, once each, VALIDATED); no such line
   while the room is only quiet, a Bluetooth headset's pauses included. With a USB microphone: pull it out →
   either the captions go on from another input or `-- no audio arrives: …` lands within ~3 s.

**Every `SRC n:` criterion above is the ONE-WAY grammar**, and `--two-way` is default OFF → no marker
can appear without the flag. Under it, an utterance whose language was HELD rather than detected
publishes `SRC n <!>: text` — space, `<!>`, colon, source line only, screen and transcript alike; its
`TGT n:` stays unmarked and no caption is ever withheld. Read that mark as the held-label signal it is,
never as a defect: `session_report.py` counts those utterances as `held`. Buffers under 2 s are
unscored by the duration gate; longer ones can abstain too.

## Soak (1-3 h) — watch at start and end

- **Backlog / drops** — `q=` / `seg=` / `drop=` / `tdrop=` / `tstale=` stay absent (`q=` / `seg=`
  may blip and clear). A standing `q=Ns` means PCM awaits VAD within `AUDIO_HEADROOM_S`=8 s; `seg=N` means completed
  utterances await decode within `SEGMENT_QUEUE_MAX`=8; any `drop=N` means ingestion fell behind — on the
  default engine one blocking span exhausted what the queue had left (<= `VAC_BACKLOG_S` of backlog
  plus the span reaching 8 s) or the catch-up rule stopped holding updates back
  (`asr-pipeline.md` `## Real-time cost`), on sherpa the decode stage backing up past `seg=` — so keep
  the session log and the `script -T` typescript whose `q=` sawtooth times each span;
  `tdrop=N` means translation fell behind. **`tskip=N` is a CONTENT decision, never backpressure** —
  reading it as backlog corrupts the soak result. Wherever the status line is not the reader's, the same
  counters ride stderr as `backlog peak:` HIGH-WATER marks, logged only when a peak moves (a clean run
  logs nothing), which is what makes `--save-log` a usable soak record while the status line keeps
  drawing. A peak never clears → read the LAST such line as the session's worst backlog and its
  timestamp as when that worst arrived.
- **Stale skips** (met live: 25 in one call that lost 22 turns to timeouts; a model over its cap of turns no longer causes them,
  `translation-leg.md`) — after any degrade, read the transcript for
  `-- translation skipped (stale): <n>` lines and the session log for their
  `caption <n> not translated: queued <N> s, over TRANSLATE_MAX_STALENESS_S` twins. They are the
  bound working, not a fault: the leg came back, and captions that waited over
  `TRANSLATE_MAX_STALENESS_S`=15 s went source-only rather than publishing a translation beside
  captions it has nothing to do with. The meter counts them as `tstale=N`, its own field and never
  `tdrop=`/`tskip=` (`translation-leg.md`). Expected shape, from the one live cascade on record: a
  short run of consecutive numbers right after a restore marker, then normal pairs. A stale skip
  OUTSIDE a degrade window is the defect — it would mean ordinary turns are exceeding the bound.
- **Thread rotation** — about every 100 translation turns one `TGT` lands a few seconds slower, then cadence
  resumes with no error. TGT must keep flowing across the bump.
- **Quota** — out of band via `account/rateLimits/read`; expect ~0 % primary-window movement.
- **Memory** (external `ps`/`top`): RSS flat — ring, audio headroom and segment queue are bounded,
  one soxr stream per session, codex `_notes`/`_pending` drain per turn. Steady growth signals a leak.
  The longest live run, 205 min with 1,187 captions, translated every one, lag p50 2 s at its start and 1 s at its end;
  its memory was not read. Held live over the item-2 session: session child 1,951 → 1,957 MB across 60 min, where an
  undrained VAD segment queue grows ~3.8 MB per speech-minute (`asr-pipeline.md`).

**Run `uv run python session_report.py` after any soak** — it re-derives source/target pairing,
lag, disable/restore events, backlog peaks + drop attribution from the saved transcript + log.
Quota, RSS + instantaneous queue clearance remain external live observations. Pass `--two-way`
for a `--two-way` session, or its English lines read as
`declined` captions. Run the soak with `--save-log` to give it the counters; the
status line keeps drawing, so the record costs the soak no screen output — not zero work, which no
live run has measured (item 2).

TGT stopping while SRC continues is the sanctioned source-only degrade (D-009); the transcript marker names
which trigger fired, and a `-- translation restored: codex app-server probed|respawned` marker below
it means the leg came back and names the arm (`translation-leg.md`). One caption's TGT arriving ~5-6 s
late right after a disable marker is that recovery working, not a stall. **The probe arm is now
live-validated** — it fired on 2026-09-18 and restored the leg on attempt 1, 6 s from disable to
restore — so the shape to expect below a restore marker is a few `-- translation skipped (stale): <n>`
lines for the captions that waited out the outage, then paired SRC/TGT again.
