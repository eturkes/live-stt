# live-stt

Real-time Japanese speech-to-text + English translation. **No API keys.**

- **Speech recognition** runs on this computer by default: [silero VAD](https://github.com/snakers4/silero-vad) controls a streaming decode of [Whisper](https://github.com/openai/whisper) on the Intel NPU through OpenVINO: the Japanese-tuned whisper-ja-760M (INT8) for Japanese, and large-v3-turbo (INT8) for English. [GPU mode](#gpu-mode) runs the same models on the Intel GPU, faster and a little more accurate. Japanese appears on the status line while you are still speaking. The [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) CPU engines stay available with `--engine`.
- **Translation** rides a ChatGPT/Codex subscription via a persistent `codex app-server` subprocess (`gpt-6.1-terra`, no extra cost). Without it, the tool shows the source lines only.
- **Quality level.** The text above describes the default level, `local`. At `--level medium`, a larger model on the Intel GPU hears your speech again and writes the source line. At `--level best`, a stronger model on the same subscription hears your audio and writes both lines. See [Quality levels](#quality-levels).

On the measured NPU clip, the first dim preview trails your voice by a median of 1.2 s. Settled text trails it by a median of 2.4 s. The numbered `SRC n:` line lands when you stop, and its `TGT n:` line follows. In live sessions the translation took a median of 2 to 3 s. When you speak for longer than about 8 s, live-stt does not wait for you to stop. It publishes each settled part of the speech as its own numbered line, with its own translation. The sherpa engines show no partial text: they wait for the pause, then print `SRC n:` about 0.6 s after you stop.

## Requirements

- Python ≥ 3.11. `uv sync --locked` reproduces the exact qualified resolution
  (currently CPython 3.14.10).
- A working microphone. To caption the audio that the computer plays instead, live-stt needs PipeWire with its ALSA plugin. See [Audio playback](#audio-playback).
- An OpenVINO device for the default Whisper engine. `uv sync` installs
  OpenVINO 2026.5.1 as a hard dependency. A later minor version must pass the
  project's NPU and GPU tests first. The default device is the Intel NPU. To use
  the Intel GPU, pass `--asr-device GPU` (see [GPU mode](#gpu-mode)). OpenVINO ships
  wheels only for CPython 3.11 to 3.15 on macOS arm64, Linux x86_64 and
  aarch64, and Windows amd64. If `PYTHONPATH` names a different OpenVINO
  build, that entry hides the installed package. Depending on that build, the
  OpenVINO import then fails with a message that does not name `PYTHONPATH`, or
  it loads the other build without a warning. If `LD_LIBRARY_PATH` holds an
  OpenVINO build at the installed version, that build's GenAI and tokenizers
  libraries load in place of the installed ones. On Linux, `live-stt` removes
  both kinds of entry from its own session. Other commands, such as `replay.py`,
  need those entries removed first. The committed `.envrc` does this when direnv
  is active.
- On Linux, the NPU needs the Intel NPU driver and an NPU compiler that works
  with the Whisper models. A compiler can compile them and then fail every
  decode. On the development machine, the compilers of NPU driver 1.39.1 and of
  OpenVINO 2026.5.0 fail this way. The compiler of NPU driver 1.38 works, also
  with driver 1.39.1. The compiler of OpenVINO 2026.5.1 works too. Test a new
  compiler on an empty model cache, because a cached model hides the compiler.
  The notes in `models/README.md` explain why the compiled NPU models are
  read-only.
- PortAudio system library for `sounddevice`:
  - Debian/Ubuntu: `sudo apt install libportaudio2`
  - Fedora/openSUSE: `sudo dnf install portaudio` / `sudo zypper install portaudio`
  - macOS: `brew install portaudio`
- ~790 MB of model weights in `models/` for the default engine (one-time
  download, see below). Each sherpa fallback engine adds its own weights, and
  needs `sherpa-onnx` + `sherpa-onnx-core` ≥ 1.13.4.
- *Optional, for translation:* [codex CLI](https://github.com/openai/codex) ≥ 0.179 on the `PATH` of the machine and environment that runs live-stt, authenticated against a ChatGPT plan entitled to `gpt-6.1-terra` (`codex login` / `codex login --device-auth`)

## Setup

```sh
uv sync --locked         # install the exact qualified Python deps, OpenVINO included
                         # then download model weights: see models/README.md
codex login              # optional: enable the EN leg
```

### One tree, two environments

The working tree is shared between the host OS, where live-mic sessions run (the mic and the lowest latency live there), and a dev container, where development and testing happen. Python venvs hard-code absolute paths and each side sees the tree at a different one, so each side keeps its own venv: `.venv` in the container (uv's default), `.venv-host` on the host. The committed `.envrc` exports `UV_PROJECT_ENVIRONMENT` to match. Run `direnv allow` on each machine, and again after the file changes. In shells without direnv, export the variable yourself before you run `uv`. For commands other than `live-stt`, also remove the OpenVINO search-path entries described above.

The EN leg is environment-local too: live-stt resolves `codex` from its own process `PATH`. For a host live-mic session, install the CLI and run `codex login` from the host; a container-only install or login does not enable translation on the host.

## Usage

```sh
uv run live-stt                   # transcribe + translate
uv run python live_stt.py         # equivalent
```

Startup prints the translation status: `Translation: gpt-6.1-terra via codex app-server` (a ~3 s warm-up turn runs first), `unavailable (source-only until it answers, see log)`, `unavailable (source-only, see log)` when `codex` is not installed, or `disabled (--no-translate)`.

### CLI

| Flag | Default | Description |
|---|---|---|
| `--engine {k2v2,parakeet,whisper}` | `whisper` | STT model (see `models/README.md`). `whisper` streams partial text; the sherpa engines decode each closed utterance. Rationale: `.claude/rules/asr-pipeline.md` D-016 (default), D-010 (sherpa pair) |
| `--level {local,medium,best}` | `local` | Quality level. `medium` gives each settled piece of speech to a larger model on the GPU. `best` sends its audio to a stronger model in the cloud. See [Quality levels](#quality-levels). |
| `--asr-device {NPU,GPU}` | `NPU` | Device for speech recognition. `GPU` is faster and uses more power. Use it when live-stt is the only task on the computer. See [GPU mode](#gpu-mode). |
| `--context TEXT` | empty | Japanese topic line for this session. Name anything that must be spelled correctly. The tool trusts these terms at once and keeps them for the whole run. It also learns recurring terms from its own captions, and gives both to the translator. Everything is forgotten when the session ends. |
| `--two-way` | off | Translate in both directions, Japanese to English and English to Japanese. live-stt detects the language of each utterance. Do not use `--source-lang` or a sherpa engine with this option. See [Two-way translation](#two-way-translation-ja-and-en). |
| `--source-lang {ja,en}` | `ja` | Spoken language. `en` transcribes English directly and retires the Japanese-only caption screen. `en` is transcribe-only, because the translation leg goes from Japanese to English. |
| `--no-translate` | off | Transcribe only (skip Codex translation) |
| `-o`, `--output FILE` | new file in `transcripts/` | Append lines to this file instead of the session file |
| `--no-save` | off | Do not save the transcript to disk (conflicts with `-o`) |
| `--save-audio` | off | Also save the captured audio as an Opus file in `transcripts/`. See [Saved audio](#saved-audio). |
| `--save-log` | off | Write warnings and diagnostics to a log file in `transcripts/` instead of to the terminal. See [Saved log](#saved-log). |
| `--playback` | off | Caption the audio that this computer plays, for example a Zoom call, instead of the microphone. Do not use `--device` with this option. See [Audio playback](#audio-playback). |
| `--device N` | system default | Input device index (see `--list-devices`) |
| `--list-devices` | off | Print audio devices and exit |

### Audio playback

Use `--playback` to caption the audio that the computer plays, for example the other people in a Zoom call. live-stt then records the default output, which is the audio that you hear, instead of the microphone. Startup prints:

```
Playback: the default output, through pipewire @ 44100 Hz (decoding locally at 16000 Hz)
```

live-stt follows the default output. When the default output changes during the session, for example when you connect headphones, live-stt records the new output. Set the call application to play through the system default output. In Zoom, select `Same as System` as the speaker. In Microsoft Teams, in the desktop app or in a web browser, open **Settings** > **Devices**. Under **Audio settings**, select the speaker that is the system default output, or the entry named `Default` when Teams shows one. A call in a web browser plays through the browser, and live-stt records it like any other application. If the application plays through a different output, live-stt records no speech.

The computer plays complete silence between sounds. live-stt adapts its speech detection to the level of the last 3 seconds of sound, and the complete silence does not count as sound. Therefore, in playback mode, the first sound after 3 seconds of silence starts the speech detection again. A quiet talker who speaks after such a pause gets captions, also when the talker before was much louder. In a test with 30 quiet recordings between loud ones, the character error rate of the quiet recordings fell from 30% to 8%, and none of the loud recordings got worse. When a quiet talker starts less than 3 seconds after a louder one, that talker can still lose a caption or its first words.

Every sound that the computer plays goes to the recognizer, for example notification sounds and music. Your own voice is not in the playback, because the call does not play your voice back to you. Only one live-stt session can run at a time, so a session captions either the microphone or the playback.

`--playback` needs PipeWire and its ALSA plugin (`pipewire-alsa` on most distributions). live-stt opens the PortAudio input device named `pipewire` and tells PipeWire to record the default output. If PortAudio lists no such device, live-stt stops with an error before it loads the model. `--device` selects a microphone, so live-stt rejects `--device` together with `--playback`.

Get the consent of the other people in the call before you save its transcript or its audio.

### Saved transcripts

live-stt saves every session by default. It writes one file per run to `transcripts/`, named by the start time, and prints that path at startup:

```
Transcript: /home/you/Projects/live-stt/transcripts/2026-08-31T13-40-55.txt

[2026-08-31T13:40:58+09:00] SRC 1: 今日はいい天気ですね
[2026-08-31T13:41:00+09:00] TGT 1: The weather is nice today.
```

Each line holds an ISO-8601 timestamp and the same `n` as the terminal line, so SRC and TGT pairs stay matched. Under `--two-way`, a source line can also carry the held-label marker `<!>`. One file per run keeps that numbering unambiguous. Every line is flushed as it lands, so a killed session keeps what it already transcribed. The file is created with the first transcribed line, so a session that decodes nothing leaves no file behind.

If the translation leg stops, live-stt writes one marker line and names the cause. If the app-server exits, live-stt starts a new one on the next caption and marks that too:

```
[2026-08-31T13:52:07+09:00] -- translation disabled: codex app-server exited
[2026-08-31T13:52:13+09:00] -- translation restored: codex app-server respawned (attempt 1)
```

A marker holds `--` in place of the number. SRC lines continue after it. If the translation did not start at all, the marker says `it did not start`, and live-stt keeps trying. The transcript is the record that outlives the terminal, so read the markers to see why the TGT lines stopped and whether they came back.

live-stt also skips a translation that waited too long. A caption that sits in the queue for more than 15 seconds gets no `TGT` line. The transcript holds this marker instead:

```
[2026-08-31T13:52:15+09:00] -- translation skipped (stale): 42
```

The number is the caption number. A late translation is worse than none, because it prints beside newer captions and reads as a translation of them. This marker appears most often just after the leg comes back, for the captions you spoke while it was down.

`transcripts/` is gitignored. To write somewhere else, use `-o FILE`. To keep a session off disk, use `--no-save`.

Only your user account can read the session files. live-stt creates `transcripts/` with mode 0700 and each transcript, audio file and log with mode 0600. A file that already exists, such as an earlier `-o` file, keeps its mode. If you have files from earlier versions, make them private with `chmod -R go= transcripts`.

### Saved audio

Use `--save-audio` to keep the captured audio of a session: the microphone, or with `--playback` the audio that the computer plays. live-stt then writes an Ogg Opus file to `transcripts/`, with the same start-time name as the default transcript, and prints its path at startup:

```
Audio: /home/you/Projects/live-stt/transcripts/2026-08-31T13-40-55.opus
```

The file holds 16 kHz mono audio, which is the rate the recognizer uses, compressed with the lossy Opus codec at about 30 kbit/s. It uses about 13 MB per hour of session. Any media player can play it. It holds all captured audio, including audio that the recognizer had to drop under load. It is created with the first audio block. If the session ends abruptly, the file stays playable but loses about its last second. The audio always goes to `transcripts/`, also with `-o` or `--no-save`, because `-o` appends to an existing file and an audio file cannot be appended to.

To replay a saved session through the recognizer offline, use `replay.py`:

```sh
uv run python replay.py transcripts/2026-08-31T13-40-55.opus --engine whisper
```

Add `--playback` when the recording comes from a `--playback` session. The replay then detects speech as that mode does.

The replay does not reproduce the live captions exactly, because the live run timed its decodes against the real clock. The Opus codec also changes the audio slightly, so the captions can differ in places even without that timing effect. `replay.py` also reads WAV files.

Speech of other people is in the file too. Get their consent before you save audio of a meeting.

### Saved log

Use `--save-log` to keep the warnings and diagnostics of a session. live-stt then writes a log file to `transcripts/`, with the same start-time name as the default transcript, and prints its path at startup:

```
Log: /home/you/Projects/live-stt/transcripts/2026-08-31T13-40-55.log
```

The log starts when the session starts. From that point until live-stt exits, warnings go to the log and not to the terminal. The status line and the captions stay on the terminal. The few messages that explain why captions stop appear on both. See [Messages on the screen](#messages-on-the-screen). An error that occurs before the session starts, for example a missing model, still goes to the terminal. If live-stt stops because of an error during the session, the error is at the end of the log.

The log holds the backlog counters (`backlog peak:`), each caption that the screen refused, and the reason when translation stops. `session_report.py` reads it. See [Session report](#session-report). The log always goes to `transcripts/`, also with `-o` or `--no-save`.

`--save-log` replaces `uv run live-stt 2> FILE`. The redirect still works, but only `--save-log` gives the log the same name as the transcript and the audio.

## How it works

### Audio → JA pipeline (level `local`, all on this computer)

1. **Capture.** `sounddevice` records the microphone, or with `--playback` the default output through PipeWire, at the device's native rate; each block is resampled to 16 kHz by a band-limited streaming resampler (`soxr`) that keeps its filter state from block to block, and enters a queue capped at 8 seconds of PCM, independent of callback block size.
2. **Endpoint.** Capture drains into silero VAD, which splits speech on ≥0.5 s silences. silero misses quiet speech that Whisper still transcribes, so silero hears a boosted copy of each window. The gain lifts the loud part of the last 3 s toward -25 dBFS, with a limit of 16x. Loud input keeps a gain of 1. With `--playback`, the first sound after 3 s of silence starts the detection and its level history again (`VAD_RESTART_S`). A quiet 44-minute meeting, replayed through live-stt, published 11,292 characters instead of 753. Whisper alone hears about 12,300 characters in that audio. Every fed sample also lands in a 60 s `RingBuffer` with absolute indexing. The ring, the recognizer and saved audio get the raw samples, never the boosted copy.
3. **Re-slice.** silero opens segments 0.2-0.7 s late, clipping leading syllables. Both engine paths re-slice from the ring with 0.4 s pre-pad (`VAD_PRE_PAD_S`) to recover the lead-in. The sherpa path then copies each closed segment into an 8-segment queue; the whisper path has no such queue.
4. **Decode.** On `--engine whisper`, silero controls one growing buffer instead of closing segments. Speech-start opens the buffer, each further second of audio re-decodes the whole of it, and a character is committed once two consecutive decodes agree on it (LocalAgreement-2, `VAC_CHUNK_S`). The status line shows the whole latest decode: committed text in normal intensity, plus the part LocalAgreement-2 still withholds, dimmed. The dim part can change; the normal part never does. When a later decode spells already settled text differently, live-stt aligns the two, which removes most repeated or skipped settled characters. If a decode rewrites most of the last 24 settled characters, live-stt moves the boundary only after the next decode agrees, or when the utterance ends. When a later decode repeats the end of the settled text, live-stt skips that repeat. It keeps the repeat if the decode writes it twice, or if the decode that settled the text heard it next. A few ambiguous or heavy rewrites can still repeat or skip some characters. Showing it cut the wait to SEE a character from 2.353 s to 1.237 s (median) and from 6.402 s to 2.476 s (maximum). This costs no compute, because the decode had already produced that text. The wait for the settled form of a character does not change. The dim text is a preview: on the measured clip 90 of 180 decodes rewrote part of it. The numbered `SRC n:` lines carry the committed text only. Once the buffer passes 8 s, each trim releases settled text, and live-stt publishes that text at once as its own line and translation turn. The rest follows when the utterance ends. Whisper sometimes writes the phrase before a trim twice, once on each side of the cut. live-stt then decodes the audio before the cut once more and keeps the first copy only if that audio holds the phrase. On 182 s of pause-free speech, this cut the median wait from a spoken character to its numbered line from 13.2 s to 5.7 s, and the maximum from 33.5 s to 10.3 s. The buffer is trimmed against fully-decoded spans (`VAC_TRIM_S`), which capped it at 9.3 s on the measured clips. Decode RTF is 0.56-0.69 on the NPU and about 0.29 on the GPU. The sherpa engines instead decode each closed VAD segment in one pass (RTF ≈ 0.05 on 8 cores) and emit no partial text.

   The two paths hold the real-time line differently. On the sherpa engines a separate feeder keeps capture and VAD running through each decode. The whisper path has no such feeder: it waits for every decode, and capture collects in an 8 s queue meanwhile. Two rules keep that queue from overflowing. First, when a decode takes longer than the 1 s update interval, the next update waits until the queue holds 0.5 s or less (`VAC_BACKLOG_S`). That update then decodes all the audio that arrived, so a slow machine updates the caption less often instead of falling behind. Second, the 8 s queue outlasts the longest single wait: an update followed at once by the final decode, or a runaway decode. On a laptop running on battery in low-power mode, these waits took up to 1.4 s per update and 3.5 s for one runaway. With the old 2 s queue and no catch-up rule, that session lost about 10 s of speech. Measured on the NPU in normal conditions, the longest single wait was 1.107 s over 182 s of pause-free speech. Sustained overload shows as `seg=` (sherpa only), then `q=` and `drop=` on the meter.

   To record the evidence of a drop, run every session with `--save-log`. Keep the log. The meter writes its `backlog peak:` counters to the log whenever the log is not your terminal. The status line keeps drawing, so the log does not hide it. Then run `uv run python session_report.py`. It shows each drop with the captions around it, and any caption the screen refused in that gap.
5. **Screen.** A caption the recognizer invented is dropped before anything else sees it. See the next section.
6. **Emit.** `SRC n:` prints immediately; the text is queued for translation.

### Captions the recognizer invented

The recognizer is pinned to Japanese. Audio that it cannot account for therefore still comes back as Japanese text. It arrives in two shapes.

The first shape is a loop: one short unit, repeated until the model reaches its own length limit. One English test clip reproduced the loop. Synthetic silence, noise and hum reproduced hallucinated phrases, but not the loop. One live caption reached 714 characters against a caption median of 19. Across four live sessions the loops were 15-31 % of every Japanese character printed, which scrolls the conversation out of the terminal. The second shape is spoken English, transcribed as English.

Two defences apply, in order:

- **Decode.** Every decode carries `ASR_REPETITION_PENALTY`. This is the only repetition control that the NPU honors. It accepts `no_repeat_ngram_size` and then ignores it silently. On an English clip the penalty cuts a 528-character loop to zero, and it costs 3 substitutions in 1166 characters of the retention corpus.
- **Publication.** A caption that still shows a defect is dropped whole. When a trim or the end of an utterance releases several recognizer segments at once, live-stt checks each segment alone. It drops a defective segment and publishes the clean segments around it as one line, and that line must also pass the check as a whole. The tool does not print a dropped caption, save it, number it, or translate it. It keeps its line numbers dense, so `SRC 7` is always the seventh caption you spoke. One warning names the reason, and the meter counts the caption as `skip=`.

A caption is dropped when either rule matches:

- 40 or more of its characters are one unit of at most 13 characters, repeated back to back.
- It was recognized as Japanese, and its Latin letters outnumber its Japanese characters by more than `CAPTION_LATIN_RATIO` to 1. Under `--two-way`, a caption recognized as English skips this rule.

In 1073 live captions, the rules drop 46: 29 for repetition and 17 for Latin letters, or 4.3 %. The smallest dropped repetition spans 48 characters, and the longest surviving repetition spans 36. A name in Latin letters can outnumber the Japanese around it: at 1 to 1 the second rule reads `Discordで送ります。` as English. Among the captions with more Latin letters than Japanese characters, the 17 that the rule drops have a Japanese share below 0.16. The 6 Japanese captions with loanwords have a share above 0.27. These shares count Japanese characters and Latin letters only.

### Long speech and long sessions

Silero's 20 s `max_speech_duration` is a soft endpointing hint, not a hard cut: pause-free speech can remain one VAD segment beyond it. Offline decoders drop content wholesale once a single segment passes roughly 15-20 s, so each engine path bounds what it hands the model.

The sherpa engines bound it after the fact. Segments up to 10 s keep the ordinary one-pass decode path. Longer segments are split internally into balanced ~2 s views, with each cut moved to a nearby low-energy window and 0.18 s of overlap protecting cut phonemes. Exact text overlap is removed, then the merged result is emitted as one `SRC n:` line, so internal chunking does not create extra user-visible utterances. Capture and VAD feeding continue while those views decode sequentially. Up to 8 s of captured PCM can wait for VAD and up to 8 completed segments can wait for decode; sustained overload remains visible through `seg=`, `q=`, and `drop=`.

The whisper path bounds it by construction and never uses that splitter: the streaming buffer is trimmed against fully-decoded spans as it goes, so the model always sees a bounded buffer rather than one long closed segment.

The regression suite covers three distinct long-form shapes:

- A 44.7 s genuinely continuous stressor forces the chunked path and CER-gates both engines. The same audio, paced as 20 ms callbacks with decode RTF 0.20, remains drop-free through the two-stage worker.
- The shipped whisper path is paced on real NPU decode costs, one per streaming update, recorded from both pause-free clips. Both replays drop nothing: the queue peaks at 1.000 s on the 44.7 s clip and 1.240 s on the 182 s clip, within the 8 s headroom, and no trim discards un-emitted audio. The first drop comes when every decode is slowed by 6x and 4x, respectively. A third replay reproduces the battery session: every decode slowed by 1.75x plus one 3.53 s runaway. Both clips drop nothing, with queue peaks of 4.040 s and 4.260 s, respectively.
- A 14:08 narration in six pinned sections feeds each full file through production replay. The six sections give 213 natural VAD segments, and the longest pre-padded segment of any of them is 9.686 s. The corpus therefore validates long-session ingestion and endpointing, but not the >10 s chunker.

Deterministic coverage now reaches 182 s of pause-free audio on the shipped path and 44.7 s on the sherpa path. A VAD segment that outlives the 60 s ring stays outside the tested envelope. `tests/eval_live_session.py` starts the program in a real terminal with a virtual microphone. It covers the main options, both languages, all levels, `Ctrl+C`, and a closed window. A person must still check the delay, a real room, real headphones, and a session of several hours. That procedure is in `.claude/rules/live-smoke.md`.

### JA → EN leg (Codex subscription)

`CodexTranslator` spawns `codex app-server` and speaks newline-delimited JSON-RPC over stdio: one active thread for Japanese to English (`ephemeral`, isolated, read-only sandbox, approvals denied), replaced when the glossary changes or after 100 turns. Each published piece of speech gets one `turn/start`. Turns are sequential, so TGT lines keep SRC order. An isolated thread holds the translator's instructions, the glossary and the captions, and nothing else. It cannot reach a tool, an MCP server from your Codex configuration, or your `~/.codex/AGENTS.md`. This matters because the captions carry the words of every person that the microphone hears. The server must confirm the isolation. Without that confirmation, live-stt sends it no caption. Each thread also asks for Codex's "Fast" service tier (`serviceTier: "priority"`, 1.5x speed at higher quota burn), so live-stt gets it without changing your global `~/.codex/config.toml`; the server echoes the tier it applied, and a tier it does not recognize is dropped silently, so a mismatch logs one warning and translation continues at the account default. The translator role is pinned via `developerInstructions`, which outranks imperatives inside the speech being translated (injection-resistant: "delete all files" gets translated, not obeyed). Two of those instructions target defects measured on clinical Japanese: Japanese brand-name drugs come back as the international generic (プレドニン as prednisolone, not the different molecule "prednisone") with the dose and schedule untouched, and the English never invents a patient's sex the Japanese did not state.

The translator declines a repeated caption independently, as a backstop to the publication screen above. Such a caption makes the model generate without ever stopping: a run of one character never finished a turn at 120 characters, while 480 characters of real speech took 7 s. The rule is repetition, not length, and it is the same rule and the same threshold. One warning names the reason, and the meter counts the caption as `tskip=`. On the shipped path the screen drops those captions first, so `tskip=` stays at 0 unless a caption reaches the queue by another route.

Degradation, in order:

- codex CLI missing or older than 0.179 → the whole session runs source-only.
- The app-server does not start for another reason, for example a missing network → the session starts source-only. live-stt tries again on the next captions.
- A caption that repeats one short unit for 40 characters or more → not translated, and no failure is counted.
- OpenAI limits how many turns per minute each model accepts. If `gpt-6.1-terra` refuses a caption, `gpt-6-luna` translates that caption at once. The log names the first refusal and, at the end, their number.
- A turn exceeds 15 s → it is aborted and skipped. After 3 consecutive failures, translation stops. The next caption probes a fresh thread on the same app-server.
- The app-server exits or its output pipe fails → the next caption closes it and starts a new one.
- A successful probe or new-server handshake costs that caption about 2 to 6 s. Closing an unresponsive server can add 5 s before it is killed. A failed attempt doubles the wait before the next one, up to 60 s. live-stt keeps trying for the whole session, so the translation returns by itself after a network outage of any length. If the `codex` program is no longer there, recovery ends at once and the session stays source-only.
- Backlog over 50 utterances → oldest dropped.
- The thread is rotated every 100 turns to keep the cached prompt prefix small.

### Two-way translation (JA and EN)

`--two-way` translates in both directions. The flag is off by default. The one-way Japanese-to-English path does not change.

A standalone ECAPA language detector scores each utterance while you speak it. It runs on the CPU through ONNX Runtime, beside whisper on the NPU or the GPU. The detector gives the settled label to whisper as an explicit language token, and the same label picks the translation direction. live-stt never reads the direction off the text. Whisper decodes fluent text in the language you give it, so a wrong token erases the evidence.

Under the flag, a caption stays wholly dim until the detector accepts a label. The tool commits nothing before that point. No caption is ever withheld. An utterance that never accepts publishes under the label the run holds, and its source line carries a marker:

```
[2026-09-16T10:12:04+09:00] SRC 13 <!>: はい
[2026-09-16T10:12:05+09:00] TGT 13: Yes.
```

`<!>` means the label was held, not detected. The `TGT` line stays unmarked. A run starts on the source language and holds its last accepted label.

The app-server keeps one thread per direction. Each thread holds its own instructions, its own dialogue history and its own glossary snapshot, because one thread would mix the two directions. The reverse thread opens on the first utterance in that direction, so a session in one language pays nothing for the other. The same glossary rides both threads, rendered in the direction of each one. The reverse brief lists only the terms that already have an English rendering, because an unpaired term has no English key. The reverse instructions mirror the two clinical rules above. Those two rules are measured for Japanese to English only.

Failure scope follows ownership. One app-server is behind both directions, so its exit disables both. A poisoned or stalled turn replaces only the thread of its own direction.

live-stt rejects two invocations at parse time:

- `--two-way` with `--source-lang`: `--source-lang` pins every utterance, and `--two-way` decides per utterance.
- `--two-way` with `--engine k2v2` or `--engine parakeet`: both sherpa models are Japanese-only.

### Quality levels

`--level` selects who hears your speech.

| | `local` (default) | `medium` | `best` |
|---|---|---|---|
| Writes the source line | Whisper on the Intel NPU | Cohere Transcribe 2.0 on the Intel GPU | `gpt-6.3-astra` in the cloud |
| Translates it | `gpt-6.1-terra` | `gpt-6.1-terra` | `gpt-6.3-astra` |
| English lines with a wrong meaning, of 24 | 9 | 2 | 0 |
| Leaves the computer | text only | text only | the audio of the speech |
| Uses | a little of the ChatGPT plan | the same, and a [2.3 GB download](models/README.md) | about 1 % of the weekly limit of the ChatGPT plan for 2 hours of audio |
| Use it for | daily work | better captions while the GPU is free | a session where accuracy matters most |

The third row is a blind test on 24 pieces of real Japanese meetings. It counts the lines with a seriously wrong meaning. The words that Whisper hears wrong cause most of these errors, so a better translator alone does not help.

At `medium` and `best`, Whisper still runs on this computer. It shows the text on the status line while you speak, and it stands in when the better answer does not come:

- All text on the status line is dim, because the better answer can still change it.
- At `best`, the `SRC n:` line and its `TGT n:` line appear together, about 3 to 4 seconds after a piece of speech settles. At `medium`, the `SRC n:` line appears first, within about 1 second. Its translation follows about 1 second later.
- If the answer is late, live-stt publishes the text of Whisper, and `gpt-6.1-terra` translates it. No source line waits longer than 12 seconds. `local=N` on the status line counts these pieces, and the transcript names each one: `-- heard locally: 12`.
- If the network fails at `best`, or the GPU fails at `medium`, live-stt continues with the text of Whisper. The screen and the transcript show `-- hearing disabled`. live-stt tries to reach the model again until the session ends, and then shows `-- hearing restored`.

The two languages work in one session with `--two-way`. At `medium`, the language detector of live-stt decides the language of each utterance, as at `local`. At `best`, the model hears the language itself, so the held-label marker appears on the lines of Whisper only. Without `--two-way`, English speech that the model hears at `best` appears in English on both lines. The two other levels drop it.

At `best`, `--context TEXT` also goes to the model that hears. Name the topic and the persons, so that it spells them correctly. At `medium`, it goes to the translator only.

When a level does not work as you expect:

- A small `local=N` at `best` is normal: about 1 of 100 answers comes too late.
- If `local=N` keeps growing at `medium`, the GPU is too slow for this level at that moment. A video call uses the same GPU. Use `local` instead.
- If startup prints `Hearing: unavailable`, live-stt starts with the text of Whisper and keeps trying. The log names the cause, for example a missing network or an expired login.
- If the captions of every level stop at the same time, the laptop is probably too hot. See [A laptop that gets too hot](#a-laptop-that-gets-too-hot).

live-stt refuses `medium` and `best` with a sherpa engine. It refuses `medium` with `--asr-device GPU`, because the larger model needs the GPU. It refuses `best` with `--source-lang en` and with `--no-translate`.

### Before an important session

Do a rehearsal in the same room, with the same microphone and network, some days before the session:

```sh
uv run live-stt --level best --two-way --save-audio --save-log --context "会議の話題, 田中太郎 (Taro Tanaka)"
```

On the day:

1. Close other heavy programs, and put the laptop on a hard surface. See [A laptop that gets too hot](#a-laptop-that-gets-too-hot).
2. Connect the charger. Make sure that the screen stays on without keyboard input, for example with the Caffeine extension of GNOME. On battery, GNOME can suspend the computer after 15 minutes without input.
3. Connect to the network of the room. If its Wi-Fi has a login page, open a web page and log in first.
4. Turn Bluetooth off, so that a headset does not become the microphone. Make sure that the microphone is not muted.
5. Put the laptop nearer to the person with the quieter voice.
6. Set the font size of the terminal before you start live-stt.
7. Get the consent of the other persons before you record their speech or send it to a cloud service.
8. Start live-stt 2 minutes early. In `--context`, give the topic and the names, each name in both scripts. Startup must print `Translation: gpt-6.1-terra via codex app-server` and `Hearing: gpt-6.3-astra via codex app-server`.
9. Say one full sentence, and wait for `SRC 1:` and `TGT 1:`.

At the end, press `Ctrl+C` once and wait for `Stopped.`. The last lines can take up to 30 seconds. A second `Ctrl+C` loses them.

### GPU mode

`--asr-device GPU` runs speech recognition on the Intel GPU instead of the NPU. Use it when live-stt is the only task on the computer. While you speak, the GPU decodes for about 30 % of each second. Expect more power use than in the NPU mode. Power use was not measured. When you expect to do other work at the same time, use the NPU mode.

A video call also uses the GPU, for example to show the camera images of the other people. To caption a call in GPU mode, turn off video where you can, and start live-stt with `--save-log`. If `q=` on the status line keeps growing, or `drop=` appears, stop live-stt and start it again without `--asr-device GPU`. The NPU mode does not share its device with the call.

Both modes use the same models: whisper-ja-760M for Japanese and large-v3-turbo for English. On the GPU, each decode compares four candidate texts and keeps the best one (beam search). The NPU cannot do this. The search makes Japanese a little more accurate: the share of wrongly heard syllables fell from 1.4 % to 0.7 % on 182 s of pause-free speech, and from 5.2 % to 4.7 % on a narration. The GPU also decodes about 2 times faster than the NPU. Measured on the same pause-free speech (median, GPU against NPU):

| Stage | GPU | NPU |
|---|---|---|
| One streaming decode | 0.34 s | 0.67 s |
| Voice to the first dim character | 0.87 s | 1.24 s |
| Voice to the settled character | 1.99 s | 2.35 s |
| End of speech to the last `SRC n:` line | 0.86 s | 1.22 s |

Larger models were tested on this computer and did not improve Japanese: whisper-ja-1.5B, large-v3, Qwen3-ASR-1.7B and the first Cohere Transcribe. That model was more accurate on short read sentences, but less accurate on continuous speech, and it gives no timestamps for the streaming decode. Haas-ja-v1.0 and Haas-ja-v1.5 were more accurate on short read sentences and faster, but less accurate on a long narration, and Haas-ja-v1.0 was also less accurate on recordings of real meetings. For English, large-v3 was more accurate than turbo on whole clips, but not through the streaming decode, where it was also twice as slow. More frequent decodes made the captions less accurate. The measurements are in `.claude/rules/asr-pipeline.md`.

The session terms from `--context` and from the learned glossary go to the translator only, in both modes. On the GPU, the recognizer can take them too, but they made the Japanese captions less accurate.

On some Linux hosts the OpenCL loader crashes when the GPU starts, because the system keeps its OpenCL driver list in `/usr/share/OpenCL/vendors` and has no `/etc/OpenCL/vendors`. On such a host, live-stt sets `OCL_ICD_VENDORS` to `/usr/share/OpenCL/vendors` before it starts the GPU. A value that you set yourself stays unchanged.

### Diagnostics

Runtime warnings/errors go to stderr via Python `logging`. On a terminal each message clears the meter line in place. With `--save-log`, or with stderr redirected (`uv run live-stt 2> errors.log`), the log gets clean `[timestamp] LEVEL message` lines and no ANSI escapes.

### A laptop that gets too hot

When other programs work hard, the laptop can get too hot. Its firmware then cuts the power of the whole processor from 20 W to 6 W for about 2 minutes. Every program becomes slow. One decode takes 10 to 46 seconds instead of 1, so the captions stop and live-stt loses speech. The GPU is part of the same processor, so GPU mode does not avoid this, and the levels `medium` and `best` do not either.

live-stt cannot prevent the cut. It shows a warning when the cut starts and a message when it ends. If you see the warning, close the other heavy programs. Before an [important session](#before-an-important-session), close them first. `--save-audio` keeps all the audio, also the part that the captions lost.

### Session report

To review a finished session, run `session_report.py`. It reads the saved transcript and the saved log. It needs no microphone, no weights and no network. Give it `--source-lang en` if the session ran with `--source-lang en`. A transcript does not record that flag, and the report must apply the same caption screen the session did.

Run the session with `--save-log`. The meter writes its `backlog peak:` counters to the log whenever the log is not your terminal. The status line keeps drawing at the same time.

```sh
uv run live-stt --save-log                       # counters in the log, status line on screen
uv run python session_report.py                  # reads transcripts/*.txt, transcripts/*.log and stt.log
uv run python session_report.py --log FILE       # reads only this log, for example from uv run live-stt 2> FILE
```

The report shows:

- caption and translation totals, per session and overall
- every caption that has no `TGT` line, with its recorded reason or an inferred cause
- each point where translation stopped or came back, with timestamps; a matching transcript note and log line count as one event
- the backlog high-water marks from the log
- every increase in the dropped-audio counter, with the captions around it, the gap it fell in, and any caption the screen refused inside that gap
- caption length and repetition distributions
- how far behind its `SRC` line each `TGT` line arrived

The report does not collect quota, memory use or instantaneous queue state. Check those during the session. A backlog high-water mark does not show whether the queue later cleared.

A slow turn's cadence mark is a caption-number proxy, not a recorded thread rotation. Skipped turns and recovery resets can move the turn count away from caption numbering. Two-way sessions have separate language counters, so their proxy is unavailable. JSON names the field `caption_cadence_proxy`: a Boolean for one-way sessions, `null` for two-way sessions.

If a file contains several appended runs, the report separates them when source numbering restarts. It adds `#1`, `#2` and so on to the session name. A shared filename in different directories appears as its full input path. Keep the log markers to locate each run's start. Without them, a note before a numbering restart stays with the preceding run; the transcript cannot distinguish its shutdown from the next startup.

Add `--json` for machine-readable output. The transcript does not record the flags of the session, so give the report the same language flag that the session used: `--source-lang en` for an English session, or `--two-way` for a two-way session. Without `--two-way`, the report counts the English lines of a two-way session as refused captions. With no saved sessions the report prints `no transcripts found` and exits 0.

### Display

```
SRC 1: こんにちは、今日はいい天気ですね。
TGT 1: Hello, the weather is nice today.
  q=0.02s   では次の議題に
```

The last line is the status line. It rewrites itself in place and holds two things: the backlog counters, then the partial caption of the utterance you are still speaking. Only the default engine produces that caption. The caption has two parts. Normal-intensity text is committed: it never changes, and it becomes the next `SRC n:` line. Dim text at the end is the rest of the latest decode, which the next decode can rewrite. A long caption is truncated from the left to fit the terminal, measured in columns, because one Japanese character occupies two of them. The whole status line is written only to a terminal, so a redirected stdout stays clean.

- `q=Ns`: captured audio waiting for VAD, measured in seconds (appears when non-zero)
- `seg=N`: completed utterances waiting for sequential decode (sherpa engines only; appears when non-zero)
- `skip=N`: captions dropped as loops or as spoken English (appears once non-zero)
- `drop=N`: blocks dropped on queue saturation (appears once non-zero)
- `tdrop=N`: translations dropped on backlog saturation (appears once non-zero)
- `tskip=N`: captions declined as repetition loops and not translated (appears once non-zero)
- `tstale=N`: captions that waited too long in the queue and were not translated (appears once non-zero)
- `local=N`: pieces published from the text of Whisper at `--level medium` or `best` (appears once non-zero)

Numbered lines tie SRC/TGT pairs together even when the next source prints before the previous target arrives.

### Messages on the screen

live-stt says why captions stop. With `--save-log`, such a message is one line that starts with `--`. Without it, the same text appears as a warning.

| Message | What to do |
|---|---|
| `the microphone gives no sound at all: is it muted?` | Turn the microphone on. The message comes after 3 seconds of complete silence. A quiet room is not complete silence. |
| `no audio arrives: ...` | If `the sound is back` does not follow, stop live-stt and start it again. |
| `the laptop is too hot ...` | Close other heavy programs. See [A laptop that gets too hot](#a-laptop-that-gets-too-hot). |
| `translation disabled: ...` | Nothing. The source lines continue, and live-stt tries again until `translation restored` appears. |
| `hearing disabled` | Nothing. The text of Whisper continues, and live-stt tries again until `hearing restored` appears. |
| `live-stt stops: an internal error, see the log` | Start live-stt again. The end of the log holds the cause. |
| `stopping: the last lines are still coming; ...` | Wait for `Stopped.`. A second `Ctrl+C` loses the last lines. |

## Project structure

```
live-stt/
├── live_stt.py              # main app (single file)
├── streaming.py             # streaming hypothesis buffer for the default engine
├── replay.py                # deterministic WAV replay through the live pipeline (dev/regression)
├── cer.py                   # character-error-rate scorer shared by the evaluators
├── cohere_asr.py            # the recognizer of --level medium
├── session_report.py        # what a live session did, from its transcript + stderr log
├── gate.py                  # the quality gate (dev tool, not shipped in the wheel)
├── models/                  # STT weights (gitignored; README.md has download cmds)
├── transcripts/             # saved sessions, one file per run (gitignored, created on first line)
├── tests/                   # pytest suite + corpus/replay/CER/backpressure/long-form/retention evaluators
├── .githooks/               # project-local git hooks (pre-commit: pytest)
├── pyproject.toml           # deps, entry point, ruff/pytest config
├── .envrc                   # direnv: per-layer uv venv selection (container vs host)
├── spike/                   # gitignored bench WAV corpus (D-014 replay/test); superseded spike docs pruned
├── CLAUDE.md                # canonical Claude Code instructions
├── .claude/                 # the durable project rules
└── .agent/                  # the project spec, the phase rules + the closed-milestone archive
```

### Development

```sh
uv run python gate.py                         # the quality gate (tests, lint, format, typecheck, secrets, import)
uv run pytest                                 # just the test suite
git config --local core.hooksPath .githooks   # one-time: enable pre-commit hook
```

`gate.py` owns the exact step set, so the gate cannot be shortened by describing it differently. Every step is fast and hermetic: it needs no weights, no accelerator, and no network. Run one step with `--only NAME`. Each run adds one row per step to `gate-ledger.tsv`, a local file that Git ignores. When a step fails, label its row with `uv run python gate.py --classify CLASS`, where `CLASS` is `product`, `gate`, `flake` or `planted`.

Core tests cover audio primitives, the streaming buffer, the two-stage worker, shutdown, and translation degradation without a network or mic. Replay's model-gated golden cases skip cleanly when local weights, the accelerator, or corpus files are absent.

The evaluators under `tests/` are separate and deliberately outside the gate. Run one when a decode or streaming change puts its number in question. The first four need the gitignored weights and minutes of compute. The last two replay a committed trace instead, so they need no weights and no accelerator and finish in a second.

```sh
uv run python tests/eval_cer.py               # 2-engine CER + RTF over the short corpus and stressors
uv run --with soundfile python tests/eval_long_form.py  # build the pinned 14:08 narration (--score adds CER)
uv run python tests/eval_backpressure.py      # paced replay: bounded queues, drop-free
uv run python tests/eval_retention.py         # shipped path over 182 s of pause-free speech
uv run python tests/eval_latency.py           # per-stage end-to-end latency budget, from traces
uv run python tests/eval_latency.py --trace tests/vac_decode_trace_gpu.json  # the same, GPU mode
uv run python tests/eval_term_census.py       # what the recognizer gives session context as a key
```

Each one requires or fetches its declared inputs and fails instead of silently passing. `eval_retention.py` additionally checks the probe WAV against its committed hash first, so its number always belongs to the pinned input.

The pre-commit hook (`.githooks/pre-commit`) runs `uv run pytest -q` and blocks the commit on failure. The `core.hooksPath` setup is per-clone and not auto-applied by `uv sync`. Run it once after cloning.

#### Regression testing (WAV replay)

`replay.py` feeds a WAV through the **exact** live STT pipeline (VAD + `RingBuffer` + decode, no mic or translation) and reports per-segment segmentation, decode latency + RTF, and transcript. The engine you pass picks the path, exactly as it does live: `--engine whisper` drives the shipped streaming path, the sherpa engines drive the closed-segment path.

```sh
uv run python replay.py path/to.wav                 # human-readable report
uv run python replay.py path/to.wav --engine whisper  # the shipped streaming path
uv run python replay.py path/to.wav --engine whisper --asr-device GPU  # GPU mode
uv run python replay.py path/to.wav --engine whisper --playback  # a recording of a --playback session
uv run python replay.py path/to.wav --json          # machine-readable
```

Note that `replay.py` defaults to `--engine k2v2`, which is **not** live-stt's default. The goldens key on the deterministic CPU engines, so that is the default the tool inherits.

`tests/test_replay.py` replays the cached corpus and asserts segment count + per-segment transcript + boundary against `tests/replay_goldens.json` (a characterization snapshot of the real pipeline), currently 26 rows. Most rows cover the sherpa engines, which reproduce on any CPU. Two rows cover the whisper path, one for each mode, and each records the device it was produced on (`NPU` or `GPU`), because that path reproduces per device rather than everywhere. Decode latency is reported but never asserted, since it is CPU-variable. The golden test skips cleanly when model weights, the accelerator, or the gitignored clips are absent. After an intentional pipeline change (VAD tuning, engine swap), regenerate the snapshot and review the JSON diff: `uv run python tests/gen_replay_goldens.py`.

`tests/fetch_real_clips.py` also builds the complete pinned Japanese evaluation corpus: all 4,483 Common Voice 8 test recordings (CC0-1.0) and all 650 FLEURS test recordings (CC-BY-4.0). Verified sources, 16 kHz PCM, and the detailed index stay in the gitignored cache; `tests/short_corpus.json` commits only provenance, distributions, and fingerprints. The command is exact because decoder drift must produce an explicit corpus requalification:

```sh
uv run --with soundfile==0.14.0 --with pyarrow==26.0.0 python tests/fetch_real_clips.py
```

## Key constants

Defined at the top of `live_stt.py` (the config surface, no config files by design):

| Constant | Value | Purpose |
|---|---|---|
| `SAMPLE_RATE` | 16000 | VAD + recognizer rate; mic native rate resampled to this |
| `AUDIO_HEADROOM_S` | 8 s | Max captured PCM waiting for VAD before dropping |
| `SEGMENT_QUEUE_MAX` | 8 | Max completed utterances waiting for decode |
| `NUM_THREADS` | 4 | onnxruntime intra-op threads |
| `VAD_MIN_SILENCE_S` | 0.5 s | Silence that closes an utterance |
| `VAD_MIN_SPEECH_S` | 0.25 s | Shorter blips discarded |
| `VAD_MAX_SPEECH_S` | 20 s | Soft endpointing hint; dip-less speech may exceed it |
| `VAD_PRE_PAD_S` | 0.4 s | Lead-in re-sliced from the ring (silero onset clipping fix) |
| `VAD_TARGET_DBFS` / `VAD_MAX_GAIN` | -25 dBFS / 16 | Speech level that the VAD's copy is boosted toward, and the largest boost |
| `ASR_DEVICE` | `NPU` | Device for the default engine (`--asr-device NPU` or `GPU` overrides) |
| `ASR_REPETITION_PENALTY` | 1.2 | Decode-side loop brake; the only repetition knob the NPU honors |
| `LID_MIN_SECONDS` | 2 s | Voiced audio the language detector needs before it decides (`--two-way`) |
| `LID_MIN_SCORE` / `_MIN_MARGIN` | 0.35 / 0.35 | Accept a label at this score, and this far above the other language |
| `VAC_CHUNK_S` | 1 s | New audio between streaming re-decodes (default engine) |
| `VAC_TRIM_S` | 8 s | Past this, the streaming buffer commits finished spans and trims them away |
| `VAC_BACKLOG_S` | 0.5 s | An update waits while more captured audio than this is queued, so slow decodes stretch the update interval |
| `DECODE_SPLIT_TRIGGER_S` / `_CHUNK_S` | 10 s / 2 s | Protect long offline decodes with overlapped low-energy splits (sherpa engines) |
| `RING_SECONDS` | 60 | Ring buffer capacity |
| `TRANSLATE_MODEL` / `_EFFORT` | `gpt-6.1-terra` / `low` | Codex model+effort |
| `TRANSLATE_BACKUP_MODEL` | `gpt-6-luna` | Translates a caption that `TRANSLATE_MODEL` refuses |
| `TRANSLATE_SERVICE_TIER` | `priority` | Codex "Fast" tier, requested per thread (`"default"` for the standard tier) |
| `TRANSLATE_TIMEOUT_S` | 15 s | Per-caption cap before abort |
| `TRANSLATE_MAX_FAILURES` | 3 | Consecutive failures → source-only |
| `TRANSLATE_RECOVERY_WAIT_S` | 5 s | Wait after a failed recovery of the translation; doubles each time |
| `TRANSLATE_RECOVERY_WAIT_MAX_S` | 60 s | Longest wait between two recovery attempts |
| `TRANSLATE_ROTATE_TURNS` | 100 | Fresh thread cadence |
| `TRANSLATE_QUEUE_MAX` | 50 | Translation backlog cap (drop-oldest) |
| `HEAR_MODEL` | `gpt-6.3-astra` | Model that hears the audio at `--level best` |
| `HEAR_STREAMS` | 2 | App-servers that hear pieces at the same time |
| `HEAR_TIMEOUT_S` | 12 s | Longest wait of a source line at `--level medium` or `best` before the local text is published |
| `HEAR_STALL_S` | 6.5 s | A piece without an answer after this time is asked again once, if time is left |
| `HEAR_ROTATE_TURNS` | 20 | Fresh thread cadence of the hearing model |
| `CAPTION_REPEAT_MAX_CHARS` | 40 | Repetition span that drops a caption before it is published |
| `CAPTION_REPEAT_UNIT_CHARS` | 13 | Longest repeated unit that screen counts as a decode loop. A drop needs four repeats of a unit this long, so a speaker who says one phrase three times is still published |
| `CAPTION_LATIN_RATIO` | 4 | Latin letters per Japanese character above which a caption is English |

## Notes

- The startup phrase “speech recognition runs offline” describes the `local` level. It does not report your network status. Translation still uses the network.
- On Linux, the app allows one live or device-listing session at a time. Audio setup and cleanup operations have 15-second limits. Forced cleanup waits at most two additional seconds. Model compilation does not use the audio timeout.
- A normal Linux shutdown gets up to 45 seconds to finish pending work, and up to 61 seconds at `--level medium` or `best`. A second `Ctrl+C` forces cleanup. A kernel fault can leave a process blocked. The app reports its PID and refuses another session while that process holds the audio lock. A reboot may be needed to recover the audio driver.
- Japanese is the default spoken language. `--source-lang en` transcribes English, and `--two-way` translates in both directions.
- `Ctrl+C` stops the stream, flushes VAD, drains pending decodes and translations, and shuts the app-server down cleanly.
- Closing the terminal runs that same shutdown. The screen is gone, so the last utterance and its translation land in the transcript file only.
- Translation uses your Codex subscription quota: on average ~250 to 300 uncached input tokens and ~20 output tokens per utterance (the rest of the prompt is cached). A long session barely moves the 5 h window. The "Fast" service tier trades quota for speed ("1.5x speed, increased usage"), so it burns that window faster than the per-turn token counts alone suggest; set `TRANSLATE_SERVICE_TIER = "default"` to drop back to the standard tier.
- Claude Code is this project's development agent. See `CLAUDE.md`, `.claude/`, and `.agent/` for its workflow and context.

## License

Apache-2.0 WITH LLVM-exception. See `LICENSE`.
