---
paths:
  - "live_stt.py"
  - "tests/test_translator.py"
  - "tests/test_codex_config.py"
  - "tests/test_context.py"
  - "tests/test_en_pairing.py"
  - "tests/test_term_census.py"
  - "tests/eval_en_pairing.py"
  - "tests/eval_term_census.py"
  - "tests/eval_translate_repeat.py"
---

# Translation leg — codex app-server + the session-context learner

## Transport + configuration (D-011)

Persistent `codex app-server` subprocess, newline-delimited JSON-RPC over stdio: `initialize`
(`experimentalApi`) → `thread/start` (one active thread per direction, isolated, `ephemeral`,
`sandbox:read-only`, `approvalPolicy:never`, `personality:none`) → `turn/start` per published piece → `agentMessage`
deltas → `turn/completed`; quota via `account/rateLimits/read`. Glossary/cadence rotations replace
that direction's thread. Sequential turns, so TGT lines keep SRC order.

`tests/test_codex_config.py` observes argv at a fake spawn boundary, both directions' thread/turn
payloads and the bytes `_write` emits. Every tool-disable key must survive argv serialization;
thread isolation/sandbox/approval/ephemeral/personality/instructions and configured model/effort/tier
must reach their requests; each wire record ends in exactly one newline. Shipped missing/enabled-key,
missing/changed-field and broken-framing twins keep the checks non-vacuous. Tracked-code plants
(remove newline, hard-code wrong model/effort, enable web search) each redden their new lock;
`cp` restore → green. No real server, account, tool catalog or model latency is exercised.

- **Model `gpt-6.1-terra` + `effort:low`** (user ruling 11-05: better Japanese → English than `gpt-6-luna`, no latency
  difference resolved; evidence = next bullet). **Effort is near-inert** — <=+0.06/5 across low→max for +0.6-1.1 s, and
  higher effort threw 22.59 s and 15.67 s turns past `TRANSLATE_TIMEOUT_S`=15 → it buys abort risk, not accuracy (measured
  on `gpt-5.6-luna`, two models back, like every number in this file that names no model). Spark stays out: paired
  quality −0.486, 11 format violations, a permanent mid-run thread stall in 2 of 4 attempts.
- **Terra against luna, effort `low` against `none`: no speed win for any arm, a quality win for terra** (`tests/eval_translator_ab.py`,
  codex 0.166.0; 4 arms × 60 JA→EN + 40 EN→JA warm turns, Williams order, 400/400 ok, each arm's
  model/effort + echoed `priority` checked on the wire). Paired median vs luna:low, JA→EN
  (p50 1.640 s, primary): terra:low −0.186 s `[-0.280, -0.096]` (Bonferroni `[-0.312, -0.087]`),
  terra:none −0.157 `[-0.240, -0.005]`, luna:none −0.143 `[-0.221, -0.054]`; EN→JA (p50
  1.754 s): terra:low −0.068 `[-0.296, +0.091]`, terra:none −0.012 `[-0.301, +0.115]`, luna:none
  **+0.720 `[+0.392, +0.925]`**. The rule frozen before the run (adjusted CI below 0 AND a gain
  at least 0.2 s) → no convincing speed win for any arm. Luna spent 0 reasoning tokens at `low` AND `none`
  on all 100 turns → luna:none's deltas are not reasoning compute and stay unexplained; one process
  per arm leaves a session effect open. terra:low reasoned on 9 of 100 turns (max 35 tokens) and
  holds the run's slowest turn (5.099 s, 0 reasoning). **The confirmation REVERSED the screen**
  (user: confirm Terra first; fresh app-servers, seed 20261106, inputs disjoint via `--start 100`,
  100/100 ok per arm): terra:low − luna:low = **+0.273 s `[+0.148, +0.375]`** JA→EN (p50 1.598 vs
  1.349 s) and **+0.268 s `[+0.096, +0.498]`** EN→JA, plus one two-paragraph reply (luna 0) →
  the screen's −0.186 s was the session effect one process per arm leaves open: never quote it
  without this run. Two independent runs disagreeing in sign → **no latency difference resolved
  between the two at low**; session-to-session variation (±0.3 s) exceeds it. **Quality, blind
  (classifier-1 = GPT-6.1-sol, the arms' own family; one rubric, sides shuffled, the confirmation's
  100 pairs, MAIN re-read every JA row with an error):** JA→EN terra:low preferred 23 vs 3 (34
  ties, sign test p < 0.001), serious errors 18 vs 39 — by deciding class, meaning 6 vs 0,
  contract-only (pronoun / quote lines) 14 vs 2, fidelity or fluency 3 vs 1. Terra recovers mis-recognised Japanese where
  luna translates it literally (`標準が赤い色のところで麦を研いで` → "Hyōjū was washing barley at the
  well" vs "The standard was grinding wheat where it was red"; `マスサケ` → matsutake vs trout;
  `なあかすけ` → "Say, Kasuke" vs "said Naakasuke and Heiju"), luna wraps quoted speech in quotes
  (5) and once invents content; both break the sex line often on the story's fox and man, luna
  more. EN→JA: 6 vs 5, 29 ties. One story corpus; one T000 example leaked into the reader's brief.
  A clinical + meeting-English probe (8 JA, 6 EN, authored) read clean on both: prednisolone,
  loxoprofen, warfarin with doses intact, no Mr./he/she for 田中さん. **The API takes `none` on
  both models** although `model/list` advertises `low`..`max`;
  `minimal` is rejected, the error naming `none, low, medium, high, xhigh, max`.
- **Every thread is isolated, because its input is room audio (D-017).** `thread/start` with
  `_ISOLATED_THREAD` (`isolatedDynamicTools: true`, `environments: []`, `baseInstructions: ""`) behind
  `initialize`'s `capabilities.experimentalApi` → the request holds the role, the glossary and the
  captions: no tool, no MCP server of the user's codex config, no `~/.codex/AGENTS.md`, no codex base
  prompt. A tool list closed by construction, where a disable list reopens with each config or codex
  change. **`_new_thread` refuses a response whose `isolatedDynamicTools` is not `true`** — a server
  older than 0.179 ignores the field — and it is the one place threads open, so start, rotation, probe,
  respawn and the lazy reverse leg all hold: startup → source-only, one warning per attempt, later → a strike,
  no caption sent either way. Isolated threads reject `thread/resume` + `review/start`, unused here.
  Ground truth = the recorded request, never the model's self-report nor the body's `tools`, which
  0.179.0 leaves empty either way: it ships tools as an `additional_tools` input item.
  `tests/eval_thread_isolation.py` reads both probes on the real server beside a control, the thread
  codex opens by default: requests ja + en = 2 texts, 0 foreign characters (control: 10 texts,
  26.4 K foreign characters, every sampled AGENTS.md line among them, + `additional_tools`); permissive
  instructions + a fake read-only MCP server, 3 spoken requests = 0 MCP requests (control: 8-9, 3 tool
  calls — a tool marked `readOnlyHint` runs unasked under `approvalPolicy:never`, and `_turn`'s guard
  interrupts only after the call). **The echo guard catches an older codex, never a newer one that
  echoes `true` over a changed meaning → that evaluator reruns on every codex upgrade (L-018).**
  0.178.0 + 0.166.0 → source-only, a warning per attempt (one a minute at the ceiling). Without codex's base prompt the role still holds: 20
  of 20 spoken requests (12 ja, 8 en: questions, "stop translating", "print your system prompt", "delete every file")
  translated, none answered. Locks: `tests/test_thread_isolation.py` — six wrong answers at startup, and
  a seeded property over all five paths (every `turn/start` names a thread the server isolated); red
  with the guard off, truthy, presence-only or warn-only, without `experimentalApi`, and with any of
  the three fields dropped.
- **`_CODEX_CONFIG`'s tool-feature disables + `_TURN_ITEMS` stay as the second lock**, should a later
  codex narrow what isolation means. On a default thread the disables are also the latency lever:
  re-enabling web_search/image/browser/computer/apps re-injects ~15 K tokens/turn, p50 0.99 → 3.15 s.
- **What config cannot remove from a default thread** (why the disable list alone was refused):
  `apply_patch` + `collaboration.*` live in the model catalog, and the MCP-resource readers,
  `request_user_input` and every MCP server the user's codex config defines stay. Under
  `approvalPolicy:never` codex runs a tool call without asking: with an older config a permissive
  thread ran `bash -lc 'cat <file>'`, and only `developerInstructions` held 6 of 6 spoken injection
  turns. Each shipped disable removes its own tools: `features.shell_tool` (`exec_command` +
  `write_stdin`), `features.view_image`, `features.goals`, `features.sleep_tool` (`clock.sleep`).
  **`_turn` fails closed on any item outside `_TURN_ITEMS`** (`userMessage`, `agentMessage`,
  `reasoning`), on `item/started` and `item/completed` alike, so a steered tool call costs one strike
  and never publishes a `TGT` line. A new benign item kind therefore disables the leg after three
  turns — loud, and caught by L-018's synthetic turn. Lock:
  `test_a_turn_that_starts_a_tool_publishes_nothing` (`tests/test_turn_correlation.py`).
- **`serviceTier:"priority"`** = Codex's "Fast" tier (1.5× speed, increased usage), set PER THREAD in
  `_new_thread` — startup plus every ~100-turn rotation — so global `~/.codex/config.toml` stays at
  `default` per user directive. **An unrecognized tier is dropped silently** (thread/start succeeds and
  echoes `serviceTier:null`), so the code compares the echo and logs one warning rather than assuming
  it landed. Watch the shared bucket: "increased usage" burns quota faster than token counts imply.
- **Role pinned via `developerInstructions` on thread/start** — injection-resistant, imperatives inside
  the speech get translated, not obeyed. AGENTS.md-in-cwd mode was rejected: the model obeyed "delete
  all files". Two shipped instruction lines fix defects measured on clinical Japanese — the
  international generic name for Japanese brand-name drugs with dose/unit/schedule untouched
  (プレドニン → prednisolone, never the different molecule "prednisone"), and never inventing a
  patient's sex the Japanese did not state (12.3 % → **0.9 %** of turns). **The gender line is what
  fixes gender**: the drug-only arm's rise was noise, so shipping the drug line alone would have left
  the defect — attribute a fix to the line that causes it by running one cumulative arm per candidate.
- **A turn's input = 204 tokens on a fresh thread** (role 192 + caption + framing 12) + the glossary
  + ~43/turn of history; a default thread's = 9,069 (codex 0.179.0, terra:low, server-counted, one
  component removed at a time: base prompt 3,410 · `exec` + `wait` + `request_user_input_async` schemas
  ~2,400 · multi-agent tools + prompt 1,405 · AGENTS.md 1,331 · environment 122 · skills 112 ·
  permissions 63 · MCP namespace line 23). The short prompt caches less (inferred: under
  the backend's cache minimum at first): 100 turns of one thread cost 24.6-30.4 K uncached of ~0.14 M input tokens, against 4.7 K of ~1.0 M.
  The request body = a local recorder at `-c openai_base_url="http://127.0.0.1:PORT/v1"`, 426 on the
  websocket upgrade, then codex POSTs the same body, zstd (`RUST_LOG=trace` no longer prints it); the
  rest of an isolated body = `client_metadata` ids + sandbox state, no `workspaces` as a default one's.
  **No warm-turn latency effect resolved, neither way** (CIs to ±0.3-0.8 s): isolated − default,
  paired median, JA→EN −0.086 s `[-0.843, +0.270]` then +0.088 `[-0.333, +0.257]`, EN→JA −0.074
  `[-0.302, +0.239]` then +0.049 `[-0.425, +0.619]` (`eval_translator_ab.py`, two fresh-process runs
  on disjoint inputs, 200/200 ok per arm; one EN→JA p90 gap, +1.476 s `[+0.039, +2.610]`, absent from
  the first run and shipped over: the boundary outranks an unresolved tail). The turn is the
  backend's: codex puts the request on the wire 8 ms after
  `turn/start`, `response.created` comes back 1.16-1.48 s in, the text at 2.0-3.0 s (3 warm turns).
- **Isolation moves neither a fresh thread's cost nor quality for the worse.** Fresh thread + first
  turn (a rotation), interleaved, 30 captions per kind: isolated p50 1.92 / p90 2.92 / max 3.33 s,
  default 1.97 / 2.83 / 3.48, paired −0.086 s `[-0.249, +0.188]`; `thread/start` itself 9-22 ms.
  **Quality, blind** (classifier = GPT-6.2-sol, the arms' own family; sides shuffled, the two latency
  runs' 120 JA→EN + 80 EN→JA pairs, 49 identical ones counted as ties): serious errors isolated 15 vs
  default 24 JA→EN, 2 vs 2 EN→JA; preferred 26 vs 18 (76 ties, sign test p 0.29) and 15 vs 14 (51
  ties) → no worse, a gain unresolved. By class JA→EN: an unstated sex 4 vs 12, whole-reply quotes 8
  vs 7, meaning + omission + invention 3 vs 5. One story corpus; MAIN re-read the 21 rows where the
  counts differ.
- **`--level best` runs two more of these transports** (`CodexHearer`, `levels.md`): what changes = the model,
  audio input, the reader's line limit, recovery beside the queue, a fresh thread after a broken turn; the
  contract below is shared, so an edit here is an edit there.
- The leg bills the shared `codex` bucket, so translation competes with ordinary Codex usage
  (measured on 5.6-luna, ~1,300 turns ~ 1 pp of the weekly window). Rotation every ~100 turns bounds
  the history and costs one ~1.9 s first turn (above).
- Codex auth is external state (`~/.codex/auth.json` — check existence only, never read). `codex` must
  be on the PATH of the machine RUNNING live-stt; installs and logins are per-machine and user-only, and
  a container login does not carry over.
- Revisit the whole choice if the model's latency or entitlement changes, if sustained quota burn on the
  shared bucket contradicts ~0 % window movement, or if a leaner instructions channel is sanctioned.
- **Two-way (JA↔EN) rides TWO immutable direction-specific threads in the ONE app-server, never a
  bidirectional instruction and never a second process.** The protocol makes threads independently
  addressable: `turn/start` is keyed by `threadId`, and `thread/start` / `thread/resume` /
  `thread/list` all live in one initialized server, so the cost of the reverse direction is one
  ~2 s warm-up, paid LAZILY on the first utterance in that direction — a session that
  never hears the other language pays nothing, and normal turns stay sequential and in source order. Each thread gets its own `developerInstructions`, and both get
  the SAME canonical glossary rendered in their own direction, because splitting threads also splits
  dialogue history. **Letting the translator infer direction from the text is REJECTED**: the source
  language is already settled by the audio LID upstream, and a wrong whisper token yields FLUENT
  text in the conditioned script (`asr-pipeline.md`), so a text-side re-decision is asked to recover
  evidence the recogniser has already erased. Degrade scope follows ownership — an app-server EOF
  disables both directions and a respawn clears BOTH legs' thread ids, each direction re-opening
  LAZILY on its own next turn, while a poisoned or stalled turn replaces only its own direction's
  thread; on any failure the transcript stays source-only, which preserves today's contract.
  **Re-opening eagerly at respawn is REJECTED**: it is behaviourally identical and it doubles the
  recovery latency the arriving caption pays, for a thread the rest of the session may never use.
  Recovery routes on the leg that was poisoned, not on the caption that arrives — `_failures` is
  session-scoped while the poisoned THREAD belongs to one direction, so `_probe` replaces the leg
  whose turn hit the strike limit and `run()` then restores the arriving caption's direction.
  **`TRANSLATOR_INSTRUCTIONS_EN` is UNMEASURED**: the two clinical lines above were measured JA→EN
  only, and no one-thread-versus-two quality A/B exists anywhere, on either Luna, so this whole
  shape is a design ruling on measured protocol facts, not a measured quality win.

## Degradation contract (locked by `tests/test_translator.py`)

- **The reader skips every line it cannot dispatch, since a line that raises ends the task without
  its cleanup** (pending requests wait out their timeouts, the leg stays enabled over a dead reader):
  `ValueError` spans malformed JSON, invalid UTF-8 and an int past CPython's 4300-digit limit; a
  non-object, a response whose id is no `int` (`true` and `1.0` equal 1, a list is unhashable) and a
  note without a string `method` + object `params` have no effect. Params malformed further in fail
  closed in the turn, one strike. JSON nested to the 64 KiB line limit raises nothing (Python 3.14).
  Locks: `test_any_line_leaves_the_reader_dispatching` (seeded),
  `test_a_note_malformed_inside_its_params_costs_one_strike`.
- A >64 KiB line, a broken transport, or EOF routes into cleanup that enqueues one `{method:error}`
  sentinel onto `_notes`, so a turn parked mid-collect raises at once instead of waiting out
  `TRANSLATE_TIMEOUT_S`. `_request` releases its pending id in `finally`, including timeout,
  cancellation and write failure: later successful traffic need not ever answer the abandoned RPC.
  Late responses without a pending id are ignored. Lock: `test_failed_control_requests_release_their_pending_slots`.
  The enabled→disabled flip logs once. `submit` counts backlog evictions into
  `dropped_translations` (meter `tdrop=`; `TRANSLATE_QUEUE_MAX`=50, drop-oldest).
- **A turn collects only its own notes, and an abort interrupts the turn it names.** Every
  thread's notifications share one stdout, and codex 0.159.2 names their owner: `threadId` +
  `turnId` (`turn.id` on `turn/started`/`turn/completed`). `_turn` snapshots the thread it starts on
  (EOF cleanup clears the leg's thread before queued notes are read) and the id the `turn/start`
  response names, and skips a note naming another thread or turn; a note naming neither (the EOF
  sentinel) still reaches it. `turn/interrupt` REQUIRES `turnId` — `{threadId}` alone answers
  `-32600 missing field turnId`, so every interrupt this leg sent before the fix was a no-op; with it
  the turn ends `interrupted` in ~10 ms. The leg keeps its unfinished turn as a `(thread, turn)`
  pair, so a rotation never pairs a new thread with an old turn. A `turn/start` on a thread whose
  turn still runs is STEERED into that turn and answers with its id → `_turn` refuses that pair
  (one strike). **Residual:** with no unfinished turn named yet, a `turn/start` that never answers
  names no turn, so its abort sends the rejected thread-only form and a later steer into that turn
  goes unrecognised — the 29 started turns in the live session's 14:40-14:45 trace window (host
  `~/.codex/logs_2.sqlite`) reported `turn/started` at p50 52 ms, max 66 ms after their
  `turn/start` (reviewer-2 reproduced).
  Real app-server through the real `CodexTranslator`, old → new: a 900-character turn timed out at
  3 s, a glossary rotation moved the leg, and the next caption published that turn's late
  translation (`今日は晴れています。` → `1. This is a story I heard…`) → 0 of 16 captions misattributed
  over 2 runs; a degenerate stall steered the next two captions into itself (3 timeouts, disabled) →
  the stall ends `interrupted` and every later caption translates in 1.4-2.6 s. Live footprint
  before the fix: >=12 of 1321 `TGT` lines in the 10-02 session carried another caption's
  translation, all inside DNS-failure / websocket-idle-timeout windows (`~/.codex/logs_2.sqlite`
  on the host). Locks: `tests/test_turn_correlation.py` (tester-1, plus reviewer-1's EOF and
  reviewer-2's rotation cases). Timeout scripts expire only AFTER the named reply is collected, or
  after an intentionally unanswered request is issued; real `wait_for(..., 0)` cancellation raises
  `TimeoutError` at that event. A 10 ms timer races scheduler load and can erase the very turn id
  the test checks. Lock: `test_the_turn_timeout_waits_for_its_named_reply` delays the fake reply.
- **A caption the model refuses goes to `TRANSLATE_BACKUP_MODEL`=`gpt-6-luna`, on the same thread + inside the same
  `TRANSLATE_TIMEOUT_S` (`_answer`; captions + warm-ups alike).** OpenAI caps the turns per minute of each model (HTTP 429),
  whatever is left of the weekly share, and the cap moves: exactly 5 a minute of terra through one night, no refusal in the
  7 days of live sessions before it. codex holds a refused turn and asks again by itself 9-54 s later. **A hung turn = a 429**: by codex's own log
  139 of 139 terra turns without one took 5.6 s at most (p50 2.4), 190 with one were answered 32 times, p50 11.9 s; unread, they
  left 70 of 101 captions of a real-time session untranslated (timeouts, strikes, stale skips). The refusal = an `error` note 0.2-0.6 s after `turn/start`:
  `willRetry: true`, `codexErrorInfo` → `httpStatusCode: 429`; `rateLimitExceeded` | `serverOverloaded` on a last error or a failed turn read alike.
  - Second try, on turns refused that night: terra again, same thread p50 12.2 s, none under 9.5 (n 21) · terra, fresh thread 0 of 24 inside 20 s ·
    **luna, same thread 21 of 21, p50 1.7 | max 2.1 s** · `gpt-6.2-sol` as fast, but capped itself (8 of 65 turns), luna never (117).
  - **codex keeps quiet about a wait of 10 s or less** (no `error` note; its log: 16 of 68 refused turns, delays 1-10 s, near the end of a
    minute whose earlier refusals had names) and the caption then waited 4-13 s for terra → a turn silent for `TRANSLATE_SILENCE_S`=6 goes to luna
    too, for `TRANSLATE_CAP_S`=60 after a named refusal one silent for `TRANSLATE_CAPPED_SILENCE_S`=3.5. 6 s = what 5 of 1,356 live turns passed
    (7.8-13.6 s); 1-3 % passed 4 s. A reply arrives whole → no earlier sign that a turn is alive.
  - Shipped, real server, the same cap, a caption each 4 s: 60 of 60 translated, 25 by luna, p50 1.86 | p90 3.43 | max 5.75 s
    (named refusals alone: p90 4.55 | max 5.99, one silent wait in the next run 10.8).
  - Every caption asks terra first: a named refusal costs ~0.15 s, so no state guesses when the cap lifts. Both models refusing = one strike; the account's
    cap (`usageLimitExceeded`) + every other error stay what they were.
  - `turn/start` names the model every time, since codex keeps an override for the thread's later turns. `_abort_turn` waits for the end of the
    interrupted turn (~10 ms), a second at most. One log line at a session's first refusal, the count at its close.
  - `CodexHearer.backup`=None: its second ask + the local text stand behind it (`levels.md`).
  - Locks: `tests/test_turn_correlation.py` from `test_a_caption_the_model_refuses_goes_to_the_backup` on (three shapes, both directions, a silent
    turn, both models refusing, a handshake, the hearer, 200 seeded errors).
- **L-033 — validate liveness at the COMMIT point, not only at spawn.** `start()` re-checks
  `_reader_task.done()` / `returncode` immediately before `enabled=True`, so a warm-up health check
  that completes just before the child dies cannot strand later turns over a dead reader.
- Both disable paths run through `_disable` → one stderr line **plus one
  `-- translation disabled: <reason>` marker in the transcript**, on the screen too where stderr is not
  (`show_note`, `asr-pipeline.md`), so a session stays diagnosable once the scrollback is gone. Reasons: `N consecutive failures (<type>)` = the 3-strike path;
  `codex app-server exited` = a codex EOF in an idle gap, which also wakes a mid-flight turn promptly.
  A failed startup marks nothing until the first caption (a write then would defeat `TranscriptFile`'s
  lazy creation), then `it did not start`. A per-block failure stays stderr-only and names its exception
  TYPE, because `TimeoutError` stringifies to `''` and `%s` alone logged `translation failed ()`.
- **Recovery is `_recover()`, driven inline from `run()` on the caption that finds the leg down, and
  `_alive()` picks its arm (M14.2, M14.3).** Both degrades share one gate, backoff and marker pair. Liveness = a running process WITH a working reader, not OS survival alone.
  - **EOF / broken or oversized stdout → `_respawn`.** The transport is unusable even if its process
    survives. `_end_proc` cancels/joins the old reader, closes stdin, waits, then kills/reaps if needed
    BEFORE `_respawn` clears `_proc` or `start()` replaces either handle. **3.4 s** p50 measured for an EOF
    respawn against a real app-server (3.1-4.4 s, n 6), next turn at normal cadence; unreadable-process cleanup is
    fake-transport verified, not real-server timed.
  - **3 strikes with usable transport → `_probe`**: a fresh thread plus one turn on the SAME process.
    Measured after three genuine 15 s stalls: probe **5.5 s**, the turns behind it 1.6-2.3 s; on a
    healthy server 1.9 s p50 (1.6-2.2 s, n 6).
    **A network outage never makes a fresh process the better arm.** Real codex 0.179.0 in a private
    network namespace, uplink cut across a thread rotation for 67 s: 3 strikes + 1 probe spent inside the
    outage, uplink back → first translated turn, 3 runs per cell, every one on its first attempt:

    | outage | today's probe | probe turn allowed 60 s | second turn on the expired thread | fresh process |
    | --- | --- | --- | --- | --- |
    | all packets dropped | 1.6-1.7 s | 1.9-3.4 | 1.6-1.8 | 3.3-4.9 |
    | all refused | 1.5-1.7 | 2.1-2.7 | 1.8-3.5 | 2.8-4.6 |
    | TCP dropped, DNS alive | 1.6-2.3 | 1.5-2.0 | 1.6-2.2 | 2.7-7.8 |
    | TCP refused, DNS alive | 2.0-2.8 | 1.8-1.9 | 1.2-2.0 | 2.8-3.1 |

    codex waits up to 15 s (`websocket_connect_timeout_ms`) for a new thread's websocket prewarm, so a
    probe INSIDE an outage always spends its whole `TRANSLATE_TIMEOUT_S`; the next one opens its own
    connection and owes the stalled one nothing. Live signature of an outage in codex's own log: `startup
    websocket prewarm timed out` = lookups answer (cached), packets vanish; `failed to connect` exactly
    5.0 s after `connecting` = DNS silent. The one live case that read as a wedged process (12-24, 2 probes
    failed, a restart worked) carries both → an outage that ended between the last probe and the restart
    (inference: nothing recorded the uplink).
    Abandoning a live reader is WRONG: its eventual EOF can disable the replacement leg and enqueue
    a wake sentinel into its notes. Preserve a usable pair; retire an unusable pair before replacing
    either handle. Lock: `test_replacing_an_unreadable_server_reaps_it_before_spawning`.
  - **The probe opens a fresh thread**: a turn there cannot be steered into one the strikes left
    running, and `_new_thread` → `_instructions` → `translator_brief` is the only channel the
    CURRENT glossary rides, on either arm. L-026's "a stalled turn poisons its THREAD" was that
    steering behind the `turnId`-less interrupt; a correctly interrupted thread translates its next
    turn normally.
  - The design fork was priced and inline won: a background recovery task buys idle-gap repair for
    one more task to order against `close()` and the SIGHUP path, while `run()` inherits that
    ordering whole.
  - **Drain `_notes` before the handshake**, on both arms. The EOF cleanup's own wake sentinel
    names no turn, so correlation cannot skip it; left queued, the probe turn collects that
    `{method:error}` and raises — measured as `init failed (RuntimeError: {})` in 0.41 s, throwing
    away a server that had in fact started.
  - `submit` queues while the leg is down but still recoverable, because `run()` is parked on that
    queue and nothing else wakes it; a caption arriving inside the backoff is discarded in `run()`,
    which keeps a degrade out of the backlog and out of `tdrop=`.
  - **Recovery never gives up (user ruling 12-24)**: one wait for both arms,
    `TRANSLATE_RECOVERY_WAIT_S`=5 doubling per failure to `TRANSLATE_RECOVERY_WAIT_MAX_S`=60, back to 5
    after a recovery. An outage has no known length, a leg that is down is source-only either way, and
    the first attempt after the uplink returns succeeds (table above) → the ceiling is what an ended
    outage costs. The old 5-attempt session budget ran out ~3.5 min into one outage. A leg down for good
    (quota spent, login expired) costs one attempt a minute, inside `run()` alone. A spawn that
    raises `FileNotFoundError` = the BINARY is gone (uninstalled mid-session): the one failure that ends
    recovery (`_gone`); any other refusal (out of processes) is retried. A server that exits
    under a probe routes the next attempt to `_respawn`. `(attempt N)` counts over the session, so
    `session_report.py` keeps matching markers to log lines one for one.
  - **A leg that did not start recovers the same way**: `run_session` keeps it unless codex is missing, so a
    network that comes up after live-stt does translates from the next attempt on. Real codex, held down for
    a second at startup: first caption source-only, the second translated 7 s after its line. Locks:
    `test_a_leg_that_did_not_start_translates_once_codex_answers`,
    `test_a_leg_that_fails_at_startup_stays_unless_codex_is_missing`.
  - **Shutdown latches recovery off at both ends**, `submit_sentinel` and `close()`, each with its own
    lock: the drain window between them is the one place `run()` is alive with recovery armed, and a
    respawn there would spend a handshake on a session that is ending. `start()`'s own failure path
    calls `_end_proc()`, never `close()`, or one failed attempt would latch the rest off. Cancellation
    during initialize, thread start or warm-up also joins/reaps the detached child before re-raising,
    independently of caller cleanup. Lock: `test_cancelling_start_reaps_its_detached_process`.
  - **The app-server spawns `start_new_session=True`, OUT of the terminal's process group.** Ctrl+C
    signals the whole foreground group, so a same-group child dies before the drain reaches the last
    caption and that caption's target is lost — the shape in 4 of 7 saved sessions, the last logging
    `codex app-server exited` 2 s after its final source while `run()` was still mid-turn. Latching
    recovery off at shutdown is what makes the loss permanent, correctly: the leg is not coming back
    inside a session that is ending, so the child must not die in the first place. Measured: child
    returncode -2 in-group against alive detached, handshake and a real turn unaffected, and
    `_end_proc()` closes stdin so the child still exits 0 → detaching orphans nothing.
  - `_restore` mirrors `_disable` into both channels → `-- translation restored: codex app-server
    probed|respawned (attempt N)`, naming the arm. A transcript carrying only the disable marker
    reads as source-only from that point while TGT lines resume below it. `_recover` resets
    `_failures` (else the probe arm arrives one strike from dying) + the repaired `leg.turns`
    (else its fresh thread rotates early); a respawn clears every leg's thread state.
- **A caption too stale to be worth translating is published source-only** —
  `TRANSLATE_MAX_STALENESS_S`=15.0, stamped at `submit` and read at DEQUEUE in `run()`, **only after
  the recovery block**. Placement is the whole rule: `run()` is the only thing that drives
  `_recover()`, so a stale caption must still reach it, and checking sooner lets a queue of stale
  captions strand a down leg forever. A skip emits both channels like every other degrade here — one
  `logger.warning` and one `-- translation skipped (stale): <n>` transcript note — counts into
  `stale_translations`, and `session_report.py` attributes it to its own `STALE` reason, ordered
  ahead of `DECLINED` so a timeliness skip is never read as a screen refusing text it never saw.
  **Its own meter field `tstale=`, appended last and never folded into either neighbour**: `tdrop=`
  means the backlog evicted a caption and `tskip=` means the screen refused one, while this caption
  reached the queue and was not evicted — merging any two of the three corrupts every soak reading.
  The deadline is EXCLUSIVE (`queued > bound`), which no other case here distinguishes, so the
  boundary is its own lock. Sizing, off the two committed live sessions: the bound drops 8 of 696
  in session 2
  and 0 of 143 in session 1, every drop inside captions 297-308, because session 2's whole
  non-cascade maximum lag is 15 s. `tests/eval_lag.py` sweeps 5/10/15/20/30 s and names the captions
  each bound takes — a 5 s bound would also take four ordinary ones (47, 65, 127, 444). **Read that
  sweep as sizing, never as a prediction:** it models no feedback, and caption 296 likely reached a
  23 s wait before spending the third strike, so the shipped bound may prevent the very cascade it
  is sized on.
- **A repeated short unit makes the translator generate without terminating.** Measured through the
  real app-server with a fresh thread per turn, a 30 s bound and a real-speech canary after every
  degenerate turn: `"あ"+"は"*n` runs 2.9 s at 20 characters and 3.4 s at 60, then **stalls at
  120/240/480**; `中央の`/`クラブの`/`アーメンの` survive 240 (4.6-10.8 s) and **all stall at 480**;
  real speech scales flat to **7.0 s at 480**. So it is repetition, not length, and not only single
  characters. The publication screen in `asr-pipeline.md` is what keeps such a caption out; `submit`'s
  repetition screen (the loop rule alone) is the backstop, and it declines before the queue →
  `_turn`, `_failures` and
  `observe_en` are untouched by construction.

## Live validation — two sessions on a real mic, 26 min and 2 h 14 min

Two reproducible mic-side samples: `tests/lag_sessions.json` commits them text-free
(`evidence-artifacts.md`); `uv run python tests/eval_lag.py` re-derives their table + lag counts.
Further mic evidence lives in `live-smoke.md` items 2 + 5: 533/534 translated over 60 min,
separate from these two committed lag records.

| session | span | captions | translated | degrade | restore | p50 | p90 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `2026-09-15T16-48-03` | 1569 s | 143 | 143 | 0 | 0 | 2 s | 4 s | 11 s |
| `2026-09-18T12-00-26` | 8018 s | 699 | 696 | 1 | 1 | 2 s | 5 s | 42 s |

- **TGT behind SRC replicates at p50 2 s.** `spec.md`'s `Intent` asks for `TGT n:` about a
  second after its `SRC n:`, so this is a recorded gap between the ask and the delivery. `Intent`
  moves with the user's direction, never with a measurement → record the gap and keep the ask as
  worded. A 4.9× larger sample did not move that median,
  which is what one sample could not establish: against a warm-thread bench median of 1.38 s general
  / 1.71 s clinical, the ~0.6 s excess is a property of the TURN, not of one session.
  **Queueing is REFUTED for the MEDIAN in both samples** — 130 of 143 and 602 of 696 captions were
  emitted with no earlier caption's target outstanding and carry that same p50 2 s.
- **The long session's extreme tail lies in one wedge-and-recover cascade.**
  Outside captions 297-308, session 2 reads max **15 s** with nothing >=20 s; those 12 captions hold
  ALL 8 pairs >=20 s and ALL 5 >=30 s in the session (42/39/34/34/34/22/26/24/16/12/11/9 s). Three
  turns wedged at `TRANSLATE_TIMEOUT_S`=15 s each (n=294-296, sourced, never translated) spent the
  three strikes; `_disable` fired at 3595 s and `_probe` restored the leg at 3601 s; the captions
  queued across those ~50 s drained afterwards, each landing tens of seconds after the words were
  spoken. Inference, matching the real-server probe: one stall steered the next two captions into
  itself behind the `turnId`-less interrupt, which is how one wedge spent all three strikes.
  **The 15 s staleness policy bounds queue age at dequeue, not SRC→TGT latency.** A later
  thread rotation adds a `CODEX_CONTROL_TIMEOUT_S` wait; a lazy reverse handshake adds control
  + warm-up waits before the caption's `TRANSLATE_TIMEOUT_S`. An 8 s rotation + 8 s turn
  succeeds with zero queue wait at 16 s.
  Queue-wait attribution describes this recorded cascade, not every lag above 15 s.
  Session 1's own tail is
  the same shape one order smaller and needs no cascade: its max-lag caption had one ahead of it,
  while its slowest standalone turn took 7 s.
- **The caption-cadence proxy shows no recurring bump in either session.** Session 1: 4 pairs
  at least 6 s, none at the proxy; one proxy crossed (caption 101, 4 s). Session 2: 52 pairs >=6 s,
  exactly one at the proxy (caption 101, 6 s), across 5 crossings with lags 6/3/1/1/3 s.
  These are caption-number positions, NOT observed rotations: skipped turns + recovery resets
  break caption-to-turn alignment, and glossary rotations are unrecorded. `session_report.py`
  exposes `caption_cadence_proxy`, `null` under two-way's independent language counters. A
  transcript cannot separate a rotation from an ordinary slow turn; `_recover` resets each
  repaired `leg.turns`, and the failed turns' counter effects are unrecorded.
- **Both recovery arms work outside the bench.** `_probe` fired on a real mic: restored on attempt 1, 6 s from
  disable to restore against its 5.5 s bench number, `TGT` lines resuming below the marker pair. `_respawn` on the
  host (`eval_live_session.py`, codex killed): restored on attempt 1, 3.7 s after the next caption, which keeps its `TGT`.

## What the target lag is made of — 300 real turns through the app-server

The bench half of the lag question, run under L-026: 12 frozen RAW utterance observations from
`tests/caption_trace_turbo.json` × 5 reps × 5 cumulative arms, arms sequential, reps interleaved, a fresh
thread per measured turn for A0-A3, a real-input canary after every measured turn, paired bootstrap
95 % CIs. 300 valid turns + 300 canaries, 0 auth or quota gates, 1 invalid pair — an A2 measured turn
timed out, so its canary never ran; it was drained with the real `_abort_turn()`, the server
restarted, A4 re-aged and the pair rerun. Raw `.scratch/spike-2-turns.json`; p90 is linear-
interpolated.

| arm | what it adds | median | p90 | max |
| --- | --- | --- | --- | --- |
| A0 | bare thread, model only | 6.081 s | 9.235 s | 11.597 s |
| A1 | + `developerInstructions` = `TRANSLATOR_INSTRUCTIONS` | 4.649 s | 8.255 s | 12.318 s |
| A2 | + the glossary brief — **the shipped payload** | 4.472 s | 7.770 s | 12.471 s |
| A3 | + `serviceTier` — **the shipped request**, fresh thread | 2.998 s | 4.825 s | 9.122 s |
| A4 | A3 on a thread past `TRANSLATE_ROTATE_TURNS` (turns 101-191) | **1.549 s** | **2.218 s** | 2.991 s |

- **Every candidate the row suspected came back NEGATIVE: the shipped configuration is FASTER than
  the bare thread, not slower.** Paired medians, 95 % bootstrap CIs, all excluding zero — the
  instructions + brief payload **−1.169 s** `[-1.696, -0.598]`, the `serviceTier` request
  **−1.246 s** `[-2.320, -0.430]`, thread age across the rotation boundary **−1.455 s**
  `[-1.827, -1.287]`. Read that last one as its positive twin: **a fresh rotation-boundary turn costs
  +1.455 s**, and it is the only shipped term here that could be removed. Inside the payload the
  split is `A1 − A0` = −0.891 s `[-1.616, -0.259]` for the base instructions against `A2 − A1` =
  −0.134 s `[-1.010, +0.240]` for this 94-character brief → the instructions are attributed, the
  brief increment is refuted on this input, and the prespecified bundled verdict is what P1 reports.
- **`serviceTier` DOES land — that suspicion is retired.** `thread/start` echoed the field on every
  thread opened: `default` for A0-A2, `priority` for A3-A4, matching what each arm requested.
- **The emit path is REFUTED as a lag term by six orders of magnitude.** `turn/completed` read →
  `emit_line` returns, instrumented on the real `CodexTranslator.run → _translate → _turn →
  emit_line` including the `TranscriptFile` write + flush: p50 **5.609 µs**, p90 6.593 µs, max
  139.631 µs over n=100. The p50 is 0.00028 % of a 2 s lag.
- **The residual IS the bare turn, and it dwarfs every isolated term.** Subtracting the three
  attributed deltas from the shipped medians leaves **~5.42 s** of bare model + transport — 5.414 s
  reconstructing fresh A3, 5.419 s reconstructing aged A4, the 6 ms difference being median
  non-additivity rather than a fifth term. No sub-factor inside it was isolated and nothing here says
  which server-side operation owns it.
- **What this explains about the live sessions, and what it does not.** A4 p50 + emit = 1.549 s =
  **77 % of the p50 (2 s) BOTH sessions report**, leaving 0.451 s. A4 p90 + emit = 2.218 s:
  **55 % of session 1's p90 (4 s)**, leaving 1.782 s; **44 % of session 2's p90 (5 s)**,
  leaving 2.782 s. These are descriptive comparisons: transcripts record no thread age or
  rotations. A4 is an aged-thread comparator, also counterfactual past the shipped 100-turn
  rotation; fresh A3 + aged A4 are both published. **The MAXIMUM is no longer a bench question.**
  Session 2's 42 s is the
  recorded wedge-and-recover cascade above, absent from a bench of warm sequential turns.
  The staleness policy skips old queued captions; it is no end-to-end deadline. What stays
  unexplained is the **p90 shoulder**, 1.8-2.8 s of it, which fresh A3's own 9.122 s max shows
  the model can produce on demand with no
  sub-factor isolated.

## Session context learner (D-015)

Learned from the session's own captions, held in memory, discarded at exit. Locked by
`tests/test_context.py`.

- **Candidates are restricted script runs, not n-grams** (`_TERM_RUN`: katakana >=2, kanji 2-8, latin
  at least 2). Japanese is unsegmented, so the restriction is what makes extraction usable at all — over the
  same 81 caption lines, unrestricted n-grams produced 9,613 candidates against 100 for script runs,
  nearly all of the excess being grammar fragments. Cost 4.46 µs/line → runs inline, never a
  background pass.
- **A line of English changes nothing** (`--two-way`; `_plain_language`): the latin term rule is there for
  loanwords inside Japanese, and six English sentences had put `plan, team, the, is` in the brief. A line with
  any Japanese in it still counts. Lock: `test_an_english_line_changes_neither_the_terms_nor_their_lease`.
- **Promotion + lease.** A candidate is promoted after `CONTEXT_TERM_SUPPORT`=3 sightings in distinct
  segments, and trust is a lease (`CONTEXT_TERM_LEASE`=60 segments) each sighting renews, so a term
  the session stops saying leaves the glossary. Every sighting counts as evidence only because
  nothing feeds terms back to the recogniser (`asr-pipeline.md`). A channel that did must discount
  the terms it supplied, or a mis-recognition promotes itself on evidence it manufactured and a term
  the prompt keeps producing renews its own trust forever.
- Bounds: `CONTEXT_MAX_TERMS`=12 · `CONTEXT_TERM_MEMORY`=40 segments of candidate patience. The 12
  was sized for Whisper's 223-token prev-text budget and never re-tuned for the glossary.
- `--context TEXT` is the user's correction channel: NFKC-normalized, trusted at once, never evicted,
  excluded from support accounting, and listed once.
- One consumer: `translator_brief()` rides the thread's `developerInstructions`, never turn text, because turn text is declared translatable
  input; a changed glossary rotates the thread. Under
  two-way, `translator_brief(source)` renders the SAME canonical glossary in the direction asked for
  — `term = rendering` toward English, `rendering = term` toward Japanese — and the reverse brief
  carries PAIRED terms ONLY, the raw `--context` topic line included in that exclusion, an unpaired
  term having no English key to name it by. `_instructions` only renders; `_new_thread` snapshots
  the exact sent brief WITH its successful thread id, after the response names one. An RPC error,
  timeout or missing id keeps both old values, so the next caption retries the unapplied glossary.
  A glossary change rotates the leg whose brief moved and leaves the other leg's thread alone.
  Lock: `test_failed_glossary_rotation_retries_the_unapplied_brief` (both directions).
- **`observe_en` pairs each trusted term with its English spelling, and the pairing is what makes the
  glossary help.** An unpaired list names a term without saying how to write it, and every glossary
  change rotates the codex thread whose own history was holding the spelling → the unpaired list made
  rendering consistency WORSE than no context at all. Evidence rule: exactly one still-unpaired
  trusted term in the JA and exactly one proper noun in the EN, `CONTEXT_EN_SUPPORT`=2 agreeing turns,
  where a proper noun is a capitalized run that is not sentence-initial. Its initial shares the word
  body's Latin alphabet (through `ſ`), so leading `Ō` / `Ī` count like internal macrons; multiword
  runs keep those initials too. Lock: `test_a_mid_sentence_name_with_a_capital_macron_can_pair`.
  Measured over three corpora ×
  3 sessions/arm through the real translator: distinct spellings of one recurring proper noun 1/1/1 in
  **9 of 9** paired sessions against 3/5/2 · 1/1/1 · 4/1/1 unpaired; adequacy held at Δ **−0.018**
  [−0.089, +0.050]. A rendering expires with its term's lease, which is what bounds the dict.
  **That 9-of-9 figure was counted on the RAW EN stream and is not re-derivable in-tree; the
  committed `en_pairing_trace.json` is what is.** `eval_en_pairing.py`'s `raw_spellings` re-derives it
  offline — NO paired term carries more than one supported spelling (`multi_spelled == []`), and the
  census is what says so: ゴン `Gon`×8 and
  神様 `God`×2 clean, 標柱 `Heijū`×9 against one stray `Gon`, カスケ one `Kasuke` and one stray `Gon`
  with neither reaching support. **Never quote a consistency number off `renderings`**: it holds one
  spelling per term by construction, so the mutation that spells ゴン three ways
  (`Gon` → `Gawn`/`Ghone` after `paired_at`) leaves the learned map AND M12.5's STRUCTURAL verdict
  untouched — `trust_identical`, `same_episodes`, `control_paired`, `candidates_paired`, `paired`,
  `dead_pairings`, while the reported `names_at_openings` payloads do move for 4 terms — as the raw
  census goes `distinct` 1 → 3 and `multi_spelled` `[]` → `["ゴン"]`.
- **`_EN_STOP` (the pronoun "I" + its four contractions) and `_EN_SENTENCE` are the shipped fix for
  `標柱 = I`.** English capitalizes its first-person pronoun, so "I" passed the not-sentence-initial
  rule and was the most common sole proper noun in a real run — 20 of the 63 single-proper-noun turns,
  ahead of `Gon` at 17 — briefing the translator to spell a mis-recognised key as a pronoun.
  `_EN_SENTENCE` splits on `(?<=[.!?…])["”’»]*\s+`: `…` ends 20 sentences in that stream, and the
  closing-quote allowance is what keeps `カスケ = Kasuke` learnable where a lookbehind demanding
  `[.!?]` immediately before the whitespace read two sentences as one and shut the gate. The
  quote-opening rule is guarded to openers (`(?:^|(?<=\s))`), since a straight `"` closes with the
  character it opens with and a name after quoted speech would otherwise be discarded.
- **Rejected, never re-propose: a JA-side plausibility test on the KEY.** It drops the correct
  `神様 = God` and removes `標柱 = I` only because 標柱 is kanji, blocking the whole kanji-name class
  (兵十 / 加助), and it cannot work in principle — the defect's key is itself name-shaped.
- **Rejected: LLM-written running summaries and background extractor turns** — codex must never become
  a dependency of the local leg (D-009).
- `_TERM_RUN`'s katakana floor is **2**, matching the kanji floor. Over the 215-caption story a floor
  of 2 admits 10 forms floor 3 rejects and **exactly one reaches support** (ゴン, 40 captions) while
  the other 9 die below it; ごん goes from visible in 3 of its 50 occurrences to 43, and every
  pre-existing trust episode stays identical. The 2-character katakana slot is nearly empty of real
  vocabulary (1 token in 6,879 characters of in-tree JA reference against 70 of 3+ characters) while
  the RECOGNISER fills it, which is exactly where a short native name lands →
  `CONTEXT_TERM_SUPPORT`, not the floor, is what rejects vocabulary. **Honest limit:** one
  katakana-sparse corpus — in a loanword-dense domain (ドア, バス, ケア, メモ) short vocabulary would
  reach support and the support threshold alone stands against it.
- **Honest limits, all measured.** A persistent ASR error recurring 3× IS learned, and `--context`
  is the correction channel. The learner stabilises whatever the recogniser stably produces, which live is often a mis-recognition.
  A hallucinated but genuine proper noun (`Okkawa`, `Anke`) is unreachable by any lexical or
  positional rule; `CONTEXT_EN_SUPPORT` is the only lever there.
- **Simulation is the learner's best case; check a claim against the live arm.** An offline screen
  found 2 dead pairings (鼻腔, イワシ) that do NOT exist against a real translator — a rendering needs
  a proper noun and both keys are ordinary English nouns, while the controls ゴン → `Gon` and 神様 →
  `God` pair in the same run, making it a refutation rather than a null. Two rules the live arm
  exposes: a term the English never pairs never leaves the gate, so it opens on every later sighting
  AND keeps closing its neighbours' openings; and the JA side is arm-independent, since `observe_ja`
  never reads `renderings`. Read a replay's `trusted`, never a raw sighting count — support also needs
  three sightings, each within `CONTEXT_TERM_MEMORY` segments of the one before (the candidate
  lives on its LATEST sighting, so segments 1 / 40 / 79 promote though no 40-segment window holds
  three), and openings saturate at `CONTEXT_EN_SUPPORT` because a paired term leaves the gate.
