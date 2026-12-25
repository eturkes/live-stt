#!/usr/bin/env python3
"""Re-derive what a live session did, from the files that session already wrote.

Numbered source/target lines and transcript notes give pairing, lag and
translation-lifecycle evidence. An optional stderr log adds failures, backlog
high-water counters and screened-caption drops. Quota, RSS and instantaneous
queue clearance are not recorded by either input.

No hardware, weights or network. The screen is imported from the shipped app,
so a threshold change moves this report with it.

    uv run python session_report.py [TRANSCRIPT ...] [--log FILE ...] [--json]

The screen sweep rebinds `live_stt.CAPTION_REPEAT_UNIT_CHARS` around the real
`repeat_span`, the same way `tests/eval_term_census.py --floor` rewrites the
shipped `_TERM_RUN`: one implementation, measured at several settings.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import live_stt as app

# Current `SRC`/`TGT` plus legacy `JA`/`EN`; `-- note` is unnumbered. The held
# marker is non-capturing so the four established consumer groups stay fixed.
_EVENT = re.compile(r"^\[([^\]]+)\] (SRC|TGT|JA|EN) (\d+)(?: <!>)?: (.*)$")
_NOTE = re.compile(r"^\[([^\]]+)\] -- (.*)$")
# `[2026-09-04 14:38:49,538] ERROR message`; the comma is logging's msec sep.
_LOG = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+\] (\w+) (.*)$")

_STALE = re.compile(
    r"^caption (\d+) not translated: (queued \d+ s, over TRANSLATE_MAX_STALENESS_S)$"
)
_DECLINED = re.compile(r"^caption (\d+) not translated: (.*)$")
_BLOCK_FAIL = re.compile(r"^translation failed \((.*)\); (?:source|JA)-only for this block$")
# The prefix is optional: sessions predating the `_disable` rewrite logged the
# bare reason, so a corpus spans both spellings of the same event.
_DISABLED = re.compile(
    r"^(?:translation disabled: )?(.*?); (?:source|JA)-only "
    r"(?:while translation is off|for the rest of the session)$"
)
_RESTORED = re.compile(r"^translation restored: (.*)$")
# `--level best`: the level before the first line, then each piece the local text stood in for.
_LEVEL = re.compile(r"^level: (.*)$")
_LOCAL = re.compile(r"^heard locally: (\d+)$")
_PEAK = re.compile(r"^backlog peak:(.*)$")
# `session: <transcript path>`, the run's own start, or `not saved (--no-save)`.
_SESSION = re.compile(r"^session: (.*)$")
# `caption dropped (<defect>): <=24 chars>…`. Non-greedy, so the split lands on
# the FIRST `): ` -- a defect string may carry a bare `)` and a caption may carry
# the whole separator, and only this anchor survives both.
_DROPPED = re.compile(r"^caption dropped \((.*?)\): (.*)$")
# Set from --two-way: a transcript records no per-line decode language (`screen`).
TWO_WAY = False

# Why a published caption never got a target line. Ordered by how much the evidence
# pins it down: a logged decline is certain, a trailing gap is an inference.
STALE = "stale"  # queue delay made a target misleading beside newer captions
DECLINED = "declined"  # the caption's own text; the screen refused it
STRIKE = "strike"  # a failure inside the run that disabled the leg
DISABLED = "disabled"  # inside a disable/restore outage, so source-only by design
SHUTDOWN = "shutdown"  # last caption of the session; the drain did not finish
FAILED = "failed"  # isolated transient failure, leg survived
# No TGT, no translation marker, no logged translation event: nothing records a leg at all
# (`--no-translate`, or one unavailable at startup, which by design writes no marker).
UNTRANSLATED = "untranslated"


@dataclass
class Caption:
    n: int
    at: datetime
    text: str
    held: bool = False


@dataclass
class LogEvent:
    at: datetime
    level: str
    body: str


@dataclass
class Session:
    path: str
    src: dict[int, Caption] = field(default_factory=dict)
    tgt: dict[int, Caption] = field(default_factory=dict)
    notes: list[tuple[datetime, str]] = field(default_factory=list)
    events: list[LogEvent] = field(default_factory=list)
    marker_start: datetime | None = None  # `session:` in the log, set by attach_logs
    run: int | None = None  # numbered only when one file contains several runs

    @property
    def name(self) -> str:
        name = Path(self.path).name
        return name if self.run is None else f"{name}#{self.run}"

    @property
    def first_event(self) -> datetime | None:
        times = [c.at for c in self.src.values()] + [c.at for c in self.tgt.values()]
        times += [at for at, _ in self.notes]
        return min(times) if times else None

    @property
    def start(self) -> datetime | None:
        """When the run began -- its own log marker, else the filename.

        `live_stt` logs `session: <path>` at startup whenever stderr is redirected,
        and that is the only exact answer. Without it the filename still covers the
        startup window where a degrade can already fire, because a transcript is
        named for its start time -- but `-o PATH` names the file freely, so an
        unmarked log falls back to the earliest line and understates the start by
        exactly that window.
        """
        if self.marker_start:
            return self.marker_start
        if self.run in {None, 1}:
            try:
                return datetime.strptime(Path(self.path).stem, "%Y-%m-%dT%H-%M-%S")
            except ValueError:
                pass
        return self.first_event


def read_sessions(path: str) -> list[Session]:
    """Split an appended transcript where source numbering restarts.

    Each run owns its own source/target number space. Notes before a restart stay
    with the preceding run unless a log marker establishes the next run's start.
    """
    s = Session(path=path)
    sessions = [s]
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if m := _EVENT.match(line):
                at = datetime.fromisoformat(m.group(1)).replace(tzinfo=None)
                held = line[m.end(3) : m.start(4)] == " <!>: "
                cap = Caption(int(m.group(3)), at, m.group(4), held)
                source = m.group(2) in {"SRC", "JA"}
                if source and s.src and cap.n <= max(s.src):
                    s = Session(path=path)
                    sessions.append(s)
                (s.src if source else s.tgt)[cap.n] = cap
            elif m := _NOTE.match(line):
                # A run above the local level writes its level once, right before its first line.
                if _LEVEL.match(m.group(2)) and s.src:
                    s = Session(path=path)
                    sessions.append(s)
                s.notes.append(
                    (datetime.fromisoformat(m.group(1)).replace(tzinfo=None), m.group(2))
                )
    if len(sessions) > 1:
        for i, s in enumerate(sessions, 1):
            s.run = i
    return sessions


def read_session(path: str) -> Session:
    sessions = read_sessions(path)
    if len(sessions) != 1:
        raise ValueError(f"{path}: multiple runs; use read_sessions()")
    return sessions[0]


def read_log(path: str) -> list[LogEvent]:
    """Parse one redirected stderr log. Unparseable lines are native noise.

    sherpa's `circular-buffer.cc … Overflow!` is written by C++ straight to the
    stream and carries no logging prefix; it is expected (>60 s of unbroken
    speech) and not an event.
    """
    out: list[LogEvent] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if m := _LOG.match(line.rstrip("\n")):
                at = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                out.append(LogEvent(at, m.group(2), m.group(3)))
    return out


def attach_logs(sessions: list[Session], events: list[LogEvent]) -> list[LogEvent]:
    """Give each event to the session that was running when it was written.

    Runs are sequential, so a session owns wall-clock time from its own start
    until the next one starts. Bounding ownership by the last CAPTION instead
    loses exactly the events that matter most: `codex app-server exited` fires
    after the final caption by construction, and one live session's whole cause
    of death sat 1 s past the end of its own span.

    A `session: <path>` marker names the run that wrote it, so a marked log opens
    the window at the real process start rather than at the first caption -- the
    startup drops `-o PATH` sessions lost. A marker naming a transcript this
    report was not given -- `--no-save`, or a file the user did not pass -- opens
    a window owned by NO session, so its events stay unclaimed instead of landing
    on the run before it.
    """
    by_path: dict[Path, list[Session]] = {}
    by_name: dict[str, set[Path]] = {}
    for s in sessions:
        path = Path(s.path).resolve()
        by_path.setdefault(path, []).append(s)
        by_name.setdefault(path.name, set()).add(path)
    marked: list[tuple[datetime, Session | None]] = []
    claimed: set[int] = set()
    markers = sorted(
        [(e, Path(m.group(1)).resolve()) for e in events if (m := _SESSION.match(e.body))],
        key=lambda row: row[0].at,
    )
    for i, (e, path) in enumerate(markers):
        if path not in by_path:
            # A layer-shifted path can still identify one file, not two
            # unrelated same-basename inputs. Appended runs share one path.
            matches = by_name.get(path.name, set())
            path = next(iter(matches)) if len(matches) == 1 else path
        # A silent run still logs a marker. Its window ends at the next marker,
        # so it cannot borrow the first caption of a later use of the same path.
        end = markers[i + 1][0].at if i + 1 < len(markers) else None
        candidates = [(s, s.first_event) for s in by_path.get(path, [])]
        owner = next(
            (
                s
                for s, first in candidates
                if id(s) not in claimed
                and (first is None or (e.at <= first and (end is None or first < end)))
            ),
            None,
        )
        if owner:
            owner.marker_start = e.at
            claimed.add(id(owner))
        marked.append((e.at, owner))
    # A startup note can precede the new run's first SRC (the split point).
    # Log markers disambiguate it from a prior run's shutdown note.
    for runs in by_path.values():
        if len(runs) > 1:
            notes = [(s, note) for s in runs for note in s.notes]
            for s in runs:
                s.notes = []
            for original, note in notes:
                owner = next(
                    (
                        s
                        for s in reversed(runs)
                        if s.marker_start is not None and s.marker_start <= note[0]
                    ),
                    original,
                )
                owner.notes.append(note)
    started = sorted(
        marked + [(s.start, s) for s in sessions if s.start and id(s) not in claimed],
        key=lambda p: p[0],
    )
    unclaimed = []
    for e in events:
        owner = None
        for i, (begin, s) in enumerate(started):
            nxt = started[i + 1][0] if i + 1 < len(started) else None
            if begin <= e.at and (nxt is None or e.at < nxt):
                owner = s
        if owner:
            owner.events.append(e)
        else:
            unclaimed.append(e)
    return unclaimed


def screen(text: str) -> str | None:
    """The shipped screen as the session applied it to a published line.

    A --two-way line decoded under <|en|> never met the latin rule, and one decoded
    under ja passed it at publication, while the transcript says which neither was:
    re-screened under ja, an English line read as a `declined` caption. So a two-way
    session re-runs the loop rule alone -- the shipped screen under a non-ja token.
    """
    return app.caption_defect(text, "en") if TWO_WAY else app.caption_defect(text)


def repeat_span_at(text: str, bound: int) -> int:
    """The shipped `repeat_span` measured at one unit bound."""
    original = app.CAPTION_REPEAT_UNIT_CHARS
    app.CAPTION_REPEAT_UNIT_CHARS = bound
    try:
        return app.repeat_span(text)
    finally:
        app.CAPTION_REPEAT_UNIT_CHARS = original


def _translation_events(s: Session, kind: str, pattern: re.Pattern) -> list[dict]:
    """One lifecycle event per marker/log twin; marker evidence wins."""
    prefix = f"translation {kind}: "
    out = [
        {"at": at, "reason": note[len(prefix) :], "source": "marker"}
        for at, note in s.notes
        if note.startswith(prefix)
    ]
    # Logging precedes emit_note. Whole-second stamps can put their two writes
    # in adjacent buckets; match one-for-one so real attempts stay distinct.
    unmatched = [(r["at"], r["reason"]) for r in out]
    for e in s.events:
        if m := pattern.match(e.body):
            twin = next(
                (
                    i
                    for i, (at, reason) in enumerate(unmatched)
                    if reason == m.group(1) and 0 <= (at - e.at).total_seconds() <= 1
                ),
                None,
            )
            if twin is not None:
                unmatched.pop(twin)
            else:
                out.append({"at": e.at, "reason": m.group(1), "source": "log"})
    return sorted(out, key=lambda d: d["at"])


def find_restores(s: Session) -> list[dict]:
    return _translation_events(s, "restored", _RESTORED)


def _skips(s: Session) -> dict[int, tuple[str, str]]:
    out = {
        int(m.group(1)): (STALE if _STALE.match(e.body) else DECLINED, m.group(2))
        for e in s.events
        if (m := _DECLINED.match(e.body))
    }
    for _, note in s.notes:
        if m := re.fullmatch(r"translation skipped \(stale\): (\d+)", note):
            n = int(m.group(1))
            if n not in out or out[n][0] != STALE:
                out[n] = (STALE, "queue delay over TRANSLATE_MAX_STALENESS_S")
    return out


def find_degrades(s: Session) -> list[dict]:
    """Chronological outages, closed by their next restore; historic inference is explicit.

    Publication precedes translation. The final unpaired source can therefore belong
    to a disable logged after it. Anchor each outage at its own preceding TGT, not
    the last TGT of the whole session. Dequeue times are absent: queued losses inside
    that window remain inferred, unlike the explicit stale/decline evidence.
    """
    out = _translation_events(s, "disabled", _DISABLED)
    restores = find_restores(s)
    skips = _skips(s)
    turns = text_turns(s)
    if not out and not restores and turns:
        trailing = sorted(
            n
            for n in s.src
            if n > max(turns) and n not in s.tgt and n not in skips and not screen(s.src[n].text)
        )
        if len(trailing) >= app.TRANSLATE_MAX_FAILURES:
            out.append(
                {
                    "at": s.src[trailing[app.TRANSLATE_MAX_FAILURES - 1]].at,
                    "reason": f"{app.TRANSLATE_MAX_FAILURES} consecutive failures",
                    "source": "inferred",
                }
            )
    for d in out:
        d["restored_at"] = next((r["at"] for r in restores if r["at"] >= d["at"]), None)
        d["last_tgt"] = max((n for n, c in s.tgt.items() if c.at <= d["at"]), default=0)
        d["three_strike"] = "consecutive failures" in d["reason"]
        candidates = sorted(
            n
            for n, c in s.src.items()
            if n > d["last_tgt"]
            and n not in s.tgt
            and n not in skips
            and c.at <= d["at"]
            and not screen(c.text)
        )
        d["strikes"] = set(candidates[: app.TRANSLATE_MAX_FAILURES]) if d["three_strike"] else set()
    return out


def find_degrade(s: Session) -> dict | None:
    return next(iter(find_degrades(s)), None)


def _counter(peak: str, name: str) -> int:
    """One counter off a rendered `_backlog` string; absent means zero.

    `_backlog` renders a counter only when it is nonzero, so a session that has
    dropped nothing shows no `drop=` at all. The word boundary is what keeps
    `drop` off `tdrop=` and `skip` off `tskip=`, which count different things.
    """
    m = re.search(rf"\b{name}=(\d+)", peak)
    return int(m.group(1)) if m else 0


def _at_caption(c: Caption | None) -> dict | None:
    return None if c is None else {"n": c.n, "at": c.at.isoformat(sep=" "), "text": c.text[:40]}


def attribute_drops(s: Session) -> list[dict]:
    """What surrounded each `backlog peak:` drop increase.

    `drop=` counts backend-sized callback BLOCKS of captured audio, never samples
    and never speech, so every figure here is blocks. The meter re-logs the peak
    whenever the rendered string CHANGES, for any counter, so most peak lines
    carry no drop increase and produce no row.

    A drop means ingestion fell behind, and the live evidence says the correlate
    is a SCREENED caption rather than a long utterance (`asr-pipeline.md`): 16 of
    the 20 publication gaps over 20 s in the one captured session dropped nothing.
    So each increase is placed against the captions that bracket it, the gap
    between them, and the `caption dropped (…)` lines inside that gap -- which is
    the only record a screened caption leaves, having no number and no transcript
    line. Separating the repetition arm from the latin arm is the whole point:
    only the first costs more than real time.

    A drop BEFORE the first caption reaches this function whenever the log carries
    the run's own `session: <path>` marker, which is every capture a current
    live-stt writes. Coverage limit: a log predating that marker still starts the
    session at its filename, so under `-o PATH` -- a free name, no time in it --
    those events stay unclaimed there.
    """
    peaks = [(e.at, m.group(1)) for e in s.events if (m := _PEAK.match(e.body))]
    screened = [
        # `removesuffix`, not `rstrip`: the logger appends exactly one ellipsis
        # after a 24-char head, so a head that already ended in one logs `……`
        # and `rstrip` would eat the caption's own character too.
        (e.at, m.group(1), m.group(2).removesuffix("…"))
        for e in s.events
        if (m := _DROPPED.match(e.body))
    ]
    captions = sorted(s.src.values(), key=lambda c: (c.at, c.n))
    last_event = max((e.at for e in s.events), default=None)

    rows: list[dict] = []
    drop = skip = 0
    for at, body in peaks:
        now, skip_now = _counter(body, "drop"), _counter(body, "skip")
        if now > drop:
            before = next((c for c in reversed(captions) if c.at <= at), None)
            after = next((c for c in captions if c.at > at), None)
            # The window is the publication gap the increase sits in. Open at
            # either end it runs to the session's own edge, because a drop before
            # the first caption or after the last one still has screened captions
            # to answer for.
            lo = before.at if before else (s.start or at)
            hi = after.at if after else max(at, last_event or at)
            rows.append(
                {
                    "at": at.isoformat(sep=" "),
                    "drop": now,
                    "delta": now - drop,
                    "skip_delta": skip_now - skip,
                    "prev": _at_caption(before),
                    "next": _at_caption(after),
                    "gap_s": (
                        None if not (before and after) else (after.at - before.at).total_seconds()
                    ),
                    "screened": [
                        {"at": w.isoformat(sep=" "), "defect": d, "text": t}
                        for w, d, t in screened
                        if lo <= w <= hi
                    ],
                }
            )
        drop, skip = now, skip_now
    return rows


def explain_missing(s: Session, degrades: list[dict] | None = None) -> list[dict]:
    """Why each published caption has no target line; unlogged causes are inferences."""
    skips = _skips(s)
    degrades = find_degrades(s) if degrades is None else degrades
    last_src = max(s.src) if s.src else 0
    strikes = {n for d in degrades for n in d["strikes"]}

    # `translation failed (<type>)` names the exception a turn died on. Second
    # resolution, so it is matched to the caption it followed, not to an exact
    # timestamp: the target would have landed after its source line, never before.
    failures = [
        (e.at, m.group(1) or "TimeoutError") for e in s.events if (m := _BLOCK_FAIL.match(e.body))
    ]

    marked = any(note.startswith("translation ") for _, note in s.notes)
    untranslated = not (text_turns(s) or marked or skips or failures or degrades)

    def failure_near(n: int) -> str | None:
        after = s.src[n].at
        nxt = min((s.src[k].at for k in s.src if k > n), default=None)
        for at, cause in failures:
            if at >= after and (nxt is None or at <= nxt):
                return cause
        return None

    rows = []
    for n in sorted(set(s.src) - set(s.tgt)):
        text = s.src[n].text
        defect = screen(text)
        cause = failure_near(n)
        degrade = next(
            (
                d
                for d in reversed(degrades)
                if n > d["last_tgt"]
                and (d["restored_at"] is None or s.src[n].at <= d["restored_at"])
            ),
            None,
        )
        # Explicit skips outrank interval inference; while the leg is down the
        # text screen is only a counterfactual, reported separately below.
        if n in skips:
            why, detail = skips[n]
        elif n in strikes:
            why, detail = STRIKE, f"failure that spent a strike ({cause or 'cause not logged'})"
        elif degrade:
            why, detail = DISABLED, str(degrade["reason"])
        elif untranslated:
            why, detail = UNTRANSLATED, "no translation on record for the whole session"
        elif defect:
            why, detail = DECLINED, defect
        elif cause:
            why, detail = FAILED, f"transient failure ({cause}), leg recovered"
        elif n == last_src:
            why, detail = SHUTDOWN, "last caption; TGT did not drain before exit"
        else:
            why, detail = FAILED, "transient failure, leg recovered"
        rows.append(
            {
                "n": n,
                "at": s.src[n].at.isoformat(sep=" "),
                "why": why,
                "detail": detail,
                # A strike today's screen would refuse never reaches the
                # translator, so it cannot spend one of TRANSLATE_MAX_FAILURES.
                "screened_now": defect is not None,
                "chars": len(text),
                "text": text[:40],
            }
        )
    return rows


def hearing(s: Session) -> dict | None:
    """A run above the local level: the pieces the local text stood in for, and the outages."""
    level = next((m.group(1) for _, note in s.notes if (m := _LEVEL.match(note))), None)
    if level is None:
        return None
    return {
        "level": level,
        "local": [int(m.group(1)) for _, note in s.notes if (m := _LOCAL.match(note))],
        "events": [
            {"at": at.isoformat(sep=" "), "event": note}
            for at, note in s.notes
            if note.startswith("hearing ")
        ],
    }


def text_turns(s: Session) -> dict[int, Caption]:
    """The translation leg's targets: at best the hearer's come with their source, and say
    nothing about that leg or its lag. Below best that leg translates every line."""
    above = hearing(s)
    if above is None or above["level"] != "best":
        return s.tgt
    return {n: s.tgt[n] for n in above["local"] if n in s.tgt}


def lags(s: Session) -> list[tuple[int, float]]:
    turns = text_turns(s)
    return [(n, (turns[n].at - s.src[n].at).total_seconds()) for n in sorted(turns) if n in s.src]


def sweep(caps: list[tuple[str, int, str]], lo: int, hi: int) -> list[dict]:
    """What the repetition screen catches as the unit bound widens.

    Reported as the bound RANGES that share a verdict, each naming the captions
    the widening newly catches. The count alone cannot answer the question the
    bound exists for -- which loop was escaping -- and a 9-character unit
    escaping a bound of 8 is the live defect that set the shipped 13.
    """
    rows: list[dict] = []
    previous: set[tuple[str, int]] = set()
    for bound in range(lo, hi + 1):
        caught = {
            (s, n) for s, n, t in caps if repeat_span_at(t, bound) >= app.CAPTION_REPEAT_MAX_CHARS
        }
        if rows and len(caught) == rows[-1]["caught"]:
            rows[-1]["to"] = bound
            continue
        rows.append(
            {
                "from": bound,
                "to": bound,
                "caught": len(caught),
                "new": [{"session": s, "n": n} for s, n in sorted(caught - previous)],
            }
        )
        previous = caught
    return rows


def build(sessions: list[Session], unclaimed: list[LogEvent]) -> dict:
    names = [s.name for s in sessions]
    labels = {
        id(s): s.name
        if names.count(s.name) == 1
        else s.path + (f"#{s.run}" if s.run is not None else "")
        for s in sessions
    }
    caps = [(labels[id(s)], c.n, c.text) for s in sessions for c in s.src.values()]
    texts = [t for _, _, t in caps]
    survivors = sorted(((app.repeat_span(t), t) for t in texts if not screen(t)), reverse=True)
    lengths = sorted(len(t) for t in texts)
    all_lags = [x for s in sessions for _, x in lags(s)]
    # Split the drops off the SHIPPED verdict rather than restating the latin
    # rule: `caption_defect` returns the repetition reason first and is gated on
    # the decode language, so the subtraction follows --source-lang and --two-way where
    # a copy of the rule silently reported a latin screen an `en` session never ran.
    repetition_drops = sum(1 for t in texts if app.repeat_span(t) >= app.CAPTION_REPEAT_MAX_CHARS)
    combined_drops = sum(1 for t in texts if screen(t))
    latin_only = combined_drops - repetition_drops

    per_session = []
    for s in sessions:
        degrades = find_degrades(s)
        missing = explain_missing(s, degrades)
        outages = [
            {
                "at": d["at"].isoformat(sep=" "),
                "reason": d["reason"],
                "source": d["source"],
                "last_tgt": d["last_tgt"] or None,
                "source_only_after": sum(
                    1
                    for n, c in s.src.items()
                    if n > d["last_tgt"]
                    and n not in s.tgt
                    and (d["restored_at"] is None or c.at <= d["restored_at"])
                ),
            }
            for d in degrades
        ]
        sl = [x for _, x in lags(s)]
        peaks = [e.body for e in s.events if _PEAK.match(e.body)]
        per_session.append(
            {
                "session": labels[id(s)],
                "captions": len(s.src),
                "translated": len(s.tgt),
                "held": sum(c.held for c in s.src.values()),
                "hearing": hearing(s),
                "missing": missing,
                "missing_by_reason": {
                    w: sum(1 for r in missing if r["why"] == w)
                    for w in (STALE, DECLINED, STRIKE, DISABLED, UNTRANSLATED, SHUTDOWN, FAILED)
                    if any(r["why"] == w for r in missing)
                },
                "degrade": next(iter(outages), None),
                "degrades": outages,
                "restores": [
                    {"at": r["at"].isoformat(sep=" "), "reason": r["reason"], "source": r["source"]}
                    for r in find_restores(s)
                ],
                # A peak never clears, so the LAST line is the session's worst.
                "backlog_peak": peaks[-1] if peaks else None,
                "drops": attribute_drops(s),
                "lag_s": (
                    None
                    if not sl
                    else {
                        "pairs": len(sl),
                        "p50": statistics.median(sl),
                        "p90": sorted(sl)[int(len(sl) * 0.9)],
                        "max": max(sl),
                    }
                ),
                # Captions do not identify per-leg turn counts or recovery resets.
                # One-way caption cadence is only a proxy; two-way has no global cadence.
                "slow_turns": [
                    {
                        "n": n,
                        "lag_s": x,
                        "caption_cadence_proxy": (
                            None if TWO_WAY else n > 1 and (n - 1) % app.TRANSLATE_ROTATE_TURNS == 0
                        ),
                    }
                    for n, x in lags(s)
                    if x >= 6
                ],
            }
        )

    return {
        "sessions": per_session,
        "totals": {
            "sessions": len(sessions),
            "captions": len(texts),
            "translated": sum(len(s.tgt) for s in sessions),
            "held": sum(c.held for s in sessions for c in s.src.values()),
            "missing": sum(len(p["missing"]) for p in per_session),
            "unclaimed_log_events": len(unclaimed),
        },
        "screen": {
            "unit_chars": app.CAPTION_REPEAT_UNIT_CHARS,
            "max_chars": app.CAPTION_REPEAT_MAX_CHARS,
            "latin_ratio": app.CAPTION_LATIN_RATIO,
            "source_lang": "two-way" if TWO_WAY else app.ASR_LANGUAGE,
            "repetition_drops": repetition_drops,
            "latin_drops": latin_only,
            "combined_drops": combined_drops,
            "sweep": sweep(caps, 1, 24),
            "longest_surviving": [{"span": sp, "text": t[:40]} for sp, t in survivors[:5] if sp],
        },
        "length": (
            {}
            if not lengths
            else {
                "p50": lengths[len(lengths) // 2],
                "p90": lengths[int(len(lengths) * 0.9)],
                "p99": lengths[int(len(lengths) * 0.99)],
                "max": lengths[-1],
            }
        ),
        "lag_s": (
            {}
            if not all_lags
            else {
                "pairs": len(all_lags),
                "p50": statistics.median(all_lags),
                "p90": sorted(all_lags)[int(len(all_lags) * 0.9)],
                "max": max(all_lags),
            }
        ),
    }


def render(rep: dict) -> str:
    t = rep["totals"]
    out = [
        f"{t['sessions']} sessions, {t['captions']} captions, "
        f"{t['translated']} translated, {t['held']} held, {t['missing']} without TGT",
        "",
    ]
    for p in rep["sessions"]:
        out.append(
            f"== {p['session']}  {p['captions']} captions, {p['translated']} TGT, {p['held']} held"
        )
        if p["hearing"]:
            h = p["hearing"]
            listed = f" (n={', '.join(map(str, h['local']))})" if h["local"] else ""
            out.append(
                f"   level {h['level']}: {len(h['local'])} of {p['captions']} from the local text"
                f"{listed}"
            )
            out += [f"   {e['at']}  {e['event']}" for e in h["events"]]
        if p["lag_s"]:
            g = p["lag_s"]
            out.append(
                f"   TGT behind SRC: p50 {g['p50']:.0f}s  p90 {g['p90']:.0f}s  max {g['max']:.0f}s"
            )
        for d in p["degrades"]:
            out.append(
                f"   DEGRADE [{d['source']}] {d['at']}  {d['reason']}"
                f"  (last TGT n={d['last_tgt']}, {d['source_only_after']} source-only after)"
            )
        for r in p["restores"]:
            out.append(f"   RESTORE [{r['source']}] {r['at']}  {r['reason']}")
        # The stored body is the whole log line, label included.
        out.append(f"   {p['backlog_peak'] or 'backlog peak: none logged'}")
        if p["drops"]:
            out.append(f"   drops: {len(p['drops'])} increases, {p['drops'][-1]['drop']} blocks")
        for d in p["drops"]:
            begin = f"n={d['prev']['n']}" if d["prev"] else "session start"
            end = f"n={d['next']['n']}" if d["next"] else "session end"
            gap = "gap open" if d["gap_s"] is None else f"gap {d['gap_s']:.1f}s"
            skipped = f"  skip +{d['skip_delta']}" if d["skip_delta"] else ""
            out.append(
                f"     {d['at'][11:]}  +{d['delta']} blocks (drop={d['drop']})"
                f"  {gap}  {begin} -> {end}{skipped}"
            )
            for w in d["screened"]:
                out.append(f"       screened {w['at'][11:]}  {w['defect']}  {w['text']}")
        if p["missing_by_reason"]:
            summary = ", ".join(f"{k}={v}" for k, v in p["missing_by_reason"].items())
            out.append(f"   no TGT: {summary}")
        # A degrade's tail is one event, not N. Listing every caption behind it
        # buries the handful that each lost their target for their own reason.
        groups: list[list[dict]] = []
        for row in p["missing"]:
            if row["why"] == DISABLED:
                if not groups or row["n"] != groups[-1][-1]["n"] + 1:
                    groups.append([])
                groups[-1].append(row)
        for held in groups:
            screened = sum(1 for r in held if r["screened_now"])
            out.append(
                f"     n={held[0]['n']}..{held[-1]['n']}  {DISABLED:<9} {len(held)} inside an "
                f"outage ({screened} the screen would refuse anyway)"
            )
        for row in p["missing"]:
            if row["why"] == DISABLED:
                continue
            flag = " [screened now]" if row["screened_now"] and row["why"] != DECLINED else ""
            out.append(
                f"     n={row['n']:<4} {row['why']:<9} {row['chars']:>4}ch  {row['detail']}{flag}"
            )
        proxies = sum(1 for row in p["slow_turns"] if row["caption_cadence_proxy"])
        cadence = (
            "unavailable (--two-way)"
            if rep["screen"]["source_lang"] == "two-way"
            else f"matches={proxies} (period {app.TRANSLATE_ROTATE_TURNS})"
        )
        out.append(
            f"   slow turns (>=6s): {len(p['slow_turns'])}   caption-number proxy: {cadence}"
        )
        out.append("")

    s = rep["screen"]
    out.append(
        f"screen: unit<={s['unit_chars']} span>={s['max_chars']} "
        f"latin>{s['latin_ratio']}x ({s['source_lang']})  ->  "
        f"{s['repetition_drops']} repetition + {s['latin_drops']} latin"
        f" = {s['combined_drops']} drops"
    )
    out.append("   unit-bound sweep:")
    for r in s["sweep"]:
        span = f"{r['from']}" if r["from"] == r["to"] else f"{r['from']}-{r['to']}"
        new = ", ".join(f"{d['session'].removesuffix('.txt')} n={d['n']}" for d in r["new"])
        out.append(
            f"     bound {span:<7} catches {r['caught']:>3}"
            + (f"   newly: {new}" if r["from"] > 1 and new else "")
        )
    out.append("   longest surviving repetitions:")
    for r in s["longest_surviving"]:
        out.append(f"     {r['span']:>4}ch  {r['text']}")
    if rep["length"]:
        n = rep["length"]
        out.append(
            f"caption length: p50 {n['p50']} p90 {n['p90']} p99 {n['p99']} max {n['max']} chars"
        )
    if rep["lag_s"]:
        g = rep["lag_s"]
        out.append(
            f"TGT behind SRC overall: {g['pairs']} pairs, "
            f"p50 {g['p50']:.0f}s p90 {g['p90']:.0f}s max {g['max']:.0f}s"
        )
    out.append(
        "note: caption-number proxies are not observed rotations. Skipped turns and recovery "
        "resets break caption-to-turn alignment; two-way has independent per-language counters. "
        "Rotation events are not recorded."
    )
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Re-derive a live session from its saved files.")
    ap.add_argument("transcripts", nargs="*", help="Transcript files (default: transcripts/*.txt).")
    ap.add_argument(
        "--log",
        action="append",
        default=[],
        help="Stderr log; repeatable (default: transcripts/*.log + stt.log).",
    )
    ap.add_argument("--json", action="store_true", help="Emit the report as JSON.")
    lang = ap.add_mutually_exclusive_group()
    lang.add_argument(
        "--source-lang",
        choices=["ja", "en"],
        default=app.ASR_LANGUAGE,
        help="Source language the session ran with (default: %(default)s).",
    )
    lang.add_argument(
        "--two-way",
        action="store_true",
        help="The session ran with --two-way: its English lines skip the latin rule.",
    )
    args = ap.parse_args()

    # The transcript records captions, not the flags that produced them, so the
    # language rides the command line. Rebinding the module global is how the
    # shipped screen is re-run rather than re-implemented: without it an `en`
    # session is re-derived under a latin screen the live run never applied.
    app.ASR_LANGUAGE = args.source_lang
    global TWO_WAY
    TWO_WAY = args.two_way

    paths = args.transcripts or sorted(glob.glob("transcripts/*.txt"))
    if not paths:
        # A fresh clone has no transcripts/ and this is not an error: there is
        # simply nothing to report yet.
        print("no transcripts found", file=sys.stderr)
        return 0

    sessions = sorted(
        (s for p in paths for s in read_sessions(p)),
        key=lambda s: (Path(s.path).name, s.run or 0),
    )
    # `--save-log` writes beside the transcripts; stt.log is the `2>` recipe's name.
    logs = args.log or sorted(glob.glob("transcripts/*.log")) + glob.glob("stt.log")
    events: list[LogEvent] = []
    for p in logs:
        events += read_log(p)
    unclaimed = attach_logs(sessions, sorted(events, key=lambda e: e.at))

    report = build(sessions, unclaimed)
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
