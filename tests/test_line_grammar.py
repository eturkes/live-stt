"""U0 line grammar: every published line is `SRC n:` or `TGT n:`, in every mode.

The grading check for queue row 3 unit (0). Red on `d5ec9b7` against unfixed production --
11 failed, 3 passed -- and green on the unit's own commit. The three that pass unfixed are
regression guards rather than witnesses: one number shared by a source line and its target,
legacy `JA`/`EN` transcripts still parsing, and `lag_s` staying TGT - SRC.
"""

from __future__ import annotations

import ast
import asyncio
import io
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pytest

import live_stt as app
import session_report as sr
from tests.test_session_report import event, report, write
from tests.test_streaming import _run_vac, _StubRec, _StubVad


def test_vac_source_line_uses_the_src_tag() -> None:
    lines, _, _ = _run_vac([True] * 40 + [False])

    assert [(tag, seq) for tag, seq, _ in lines] == [("SRC", 1)]


def test_translator_line_uses_the_tgt_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    emitted: list[tuple[str, int, str]] = []
    translator = app.CodexTranslator()
    translator.enabled = True

    async def translate(_source: str) -> str:
        return "Hello."

    monkeypatch.setattr(translator, "_translate", translate)
    monkeypatch.setattr(
        app,
        "emit_line",
        lambda tag, seq, text, _output: emitted.append((tag, seq, text)),
    )
    translator.queue.put_nowait((7, "こんにちは。", None, time.monotonic()))
    translator.queue.put_nowait(None)

    asyncio.run(translator.run())

    assert emitted == [("TGT", 7, "Hello.")]


def test_sherpa_branch_source_line_uses_the_src_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    emitted: list[tuple[str, int, str]] = []
    samples = np.zeros(1600, dtype=np.float32)
    state = app.State()
    state.segment_queue_depth = 1

    monkeypatch.setattr(app, "_decode", lambda _rec, _samples: "こんにちは。")
    monkeypatch.setattr(
        app,
        "emit_line",
        lambda tag, seq, text, _output: emitted.append((tag, seq, text)),
    )

    async def decode() -> None:
        queue: asyncio.Queue = asyncio.Queue()
        queue.put_nowait((0, len(samples), samples))
        queue.put_nowait(None)
        await app._decode_segments(object(), queue, state, None)

    asyncio.run(decode())

    assert emitted == [("SRC", 1, "こんにちは。")]


def _publish_pair(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    transcript = app.TranscriptFile(path)
    translator = app.CodexTranslator(output_file=transcript)
    translator.enabled = True
    script = [True] * 40 + [False]

    async def translate(_source: str) -> str:
        return "Hello."

    monkeypatch.setattr(translator, "_translate", translate)

    async def publish() -> None:
        queue: asyncio.Queue = asyncio.Queue()
        for _ in script:
            queue.put_nowait(np.zeros(1600, dtype=np.float32))
        queue.put_nowait(None)
        await app._vac_segments(
            _StubRec(),
            _StubVad(script),
            1600,
            queue,
            app.State(),
            transcript,
            translator=translator,
        )
        translator.submit_sentinel()
        await translator.run()

    asyncio.run(publish())
    transcript.close()


def test_transcript_file_carries_the_same_grammar_as_the_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "session.txt"
    monkeypatch.setattr(app, "_STDOUT_TTY", False)

    _publish_pair(monkeypatch, path)

    screen = [line.removeprefix("  ") for line in capsys.readouterr().out.splitlines()]
    saved = [line.split("] ", 1)[1] for line in path.read_text(encoding="utf-8").splitlines()]
    assert screen == saved
    assert [line.partition(": ")[0] for line in saved] == ["SRC 1", "TGT 1"]


def test_one_event_stays_one_line_when_the_text_carries_paragraph_breaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A multi-paragraph translation wrote untimestamped continuation lines that
    every reader of these files drops silently: 4 captions of one 2 h session put
    1808 characters outside the grammar. The break collapses at the emit point."""
    path = tmp_path / "session.txt"
    monkeypatch.setattr(app, "_STDOUT_TTY", False)
    transcript = app.TranscriptFile(path)
    app.emit_line("TGT", 9, "First half.\n\n  Second half.\n", transcript)
    transcript.close()

    saved = path.read_text(encoding="utf-8").splitlines()
    screen = [line.removeprefix("  ") for line in capsys.readouterr().out.splitlines()]
    assert saved == [saved[0]]
    assert saved[0].split("] ", 1)[1] == "TGT 9: First half. Second half."
    assert screen == ["TGT 9: First half. Second half."]


@pytest.mark.parametrize("separator", ["\u2028", "\u2029"])
def test_a_lone_trailing_unicode_separator_still_collapses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    separator: str,
) -> None:
    """`splitlines()` yields ONE part for text ending in its only break, and these two
    are no C0/C1 control the sink strips, so the line ended a second, empty line."""
    path = tmp_path / "session.txt"
    monkeypatch.setattr(app, "_STDOUT_TTY", False)
    transcript = app.TranscriptFile(path)
    app.emit_line("SRC", 1, "前" + separator, transcript)
    transcript.close()

    saved = path.read_text(encoding="utf-8").splitlines()
    screen = capsys.readouterr().out.splitlines()
    assert [line.split("] ", 1)[1] for line in saved] == ["SRC 1: 前"]
    assert screen == ["  SRC 1: 前"]


def test_an_ordinary_caption_reaches_the_transcript_byte_for_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The collapse must touch the break-free case not at all. `str.split()` would:
    it folds the full-width U+3000 space that real Japanese captions carry."""
    path = tmp_path / "session.txt"
    monkeypatch.setattr(app, "_STDOUT_TTY", False)
    spoken = "こんにちは　世界  です"
    transcript = app.TranscriptFile(path)
    app.emit_line("SRC", 4, spoken, transcript)
    transcript.close()

    body = path.read_text(encoding="utf-8").splitlines()[0].split("] ", 1)[1]
    assert body == f"SRC 4: {spoken}"


def test_one_number_is_shared_by_a_src_line_and_its_tgt_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "session.txt"
    monkeypatch.setattr(app, "_STDOUT_TTY", False)

    _publish_pair(monkeypatch, path)

    bodies = [line.split("] ", 1)[1] for line in path.read_text(encoding="utf-8").splitlines()]
    numbers = [int(body.partition(": ")[0].split()[1]) for body in bodies]
    assert numbers == [1, 1]


def test_session_report_reads_the_src_tgt_grammar(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "roles",
        [
            event("10:00:01", "SRC", 1, "こんにちは。"),
            event("10:00:03", "TGT", 1, "Hello."),
            event("10:00:10", "SRC", 2, "次の文です。"),
        ],
    )

    session = report([path])["sessions"][0]

    assert (session["captions"], session["translated"]) == (2, 1)
    assert [row["n"] for row in session["missing"]] == [2]


def test_session_report_reads_a_legacy_ja_en_transcript(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "legacy",
        [
            event("10:00:01", "JA", 1, "こんにちは。"),
            event("10:00:03", "EN", 1, "Hello."),
            event("10:00:10", "JA", 2, "次の文です。"),
        ],
    )

    session = report([path])["sessions"][0]

    assert (session["captions"], session["translated"]) == (2, 1)
    assert [row["n"] for row in session["missing"]] == [2]


def test_session_report_reads_a_file_holding_both_grammars(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "mixed",
        [
            event("10:00:01", "SRC", 1, "こんにちは。"),
            event("10:00:03", "TGT", 1, "Hello."),
            event("10:00:10", "JA", 2, "次の文です。"),
            event("10:00:14", "EN", 2, "The next sentence."),
        ],
    )

    session = report([path])["sessions"][0]

    assert (session["captions"], session["translated"]) == (2, 2)
    assert session["missing"] == []
    assert session["lag_s"]["pairs"] == 2


def test_reported_lag_is_tgt_minus_src(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "lag",
        [
            event("10:00:01", "JA", 9, "こんにちは。"),
            event("10:00:05", "EN", 9, "Hello."),
        ],
    )

    lag = report([path])["sessions"][0]["lag_s"]

    assert lag == {"pairs": 1, "p50": 4.0, "p90": 4.0, "max": 4.0}


def test_no_production_emit_site_still_writes_a_ja_or_en_tag() -> None:
    source = Path(app.__file__)
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    stale = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "emit_line"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value in {"JA", "EN"}
        ):
            continue
        stale.append((node.lineno, node.args[0].value))

    assert stale == []


def test_the_shipped_docs_show_the_src_tgt_grammar() -> None:
    readme = (Path(app.__file__).parent / "README.md").read_text(encoding="utf-8")
    required = {"`SRC n:`", "`TGT n:`", "SRC 1:", "TGT 1:"}

    assert {text for text in required if text not in readme} == set()
    assert re.findall(r"\b(?:JA|EN) (?:n|\d+):", readme) == []
    assert "JA-only" not in readme


def _degraded_report(tmp_path: Path) -> dict:
    path = write(
        tmp_path,
        "degraded",
        [
            event("10:00:01", "JA", 1, "一。"),
            event("10:00:03", "EN", 1, "One."),
            event("10:00:10", "JA", 2, "二。"),
            event("10:00:20", "JA", 3, "三。"),
            event("10:00:30", "JA", 4, "四。"),
        ],
    )
    return report([path])


def test_session_report_degrade_json_uses_last_tgt_and_source_only_after(tmp_path: Path) -> None:
    degrade = _degraded_report(tmp_path)["sessions"][0]["degrade"]

    assert degrade is not None
    assert {"last_tgt", "source_only_after"} <= degrade.keys()
    assert {"last_en", "ja_only_after"}.isdisjoint(degrade)
    assert (degrade["last_tgt"], degrade["source_only_after"]) == (1, 3)


def test_session_report_renders_last_tgt_and_source_only_after(tmp_path: Path) -> None:
    rendered = sr.render(_degraded_report(tmp_path))

    assert "(last TGT n=1, 3 source-only after)" in rendered


def test_user_facing_degrade_strings_say_source_only() -> None:
    source = Path(app.__file__)
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    messages: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        is_print = isinstance(node.func, ast.Name) and node.func.id == "print"
        is_log = (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "logger"
        )
        first = node.args[0]
        if (
            (is_print or is_log)
            and isinstance(first, ast.Constant)
            and isinstance(first.value, str)
        ):
            messages.append((node.lineno, first.value))

    stale = [(line, text) for line, text in messages if "JA-only" in text]
    replacements = [(line, text) for line, text in messages if "source-only" in text]
    assert stale == []
    assert len(replacements) >= 6


# Room audio steers both texts and whisper's byte-level vocabulary decodes any control, so
# OSC 52 (clipboard write), OSC 0 (title), CSI (screen clear), C1 CSI and DEL must reach no
# sink intact. Only the terminal-executed bytes go; the printable rest stays as evidence.
_HOSTILE = "字幕\x1b]52;c;ZWNobyBwd25lZA==\x07\x1b[2J\x9b31m\x7f終"


def test_no_control_character_reaches_the_terminal_or_the_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "session.txt"
    monkeypatch.setattr(app, "_STDOUT_TTY", False)
    transcript = app.TranscriptFile(path)
    app.emit_line("SRC", 1, _HOSTILE, transcript)
    app.emit_line("TGT", 1, "Caption\x1b]0;title\x07 end", transcript)
    transcript.close()

    saved = path.read_text(encoding="utf-8")
    screen = capsys.readouterr().out
    for sink in (saved, screen):
        assert not re.search(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]", sink)
    assert [line.split("] ", 1)[1] for line in saved.splitlines()] == [
        "SRC 1: 字幕]52;c;ZWNobyBwd25lZA==[2J31m終",
        "TGT 1: Caption]0;title end",
    ]


def test_the_status_line_keeps_its_own_dim_and_no_other_control() -> None:
    body = app.caption_body("字幕\x1b[2J", "終\x1b]52;c;eA==\x07", 80)

    assert body == f"字幕[2J{app._DIM}終]52;c;eA=={app._UNDIM}"


def test_a_dropped_caption_logs_a_visible_head(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[str] = []
    monkeypatch.setattr(app.logger, "warning", lambda msg, *args: logged.append(msg % args))

    app.drop_caption(app.State(), "\x1b]52;c;" + "あ" * 40, "loop")

    assert logged == ["caption dropped (loop): ]52;c;" + "あ" * 18 + "…"]


# Unicode's own class for C0 + DEL + C1, so the oracle shares nothing with the sinks' regex.
def _is_control(c: str) -> bool:
    return unicodedata.category(c) == "Cc"


_CONTROLS = [chr(i) for i in range(0x100) if _is_control(chr(i))]
_POOLS = [
    _CONTROLS,
    list("字幕はテストー、。　 aZ09];[?m%s"),
    ["\u2028", "\u2029", "\r\n", "\x85"],  # breaks splitlines() folds, two of them no control
    ["\x1b[2J", "\x1b]52;c;eA==\x07", "\x9b31m", app._DIM, app._UNDIM, app._LINE_CLEAR],
    ["\u0301", "\u202e", "\ufeff", "😀", "ｱ", "Ａ"],
]


def _texts(seed: int, n: int):
    """Arbitrary Unicode text, controls and line breaks over-represented.

    Lone surrogates stay out: neither producer can carry one (codex writes Rust strings, the
    recognisers' bindings decode strict UTF-8), and no sink can encode one.
    """
    rng = random.Random(seed)  # noqa: S311 -- a fixed seed, not a secret
    for _ in range(n):
        parts = []
        for _ in range(rng.randrange(30)):
            scalar = rng.randrange(0x110000 - 0x800)
            anything = chr(scalar if scalar < 0xD800 else scalar + 0x800)
            parts.append(rng.choice([anything, *(rng.choice(pool) for pool in _POOLS)]))
        text = "".join(parts)
        # Half the draws lose their controls: the byte-identical half of the contract.
        yield text if rng.random() < 0.5 else "".join(c for c in text if not _is_control(c)), rng


def test_the_control_oracle_is_c0_del_and_c1() -> None:
    assert _CONTROLS == [chr(i) for i in [*range(0x20), *range(0x7F, 0xA0)]]


def test_any_text_publishes_as_one_control_free_line(monkeypatch: pytest.MonkeyPatch) -> None:
    identical = 0
    for text, rng in _texts(20261224, 3000):
        tag, held, tty = rng.choice(["SRC", "TGT"]), rng.random() < 0.5, rng.random() < 0.5
        saved, screen = io.StringIO(), io.StringIO()
        monkeypatch.setattr(app, "_STDOUT_TTY", tty)
        monkeypatch.setattr(sys, "stdout", screen)
        app.emit_line(tag, 7, text, saved, held=held)
        monkeypatch.undo()

        line = saved.getvalue().split("] ", 1)[1].removesuffix("\n")
        assert screen.getvalue() == f"{app._LINE_CLEAR if tty else ''}  {line}\n", repr(text)
        assert saved.getvalue().endswith(f"] {line}\n") and len(line.splitlines()) == 1, repr(text)
        assert not any(map(_is_control, line)), repr(text)
        head = f"{tag} 7{' <!>' if held and tag == 'SRC' else ''}: "
        assert line.startswith(head), repr(text)
        body = line.removeprefix(head)
        # Only controls and break whitespace go; every other character stays, in order.
        assert [c for c in body if not c.isspace()] == [
            c for c in text if not (c.isspace() or _is_control(c))
        ], repr(text)
        if not any(_is_control(c) or c in "\u2028\u2029" for c in text):
            identical += 1
            assert body == text
    assert identical > 300


def test_any_status_line_body_carries_its_own_dim_alone() -> None:
    def width(text: str) -> int:
        return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)

    drawn = _texts(20261225, 6000)
    for (settled, rng), (provisional, _) in zip(drawn, drawn, strict=True):
        room = rng.randrange(60)
        body = app.caption_body(settled, provisional, room)
        shown, dim, tail = body.partition(app._DIM)
        if dim:
            assert tail.endswith(app._UNDIM), repr(body)
            tail = tail.removesuffix(app._UNDIM)
        visible = shown + tail
        assert not any(map(_is_control, visible)), repr(body)

        clean = "".join(c for c in settled + provisional if not _is_control(c))
        unconfirmed = sum(not _is_control(c) for c in provisional)
        assert clean.endswith(visible) and width(visible) <= room
        assert visible == clean or width(clean[-len(visible) - 1 :]) > room
        assert len(tail) == min(unconfirmed, len(visible)) and bool(dim) == bool(tail)


def test_any_dropped_caption_logs_a_control_free_head(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[str] = []
    monkeypatch.setattr(app.logger, "warning", lambda msg, *args: logged.append(msg % args))
    state = app.State()
    for text, _ in _texts(20261226, 3000):
        app.drop_caption(state, text, "loop")
        head = "".join(c for c in text if not _is_control(c))[:24]
        assert logged.pop() == f"caption dropped (loop): {head}…"
    assert state.dropped_captions == 3000
