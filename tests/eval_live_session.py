"""The shipped CLI on the host: a real terminal, the real PipeWire, a virtual microphone.

    python3 tests/eval_live_session.py [NAME ...]

Runs on the HOST (from the container: `flatpak-spawn --host --directory=<the repo's host path>`), on
its own python (stdlib alone), and starts `live-stt` as the user does, in a pty, under the host
venv, NPU, GPU and codex login. The microphone = the monitor of a null sink that plays the
pinned clips over a noise floor at -60 dBFS (exact zeros mean a muted microphone to live-stt); what
`--playback` hears plays into null sinks too, so no loudspeaker gives a sound. Sessions (NAME):

- list | device   `--list-devices`; `--device N` on PipeWire's own input.
- default         two clips → SRC + TGT, on the screen and in the saved transcript.
- output | nosave `-o PATH` twice into one file; `--no-save`; Ctrl+C before any speech = no file.
- gpu | two-way   `--asr-device GPU`, alone and with English in between under `--two-way`.
- respawn         codex is killed: the next captions come back; Ctrl+C lands inside a sentence.
- hangup          the terminal window closes: the last line still gets its translation.
- parakeet        `--engine parakeet`, Ctrl+C inside a long block.
- medium | best   `--level`: startup, both lines of each piece, no piece left to the local text.
- playback        `--playback`, the default output moved to another sink and back.

Exit 1 = a failed check, printed with the session's screen. The audio defaults are put back and the
files the sessions made in `transcripts/` deleted. ~6 min, ~35 codex turns; nothing else on the NPU
or GPU, no live-stt running. A person still judges how it feels: the delay, a real room, real keys
and plugs.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import pty
import random
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLIPS, SAVED = ROOT / "spike/backends/cache", ROOT / "transcripts"
JFK_URL = "https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac"
JFK_SHA256 = "63a4b1e4c1dc655ac70961ffbf518acd249df237e5a0152faae9a4a836949715"
FEED, MIC, OUT = "live_stt_feed", "live_stt_mic", ("live_stt_out_a", "live_stt_out_b")
CTRL_C = b"\x03"
FLOOR = 33  # noise amplitude of 32768: -60 dBFS
BIN = f"{Path.home()}/.local/bin:/home/linuxbrew/.linuxbrew/bin"  # a login shell's, for uv + codex


def sh(command: str) -> str:
    done = subprocess.run(command, shell=True, capture_output=True, text=True)  # noqa: S602
    return (done.stdout + done.stderr).strip()


def talk(clip: str, sink: str = FEED) -> subprocess.Popen:
    return subprocess.Popen(["pw-play", "--target", sink, str(CLIPS / clip)])  # noqa: S603, S607


def play(clip: str, sink: str = FEED) -> None:
    if talk(clip, sink).wait():
        raise SystemExit(f"pw-play {clip} failed")


class Session:
    """One live-stt in its own terminal."""

    def __init__(self, *args: str, target: str | None = None):
        env = {**os.environ, "TERM": "xterm-256color", "PATH": f"{BIN}:{os.environ['PATH']}"}
        if target:
            env["PIPEWIRE_ALSA"] = f'{{ target.object = "{target}" }}'
        self.before = set(SAVED.iterdir())
        self.raw, self.rc, self.made = "", None, {}
        self.clean = False  # exit 0 and no process left
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.chdir(ROOT)
            command = ["direnv", "exec", str(ROOT), "uv", "run", "--no-sync", "live-stt", *args]
            os.execvpe(command[0], command, env)  # noqa: S606
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 200, 0, 0))

    @property
    def screen(self) -> str:
        return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", self.raw).replace("\r", "\n")

    def lines(self, tag: str) -> list[str]:
        """The published lines of one tag, by number; a status line repeats none of them."""
        found = dict(re.findall(rf"^\s*({tag} \d+)(?: <!>)?: (\S.*?)\s*$", self.screen, re.M))
        return list(found.values())

    def read(self, seconds: float, until: str | None = None) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if until and re.search(until, self.screen):
                return True
            if self.fd < 0 or not select.select([self.fd], [], [], 0.05)[0]:
                continue
            try:
                data = os.read(self.fd, 65536)
            except OSError:
                break
            if not data:
                break
            self.raw += data.decode("utf-8", "replace")
        return bool(until and re.search(until, self.screen))

    def heard(self, count: int, tag: str = "TGT") -> bool:
        return self.read(30, rf"{tag} {count}(?: <!>)?: ")

    def tree(self) -> list[int]:
        """Every process below this session."""
        parents: dict[int, list[int]] = {}
        for p in filter(str.isdigit, os.listdir("/proc")):
            try:
                stat = Path(f"/proc/{p}/stat").read_text()
            except OSError:
                continue
            parents.setdefault(int(stat.rsplit(")", 1)[1].split()[1]), []).append(int(p))
        found, todo = [], [self.pid]
        while todo:
            below = parents.get(todo.pop(), [])
            todo += below
            found += below
        return found

    def codex(self) -> list[int]:
        return [p for p in self.tree() if b"app-server" in Path(f"/proc/{p}/cmdline").read_bytes()]

    def stop(self, key: bytes | None = CTRL_C) -> None:
        """Ctrl+C, or with no key the terminal window closes. Ends whatever outlives the session:
        an orphan would hold the audio lock and go on hearing the real microphone."""
        tree = self.tree()
        if key:
            os.write(self.fd, key)
        else:
            os.close(self.fd)
            self.fd = -1
        end = time.monotonic() + 60
        while time.monotonic() < end and self.rc is None:
            self.read(0.1)
            done, status = os.waitpid(self.pid, os.WNOHANG)
            self.rc = os.waitstatus_to_exitcode(status) if done else None
        left = [p for p in [self.pid, *tree] if Path(f"/proc/{p}").exists()]
        for p in left:
            os.kill(p, signal.SIGKILL)
        self.clean = self.rc == 0 and not left
        self.made = {p.suffix: p.read_text("utf-8") for p in self.files()}

    def new(self) -> list[Path]:
        return sorted(set(SAVED.iterdir()) - self.before)

    def files(self) -> list[Path]:
        """This session's own files: another one's can appear beside them."""
        named = re.search(r"Transcript: (\S+)\.txt", self.screen)
        return [p for p in self.new() if named and p.stem == Path(named[1]).name]


def start(*args: str, target: str | None = None, settle: float = 2.0) -> Session:
    session = Session(*args, target=target)
    if not session.read(240, r"Listening"):
        for p in [*session.tree(), session.pid]:
            os.kill(p, signal.SIGKILL)
        raise SystemExit(f"live-stt did not start:\n{session.screen}")
    session.read(settle)
    return session


def pairs(session: Session, count: int) -> dict[str, bool]:
    """What every translated session owes."""
    return {
        f"{count} SRC and a TGT each": len(session.lines("SRC")) >= count
        and len(session.lines("SRC")) == len(session.lines("TGT")),
        "clean exit": session.clean and "Stopped." in session.screen,
        "no audio dropped": "drop=" not in session.screen + session.made.get(".log", ""),
    }


def two_clips(*args: str, settle: float = 2.0) -> Session:
    session = start(*args, settle=settle)
    play("cv_long.wav")
    session.read(2)
    play("cv_xlong.wav")
    session.heard(2)
    session.stop()
    return session


def cut(session: Session, clip: str, seconds: float) -> bool:
    """Ctrl+C that long into more speech; True = what was still open came out as a line."""
    speech = talk(clip)
    session.read(seconds)
    before = len(session.lines("SRC"))
    session.stop()
    speech.terminate()
    return len(session.lines("SRC")) > before


def list_() -> tuple[Session, dict[str, bool]]:
    session = Session("--list-devices")
    session.read(30)
    session.fd = -1
    session.rc = os.waitstatus_to_exitcode(os.waitpid(session.pid, 0)[1])
    return session, {
        "exit 0": session.rc == 0,
        "an input is listed": " in, " in session.screen and "pipewire" in session.screen,
    }


def device() -> tuple[Session, dict[str, bool]]:
    listed = Session("--list-devices")
    listed.read(30)
    os.waitpid(listed.pid, 0)
    index = re.search(r"^[>*< ]*(\d+) pipewire,", listed.screen, re.M)
    number = index[1] if index else "?"
    session = start("--device", number, "--no-save", "--no-translate", target=MIC)
    play("cv_long.wav")
    session.heard(1, "SRC")
    session.stop()
    return session, {
        "the device is named": f"Mic: #{number} pipewire @" in session.screen,
        "it hears": len(session.lines("SRC")) == 1,
        "no TGT": not session.lines("TGT"),
    }


def default() -> tuple[Session, dict[str, bool]]:
    session = two_clips()
    saved = session.made.get(".txt", "")
    both = session.lines("SRC") + session.lines("TGT")
    return session, {
        **pairs(session, 2),
        "the transcript holds each line": bool(both) and all(line in saved for line in both),
        "one file": len(session.new()) == 1,
    }


def output() -> tuple[Session, dict[str, bool]]:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "stt.txt"
        for clip in ("cv_long.wav", "cv_med.wav"):
            session = start("-o", str(path))
            play(clip)
            session.heard(1)
            session.stop()
        text = path.read_text("utf-8")
        return session, {
            **pairs(session, 1),
            "both sessions stand in the file": (text.count("SRC 1"), text.count("TGT 1")) == (2, 2),
            "nothing in transcripts/": not session.new(),
        }


def nosave() -> tuple[Session, dict[str, bool]]:
    early = start(settle=0)
    early.stop()
    session = start("--no-save", "--no-translate")
    play("cv_long.wav")
    session.heard(1, "SRC")
    session.stop()
    return session, {
        "says so": "Transcript: not saved (--no-save)" in session.screen,
        "it hears": len(session.lines("SRC")) == 1,
        "no file": not session.new(),
        "none from a session without speech": early.clean and not early.new(),
    }


def gpu() -> tuple[Session, dict[str, bool]]:
    session = two_clips("--asr-device", "GPU", "--save-log")
    return session, {**pairs(session, 2), "on the GPU": "OpenVINO GPU" in session.screen}


def two_way(*args: str, settle: float = 2.0) -> tuple[Session, dict[str, bool]]:
    session = start("--two-way", "--save-log", *(args or ("--asr-device", "GPU")), settle=settle)
    for clip in ("cv_long.wav", "jfk.flac", "cv_kana.wav"):
        play(clip)
        session.read(2)
    session.heard(len(session.lines("SRC")))
    session.read(6)
    session.stop()
    sources, targets = session.lines("SRC"), session.lines("TGT")
    kana = [bool(re.search(r"[぀-ヿ]", line)) for line in sources]
    return session, {
        **pairs(session, 3),
        "Japanese, English, Japanese": kana[:1] + kana[-1:] == [True, True] and not all(kana),
        "each in the other language": len(targets) == len(kana)
        and all(bool(re.search(r"[぀-ヿ]", t)) != k for t, k in zip(targets, kana, strict=True)),
    }


def respawn() -> tuple[Session, dict[str, bool]]:
    session = start("--save-log")
    play("cv_long.wav")
    session.heard(1)
    servers = session.codex()
    for server in servers:
        os.kill(server, signal.SIGKILL)
    session.read(3)
    play("cv_med.wav")
    session.read(12)
    play("cv_xlong.wav")
    session.heard(3)
    last = cut(session, "retention_probe.wav", 7)
    return session, {
        "codex ran and was killed": len(servers) == 1,
        "translation comes back": "translation restored: codex app-server respawned"
        in session.screen,
        "the sentence Ctrl+C cut has its line": last,
        "and its translation": f"TGT {len(session.lines('SRC'))}: " in session.screen,
        "clean exit": session.clean and "Stopped." in session.screen,
    }


def hangup() -> tuple[Session, dict[str, bool]]:
    session = start()
    play("cv_long.wav")
    session.heard(1, "SRC")
    session.stop(None)
    saved = session.made.get(".txt", "")
    return session, {
        "clean exit": session.clean,
        "SRC and TGT saved": "SRC 1" in saved and "TGT 1" in saved,
    }


def parakeet() -> tuple[Session, dict[str, bool]]:
    session = start("--engine", "parakeet")
    last = cut(session, "stress_med.wav", 18)
    return session, {**pairs(session, 2), "the block Ctrl+C cut has its line": last}


def medium() -> tuple[Session, dict[str, bool]]:
    session = two_clips("--level", "medium", "--save-log", settle=4)
    return session, {
        **pairs(session, 2),
        "its hearer": "Hearing: Cohere Transcribe 2.0 on OpenVINO GPU" in session.screen,
        "none left to the local text": "heard locally"
        not in session.made.get(".txt", "heard locally"),
    }


def best() -> tuple[Session, dict[str, bool]]:
    session, checks = two_way("--level", "best", settle=8)
    return session, {
        **checks,
        "its hearer": "Hearing: gpt-6.3-astra via codex app-server" in session.screen,
        "none left to the local text": "heard locally"
        not in session.made.get(".txt", "heard locally"),
    }


def playback() -> tuple[Session, dict[str, bool]]:
    links, (first, second) = [], OUT
    sh(f"pactl set-default-sink {first}; sleep 0.5")
    session = start("--playback", "--save-log")
    for number, sink in enumerate((first, second, first), 1):
        sh(f"pactl set-default-sink {sink}; sleep 0.7")
        links.append(f"{sink}:monitor_FL" in sh("pw-link -l"))
        play("cv_long.wav", sink)
        session.heard(number)
    session.stop()
    return session, {**pairs(session, 3), "the links follow the output": all(links)}


SESSIONS = {
    "list": list_, "device": device, "default": default, "output": output, "nosave": nosave,
    "gpu": gpu, "two-way": two_way, "respawn": respawn, "hangup": hangup, "parakeet": parakeet,
    "medium": medium, "best": best, "playback": playback,
}  # fmt: skip


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # the defaults come back then too
    names = sys.argv[1:] or list(SESSIONS)
    if unknown := set(names) - set(SESSIONS):
        raise SystemExit(f"no such session: {', '.join(sorted(unknown))}")
    if not (CLIPS / "jfk.flac").exists():
        flac = urllib.request.urlopen(JFK_URL, timeout=30).read()  # noqa: S310
        if hashlib.sha256(flac).hexdigest() != JFK_SHA256:
            raise SystemExit("jfk.flac is not the pinned one")
        (CLIPS / "jfk.flac").write_bytes(flac)
    with tempfile.TemporaryDirectory() as folder:
        floor = Path(folder) / "floor.wav"
        rng = random.Random(7)  # noqa: S311
        with wave.open(str(floor), "wb") as out:
            out.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
            noise = (round(rng.gauss(0, FLOOR)) for _ in range(48000 * 20))
            out.writeframes(b"".join(struct.pack("<h", n) for n in noise) * 45)
        kinds = ("sink", "source")
        held = {k: sh(f"pw-metadata -n default 0 default.configured.audio.{k}") for k in kinds}
        modules = [
            sh(f"pactl load-module module-null-sink sink_name={sink}") for sink in (FEED, *OUT)
        ]
        modules.append(
            sh(f"pactl load-module module-remap-source master={FEED}.monitor source_name={MIC}")
        )
        hum = subprocess.Popen(["pw-play", "--target", FEED, str(floor)])  # noqa: S603, S607
        failed = 0
        try:
            sh(f"sleep 1; pactl set-default-source {MIC}; sleep 0.5")
            for name in names:
                session, checks = SESSIONS[name]()
                missed = [what for what, ok in checks.items() if not ok]
                print("FAIL" if missed else "pass", name, "| " + "; ".join(missed or checks))
                if missed:
                    failed += 1
                    print(session.screen[-3000:])
                    print(json.dumps(session.made, indent=1, ensure_ascii=False))
                sys.stdout.flush()
                for path in session.files():
                    path.unlink()
        finally:
            hum.terminate()
            for module in reversed(modules):
                sh(f"pactl unload-module {module}")
            for kind, was in held.items():
                value = re.search(r"value:'(\{.*\})'", was)
                key = f"default.configured.audio.{kind}"
                if value:
                    sh(f"pw-metadata -n default 0 {key} '{value[1]}' Spa:String:JSON")
                else:
                    sh(f"pw-metadata -n default -d 0 {key}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
