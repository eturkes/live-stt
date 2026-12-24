"""No caption reaches a codex thread that can hold a tool.

Room audio is untrusted, and codex runs a read-only tool of any MCP server the user's
own config defines without asking. So a thread takes captions only once the server says
it is isolated. The scripted server speaks codex 0.179's side: it isolates a thread that
asks for it after `experimentalApi`, or answers as a server that does not know the field,
answers something else, or refuses.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from collections import Counter
from typing import Any

import pytest

import live_stt
from tests.eval_thread_isolation import model_input
from tests.evaluator_fakes import hermetic_evaluator  # noqa: F401

ANSWERS: dict[str, Any] = {  # what a server that did not isolate the thread may echo
    "ignored": {},
    "false": {"isolatedDynamicTools": False},
    "null": {"isolatedDynamicTools": None},
    "text": {"isolatedDynamicTools": "true"},
    "one": {"isolatedDynamicTools": 1},
    "refused": None,
}


class _Server:
    """One app-server process: `answer` names what its next thread/start replies with."""

    def __init__(self, answer: str = "isolated") -> None:
        self.answer = answer
        self.stdout = asyncio.StreamReader()
        self.stdin = self
        self.returncode: int | None = None
        self.experimental = False
        self.isolated: dict[str, bool] = {}  # thread id -> does it hold no tool
        self.turns: list[str] = []  # the thread each turn/start named
        self.fail = 0

    def _reply(self, message: dict[str, Any]) -> None:
        self.stdout.feed_data((json.dumps(message) + "\n").encode())

    def write(self, data: bytes) -> None:
        message = json.loads(data)
        rid, method, params = message.get("id"), message["method"], message.get("params") or {}
        result: dict[str, Any] | None = {}
        if method == "initialize":
            self.experimental = (params.get("capabilities") or {}).get("experimentalApi") is True
        elif method == "thread/start":
            result = self._open(params)
        if rid is None:
            return
        if result is None:
            self._reply({"id": rid, "error": {"code": -32600, "message": "refused"}})
            return
        self._reply({"id": rid, "result": result})
        if method == "turn/start":
            self.turns.append(params["threadId"])
            if self.fail:
                self.fail -= 1
                self._reply({"method": "error", "params": {}})
                return
            item = {"type": "agentMessage", "text": "translated"}
            self._reply({"method": "item/completed", "params": {"item": item}})
            self._reply({"method": "turn/completed", "params": {"turn": {"status": "completed"}}})

    def _open(self, params: dict[str, Any]) -> dict[str, Any] | None:
        asked = (
            self.experimental
            and params.get("isolatedDynamicTools") is True
            and params.get("environments") == []
            and params.get("baseInstructions") == ""
        )
        answer, self.answer = self.answer, "isolated"
        isolated = answer == "isolated" and asked
        echo = {"isolatedDynamicTools": True} if isolated else ANSWERS.get(answer, {})
        if echo is None:
            return None
        thread_id = f"{id(self)}-{len(self.isolated)}"
        self.isolated[thread_id] = isolated
        tier = live_stt.TRANSLATE_SERVICE_TIER
        return {"thread": {"id": thread_id}, "serviceTier": tier, **echo}

    def close(self) -> None:
        self.returncode = 0
        self.stdout.feed_eof()

    async def wait(self) -> int:
        self.returncode = 0
        return 0

    def kill(self) -> None:
        self.returncode = -9


def _spawning(monkeypatch: pytest.MonkeyPatch, answers: list[str]) -> list[_Server]:
    servers: list[_Server] = []

    async def spawn(*_args: object, **_kwargs: object) -> _Server:
        servers.append(_Server(answers.pop(0) if answers else "isolated"))
        return servers[-1]

    monkeypatch.setattr(live_stt.asyncio, "create_subprocess_exec", spawn)
    return servers


@pytest.mark.parametrize("answer", ANSWERS)
def test_a_server_that_does_not_isolate_leaves_the_session_source_only(monkeypatch, caplog, answer):
    async def scenario() -> None:
        servers = _spawning(monkeypatch, [answer])
        translator = live_stt.CodexTranslator()
        with caplog.at_level(logging.WARNING, logger="live_stt"):
            assert await translator.start() is False
        assert not translator.enabled
        assert await translator._translate("こんにちは。") == ""
        await translator.close()
        assert [s.turns for s in servers] == [[]]  # not even the warm-up
        assert servers[0].returncode is not None

    asyncio.run(scenario())
    (record,) = caplog.records
    assert "source-only" in record.getMessage()


def test_every_caption_rides_an_isolated_thread(monkeypatch):
    """Whatever opens a thread, and whatever the server answers there."""
    monkeypatch.setattr(live_stt, "TRANSLATE_RECOVERY_WAIT_S", 0.0)
    monkeypatch.setattr(live_stt, "TRANSLATE_MAX_RECOVERIES", 10**6)
    answers: list[str] = []
    servers = _spawning(monkeypatch, answers)
    opened: Counter[tuple[str, bool]] = Counter()

    async def scenario(rng: random.Random) -> int:
        translator = live_stt.CodexTranslator(sources=("ja", "en"))

        async def no_wait() -> None:
            return

        monkeypatch.setattr(translator, "_abort_turn", no_wait)  # a real 1 s drain
        assert await translator.start()
        translated = 0
        for _ in range(30):
            source = rng.choice(("ja", "en"))
            answer = rng.choice(("isolated", "isolated", *ANSWERS))
            leg, server, turns = translator._legs[source], servers[-1], 1
            event = rng.choice(("caption", "rotate", "strikes", "exit"))
            if not translator.enabled:
                event = "probe" if translator._alive() else "respawn"
            elif leg.thread_id is None:
                event = "reverse"
            elif event == "rotate":
                leg.turns = live_stt.TRANSLATE_ROTATE_TURNS
            elif event == "strikes":
                server.fail = turns = live_stt.TRANSLATE_MAX_FAILURES
            elif event == "exit":
                server.close()
                assert translator._reader_task is not None
                await translator._reader_task
                event = "respawn"
            if event == "respawn":
                answers.append(answer)
            else:
                server.answer = answer
            if not translator.enabled:
                await translator._recover(source)
            for _turn in range(turns):
                translated += bool(await translator._translate("発話です。", source))
            opened[event, answer == "isolated"] += 1
        await translator.close()
        return translated

    seeds = (random.Random(seed) for seed in range(40))  # noqa: S311
    translated = sum(asyncio.run(scenario(rng)) for rng in seeds)
    for server in servers:
        assert all(server.isolated[thread] for thread in server.turns)
    paths = ("respawn", "probe", "reverse", "rotate")
    assert all(opened[path, kind] > 10 for path in paths for kind in (True, False)), opened
    assert translated > 100


@pytest.mark.parametrize(
    ("extra", "found"),
    [
        ({}, []),
        ({"tools": [{"name": "tabs"}]}, ["tools"]),
        ({"instructions": "You are Codex."}, ["instructions"]),
        ({"input": [{"type": "additional_tools", "tools": []}]}, ["additional_tools"]),
        ({"input": [{"type": "a_later_kind"}]}, ["a_later_kind"]),
    ],
)
@pytest.mark.usefixtures("hermetic_evaluator")
def test_the_evaluator_names_whatever_a_request_adds(extra, found):
    """codex 0.179 leaves `tools` empty and ships them as an input item, so neither alone tells."""
    said = [{"type": "message", "content": [{"type": "input_text", "text": t}]} for t in "ab"]
    turn = [*said, {"type": "configuration_update", "reasoning": {"effort": "low"}}]
    body = {"tools": [], **extra, "input": [*turn, *extra.get("input", [])]}
    assert model_input(body) == (["a", "b"], found)
