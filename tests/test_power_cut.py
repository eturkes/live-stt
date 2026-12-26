"""The meter names the firmware's power cut, and the reproducer can refute it as the cause."""

import asyncio
import logging
import math
import random
import threading
import time

import pytest

import live_stt
from tests import eval_power_cut as reproducer

FULL, CUT = 20_000_000, 6_000_000


def test_each_cut_and_each_return_is_logged_once(monkeypatch, tmp_path, caplog):
    """Seeded: over any run of readings, unreadable ones included, one line per change."""
    caplog.set_level(logging.INFO, logger=live_stt.logger.name)
    limit = tmp_path / "limit"
    monkeypatch.setattr(live_stt, "POWER_LIMIT_FILE", limit)
    draw = random.Random(20261225)  # noqa: S311
    for _ in range(200):
        caplog.clear()
        cut, expected = False, []
        for _ in range(draw.randrange(1, 12)):
            watts = draw.choice([20, 20, 37, 6.000001, 6, 6, 0, None])
            was = cut
            if watts is None:
                limit.unlink(missing_ok=True)
            elif watts == 0:
                limit.write_text("")
            else:
                limit.write_text(f"{round(watts * 1e6)}\n")
                cut = watts == 6
            if cut != was:
                expected.append(logging.WARNING if cut else logging.INFO)
            assert live_stt._log_power_cut(was) is cut
        assert [r.levelno for r in caplog.records] == expected


def test_a_session_on_a_hot_laptop_says_why_its_captions_stall(monkeypatch, tmp_path, caplog):
    limit = tmp_path / "limit"
    limit.write_text(f"{CUT}\n")
    monkeypatch.setattr(live_stt, "POWER_LIMIT_FILE", limit)
    monkeypatch.setattr(live_stt, "_STDOUT_TTY", False)
    monkeypatch.setattr(live_stt, "METER_LOG_INTERVAL", 0)
    ticks = 0
    real_sleep = asyncio.sleep

    async def tick(_delay):
        nonlocal ticks
        ticks += 1
        if ticks >= 5:
            state.stopping = True
        await real_sleep(0)

    monkeypatch.setattr(live_stt.asyncio, "sleep", tick)
    state = live_stt.State()

    asyncio.run(live_stt.meter(state, live_stt.AudioQueue()))
    assert ticks == 5
    assert caplog.text.count("too hot and cut its processor power to 6 W") == 1


@pytest.mark.parametrize(
    ("rows", "watts", "expected"),
    [
        ([(34.7, True), (0.8, False)], [20.0, 6.0], 0),
        ([(34.7, True), (3.6, False)], [20.0, 6.0], 1),  # a slow decode at full power
        ([(3.6, False)], [20.0, 20.0], 1),
        ([(0.8, False)], [20.0, 20.0], 2),  # no cut: the run says nothing
    ],
)
def test_the_reproducer_can_refute_the_cut_as_the_cause(rows, watts, expected):
    decodes = [{"seconds": seconds, "cut": cut} for seconds, cut in rows]
    limits = [(float(i), w, 70.0) for i, w in enumerate(watts)]
    assert reproducer.verdict(decodes, limits) == expected


def test_a_decode_belongs_to_the_cut_it_overlaps():
    limits = [(0.0, 20.0, 71.0), (1.0, 6.0, 73.0), (2.0, 6.0, 72.0), (3.0, 20.0, 61.0)]
    assert not reproducer.cut_during(limits, 0.1, 0.9)
    assert reproducer.cut_during(limits, 0.5, 1.5)  # begins before the cut
    assert reproducer.cut_during(limits, 2.1, 2.9)  # no reading inside: the last one stands
    assert reproducer.cut_during(limits, 2.5, 3.5)  # ends after it
    assert not reproducer.cut_during(limits, 3.1, 4.0)
    assert reproducer.onsets(limits) == [73.0]


def _zones(root, temperatures):
    """The kernel's thermal zones, numbered in the order given."""
    for number, (name, milli_c) in enumerate(temperatures.items(), 1):
        (zone := root / f"thermal_zone{number}").mkdir()
        (zone / "type").write_text(f"{name}\n")
        (zone / "temp").write_text(f"{milli_c}\n")


def test_a_watched_run_knows_its_cut_and_leaves_no_thread(monkeypatch, tmp_path):
    limit = tmp_path / "limit"
    monkeypatch.setattr(live_stt, "POWER_LIMIT_FILE", limit)
    monkeypatch.setattr(reproducer, "THERMAL", tmp_path)
    _zones(tmp_path, {"INT3400 Thermal": 20000, "SEN1": 73050, "SEN2": 58050})
    before = threading.active_count()
    with reproducer.watch() as limits:  # another machine: no such file
        assert threading.active_count() == before
    assert limits == [] and not reproducer.cut_during(limits, 0.0, time.monotonic())

    limit.write_text(f"{CUT}\n")
    begin = time.monotonic()
    with reproducer.watch() as limits:
        while not limits:
            time.sleep(0.01)
    assert threading.active_count() == before
    assert limits[0][1:] == (6.0, 73.05)
    assert reproducer.cut_during(limits, begin, time.monotonic())


@pytest.mark.parametrize("place", range(3))
def test_the_board_sensor_is_found_by_name_wherever_the_boot_numbered_it(
    monkeypatch, tmp_path, place
):
    monkeypatch.setattr(reproducer, "THERMAL", tmp_path)
    assert math.isnan(reproducer.board_c())  # another machine
    others = [("INT3400 Thermal", 20000), ("SEN2", 58050)]
    _zones(tmp_path, dict([*others[:place], ("SEN1", 62050), *others[place:]]))
    assert reproducer.board_c() == 62.05
