"""Estimators learned from the request log (M8 phase 2)."""

from __future__ import annotations

import asyncio
import random
import sqlite3
import time
from contextlib import closing

import pytest

from sallama import learn, sessions
from sallama.config import load_settings
from sallama.learn import BusyClock, Learned, Line, ParkRule, SlotRule
from sallama.manager import WORK_SAMPLES, ModelManager, fit_work, keep_work
from sallama.reqlog import RequestLog

from test_scheduler import sched  # noqa: F401 (fixture)
from test_sessions import SlotEngine, ask, conv, engine_of

MB = 10**6


# ── lines and speeds ─────────────────────────────────────────────────────────
def test_line_says_nothing_before_enough_then_fits():
    line = Line()
    for x in (100, 200, 400, 800):
        line.add(x, 0.05 + x / 1000)
    assert line.at(1000) is None
    line.add(1600, 1.65)
    assert line.at(1000) == pytest.approx(1.05, rel=0.01)
    line.add(0, 5)  # nothing read: not a measurement
    assert line.n == 5


def test_line_never_goes_below_zero_and_forgets():
    line = Line()
    for x, y in ((100, 0.01), (200, 0.1), (300, 0.3), (400, 0.6), (500, 1.0)):
        line.add(x, y)
    assert line.at(1) > 0  # the plain line would be negative here
    same = Line()
    for _ in range(5):
        same.add(1000, 0.5)
    assert same.at(2000) == pytest.approx(1.0)
    for _ in range(300):
        same.add(1000, 0.1)
    assert same.at(1000) == pytest.approx(0.1, rel=0.02)


def test_speeds_are_kept_by_layout():
    known = Learned()
    for n in (1000, 2000, 3000, 4000, 5000):
        known.request(("m", "CUDA0", 0), n, 0, n / 2, 200, 2000, 0)
        known.request(("m", "CUDA0", 12), n, 0, n * 2, 200, 8000, 0)
        known.request(("m", "CUDA0", 0), n, -1, 9e9, 0, 0, 0)  # reuse unknown: not a measurement
    assert known.speeds.read_seconds(("m", "CUDA0", 0), 4000) == pytest.approx(2.0)
    assert known.speeds.read_seconds(("m", "CUDA0", 12), 4000) == pytest.approx(8.0)
    assert known.speeds.read_seconds(("m", "cpu", 0), 4000) is None
    layouts = known.summary()["m"]["layouts"]
    assert layouts["CUDA0"] == {"read_tok_s": 2000, "write_tok_s": 100.0}
    assert layouts["CUDA0, 12 layers of experts in RAM"]["write_tok_s"] == 25.0


# ── parking ──────────────────────────────────────────────────────────────────
def leave(rule, i, *, tokens=8000, back=False, client="c", read_s=4.0):
    case = rule.leaving("m", f"s{i}", client, tokens, read_s, float(i))
    if back:
        assert rule.returned("m", f"s{i}", i + 0.5)
    return case


def test_the_rule_needs_cases_and_a_speed():
    rule = ParkRule(keep_s=5)
    assert leave(rule, 0).advice is None and rule.obey(leave(rule, 1))
    for i in range(2, 40):
        case = leave(rule, i)
    assert case.advice is False
    assert leave(rule, 41, read_s=None).advice is None  # reading speed unknown


def test_caches_that_come_back_are_parked_and_others_are_not():
    rule = ParkRule(keep_s=5)
    for i in range(0, 80, 2):
        big, small = leave(rule, i, back=True), leave(rule, i + 1, tokens=600, read_s=0.4)
    assert big.advice is True and small.advice is False
    s = rule.summary("m")
    assert s["not_worth"] > 20 and s["gain_s"] > 0 and not s["behind"]


def test_one_client_can_differ_from_the_others():
    rule = ParkRule(keep_s=5)
    for i in range(0, 80, 2):
        leave(rule, i, client="chat", back=True)
        leave(rule, i + 1, client="batch")
    assert leave(rule, 80, client="chat").advice is True
    assert leave(rule, 81, client="batch").advice is False


def test_a_rule_that_loses_is_not_followed(monkeypatch):
    monkeypatch.setattr(learn, "SAVE_S", 1.0)  # dear enough to skip on a low rate
    rule = ParkRule(keep_s=5)
    for i in range(40):
        leave(rule, i)
    rule.score.clear()  # nothing won lately to make up for a loss
    lost = 0
    for i in range(40, 60):  # habits change: now they all come back
        case = leave(rule, i, back=True, read_s=9.0)
        lost += case.advice is False
    assert lost and "m" in rule.behind and rule.obey(learn.Case(0, "m", "", 1, 1, 0, False))
    for i in range(60, 400):  # and change back: the score recovers, without parking having depended on it
        leave(rule, i)
    assert "m" not in rule.behind


def test_some_are_parked_all_the_same():
    rule = ParkRule()
    case = learn.Case(0, "m", "", 600, 0.2, 0.0, False)
    assert sum(rule.obey(case) for _ in range(100)) == 100 // learn.EXPLORE


def test_restored_but_not_reused_is_worth_less():
    rule = ParkRule()
    for _ in range(60):
        rule.reused("m", 0.0)
    assert rule.leaving("m", "s", "", 8000, 4.0, 0.0).worth_s < 0.2


def test_on_a_random_day_it_beats_parking_everything():
    rng = random.Random(1)
    rule, today, ours = ParkRule(keep_s=50), 0.0, 0.0
    for i in range(1500):
        tokens = rng.choice((700, 1500, 6000, 20000))
        back = rng.random() < (0.5 if tokens > 5000 else 0.03)
        case = rule.leaving("m", f"s{i}", "", tokens, tokens / 2000, float(i))
        won = back * case.worth_s - case.save_s
        today, ours = today + won, ours + (won if rule.obey(case) else 0.0)
        if back:
            rule.returned("m", f"s{i}", float(i))
    assert ours > today + 50


# ── the log ──────────────────────────────────────────────────────────────────
def test_replayed_from_the_log(tmp_path):
    log = RequestLog(tmp_path / "requests.db")
    log.open()
    now = time.time()
    for i in range(12):
        log.parked("m", f"back{i}", tokens=8000, nbytes=1, seconds=0.3, at_unload=False, client="c")
        log.park_ended("m", f"back{i}", "restored", 0.1)
        log.park_skipped("m", f"gone{i}", tokens=600, client="c")
        log.parked("m", f"unload{i}", tokens=8000, nbytes=1, seconds=9, at_unload=True)
    log.park_missed("m", "gone0", 1800)
    log.close()
    log.open()
    known = Learned()
    known.replay(*log.history(now - 60), now + 3600)
    assert known.parks.rate("m", "c", 8000) > 0.7 and known.parks.rate("m", "c", 600) < 0.3
    assert known.parks.save["m"].at(8000) == pytest.approx(0.3)
    assert known.parks.restore["m"].at(8000) == pytest.approx(0.1)
    assert known.parks.returns[("m", "c", 9)].back > 0  # the one that was missed
    log.close()


def test_a_file_of_the_first_version_gets_the_new_columns(tmp_path):
    with closing(sqlite3.connect(tmp_path / "requests.db")) as db, db:
        db.execute("CREATE TABLE parks (at REAL, model TEXT, cache BLOB, at_unload INTEGER, tokens INTEGER, "
                   "bytes INTEGER, seconds REAL, outcome TEXT, outcome_at REAL)")
        db.execute("INSERT INTO parks VALUES (?, 'm', x'00', 0, 5000, 1, 0.2, 'expired', 0)", (time.time(),))
    for _ in range(2):  # and only once
        log = RequestLog(tmp_path / "requests.db")
        log.open()
        log.parked("m", "f", tokens=1, nbytes=1, seconds=0.1, at_unload=False, client="c")
        log.close()
    assert log.dropped == 0
    log.open()
    assert len(log.history(0)[1]) == 3
    log.close()


# ── in the manager ───────────────────────────────────────────────────────────
def never_back(manager):
    """What makes the rule say no: these caches never came back."""
    layout = ("chat:7b", manager._loaded["chat:7b"].spec.device or "", 0)
    for n in (1000, 2000, 3000, 4000, 5000):
        manager.learned.speeds.add(layout, n, n / 1000, 0, 0)
    for size in (2500, 3000):
        for _ in range(40):
            manager.learned.parks.count("chat:7b", "x", size, False)


@pytest.mark.parametrize("mode", ["off", "suggest", "apply"])
def test_self_tune(sched, mode):  # noqa: F811
    api, admin, settings, manager = sched
    manager._engine_factory = SlotEngine
    admin.post("/admin/set", json={"model": "chat:7b", "key": "parallel", "value": "1"})
    assert admin.post("/admin/scheduler/set", json={"key": "self_tune", "value": mode}).status_code == 200
    assert settings.scheduler.self_tune == mode and load_settings(settings.config_path).scheduler.self_tune == mode
    ask(api, "A")
    never_back(manager)
    ask(api, "B")  # A leaves slot 0
    a = sessions.from_messages(None, conv("A")).key
    parks = manager.learned.parks
    if mode == "apply":
        assert engine_of(manager).saved == [] and manager.parking.get("chat:7b", a) is None
    else:
        assert engine_of(manager).saved == [0] and manager.parking.get("chat:7b", a).tokens == 3000
    assert (parks.cases["chat:7b"], len(parks.pending)) == ((0, 0) if mode == "off" else (0, 1))
    ask(api, "A")  # back after all: counted, parked or not
    if mode != "off":
        assert parks.cases["chat:7b"] == parks.spared["chat:7b"] == 1 and parks.gained["chat:7b"] < 0
    learned = admin.get("/admin/history").json()
    assert learned["self_tune"] == mode and learned["learned"]["chat:7b"]["parking"]["decided"] == (mode != "off")
    manager.reqlog.close()
    with closing(sqlite3.connect(manager.reqlog.path)) as db:
        got = [r[0] for r in db.execute("SELECT outcome FROM parks ORDER BY rowid")]
    assert got[0] == ("missed" if mode == "apply" else "restored")


def test_bad_mode_is_refused(sched):  # noqa: F811
    _, admin, settings, _ = sched
    assert admin.post("/admin/scheduler/set", json={"key": "self_tune", "value": "maybe"}).status_code == 400
    assert settings.scheduler.self_tune == "suggest"


def test_measured_speed_sets_the_cost_of_a_reload(sched):  # noqa: F811
    api, _, settings, manager = sched
    ask(api, "A")
    item = manager._loaded["chat:7b"]
    item.spec.slot_dir = None  # not parked at unload: all of it is read again
    manager.stats.max_prompt = lambda key: 10_000
    guess = manager.reload_seconds("chat:7b", item)
    for n in (1000, 2000, 3000, 4000, 5000):
        manager.learned.speeds.add(manager._layout("chat:7b", item), n, n / 500, 0, 0)
    assert manager.reload_seconds("chat:7b", item) - guess == pytest.approx(20 - 2)
    settings.scheduler.self_tune = "off"
    assert manager.reload_seconds("chat:7b", item) == guess


# ── speech memory ────────────────────────────────────────────────────────────
def test_measured_lengths_are_followed_closely():
    """Parakeet on a 16 GB card, 2026-12-24."""
    seen = [(2.8, 90 * MB), (9.5, 60 * MB), (12.9, 86 * MB), (30, 236 * MB), (120, 901 * MB), (300, 3942 * MB)]
    for s, b in seen[3:]:
        assert fit_work(seen, s) == b
    assert 901 * MB < fit_work(seen, 200) < 3942 * MB
    assert fit_work(seen, 5) == 90 * MB  # never less than shorter audio took
    assert fit_work(seen, 600) >= 2 * 3942 * MB


def test_short_clips_do_not_push_out_a_long_recording():
    samples = [[300.0, 4e9], [300.0, 5e9, 1.0]] + [[3.0 + i / 100, 5e7] for i in range(100)]
    kept = keep_work(samples)
    assert kept[:2] == samples[:2] and kept[2:] == samples[-WORK_SAMPLES:]


# ── slots ────────────────────────────────────────────────────────────────────
L = ("chat:7b", "CUDA0", 0)


def written(rule, layout, busy, tok_s, n=6, *, size=2000, at=0.0):
    for _ in range(n):
        rule.add(layout, at, size, 200, 200 / tok_s, busy, 0.0)


def test_busy_clock_averages_the_time_asked():
    clock = BusyClock(now=0.0)
    for by, at in ((1, 10), (1, 14), (-1, 16), (-1, 20)):
        clock.change(by, at)
    assert clock.average(10, now=20) == pytest.approx(1.2)
    assert clock.average(2, now=16) == pytest.approx(2.0)
    assert clock.average(1000, now=20) == pytest.approx(12 / 20)  # since it started
    assert clock.average(0, now=20) == 0


def test_one_more_slot_when_requests_wait_and_slots_help():
    rule = SlotRule()
    for i in range(4):
        rule.add(L, 100.0 + i, 9000, 0, 0.0, 0.0, 5.0)
    ask = dict(base=2, most=4, now=200.0)
    assert rule.advise(L, 2, **ask) is None  # speed not known
    written(rule, L, 1, 71)
    written(rule, L, 2, 59)
    written(rule, L, 1.5, 1)  # neither one nor two: not counted
    advice = rule.advise(L, 2, **ask)
    assert advice.slots == 3 and advice.speed == pytest.approx(118) and advice.expected == pytest.approx(165)
    assert advice.ctx == 3 * 9000
    assert rule.advise(L, 2, base=2, most=2, now=200.0) is None
    assert rule.advise(L, 2, base=2, most=4, now=200.0 + 2 * 86400) is None  # they waited long ago
    rule.refused[("chat:7b", 3)] = 150.0
    assert rule.advise(L, 2, **ask) is None
    rule.refused.clear()
    rule.answered("chat:7b")
    assert rule.advise(L, 2, **ask) is None


def test_a_slot_that_does_not_help_goes():
    rule = SlotRule()
    written(rule, L, 2, 59)
    written(rule, L, 3, 40)  # 120 in all: no faster than 118
    advice = rule.advise(L, 3, base=2, most=4, now=0.0)
    assert advice.slots == 2 and "40" not in advice.reason
    assert rule.advise(L, 3, base=3, most=4, now=0.0) is None  # never below the settings
    written(rule, L, 3, 50, n=200)
    assert rule.advise(L, 3, base=2, most=4, now=0.0) is None


@pytest.fixture
def slots(sched, monkeypatch):  # noqa: F811
    """chat:7b loaded with 2 slots; requests have waited for a third."""
    api, admin, settings, manager = sched
    manager._engine_factory = SlotEngine
    fake = manager.estimate
    monkeypatch.setattr(manager, "estimate", lambda model, spec, gpus, cap=True: fake(model, spec, gpus))
    admin.post("/admin/scheduler/set", json={"key": "self_tune", "value": "apply"})
    settings.completion_defaults.ctx_size = 16384  # the model takes 32768
    ask(api, "A")
    item = manager._loaded["chat:7b"]
    assert item.spec.parallel == 2
    layout, rule = manager._layout("chat:7b", item), manager.learned.slots
    written(rule, layout, 1, 70)
    written(rule, layout, 2, 60)

    def wait(size=10_000):
        for _ in range(4):
            rule.add(layout, time.time(), size, 0, 0.0, 0.0, 5.0)
        manager._loaded["chat:7b"].last_used -= 100

    wait()
    return api, admin, settings, manager, rule, layout, wait


def test_slots_change_when_idle_and_are_kept(slots):
    api, admin, settings, manager, rule, layout, wait = slots
    manager._loaded["chat:7b"].last_used = time.time()
    api.portal.call(manager._tune_slots)
    assert manager._loaded["chat:7b"].spec.parallel == 2  # just used
    manager._loaded["chat:7b"].last_used -= 100
    api.portal.call(manager._tune_slots)
    item = manager._loaded["chat:7b"]
    assert item.spec.parallel == 3 and len(item.slots) == 3 and manager.gate("chat:7b").capacity == 3
    assert item.restored_tokens  # A's cache came along
    assert item.spec.ctx_size == 32768 and not manager.pending_restart(item)
    written(rule, layout, 3, 55)
    api.portal.call(manager._tune_slots)
    manager.reqlog.close()
    [c] = manager.reqlog.changes()
    assert (c["before"], c["slots"], c["outcome"], c["expected"]) == (2, 3, "kept", 170) and c["measured"] == 165
    other = ModelManager(settings, manager.store, engine_factory=SlotEngine, gpu_reader=manager._gpu_reader)

    async def restarted():
        other.start()
        await asyncio.sleep(0)
        spec = other.spec(manager.store.get("chat:7b"))
        await other.shutdown()
        return spec.parallel

    assert asyncio.run(restarted()) == 3
    settings.scheduler.self_tune = "suggest"
    assert manager.spec(item.model).parallel == 2


def test_slots_that_do_not_help_are_undone(slots):
    api, admin, settings, manager, rule, layout, wait = slots
    api.portal.call(manager._tune_slots)
    assert manager._loaded["chat:7b"].spec.parallel == 3
    written(rule, layout, 3, 41)
    wait()
    api.portal.call(manager._tune_slots)
    assert manager._loaded["chat:7b"].spec.parallel == 2
    wait()
    api.portal.call(manager._tune_slots)  # refused for a week
    assert manager._loaded["chat:7b"].spec.parallel == 2
    manager.reqlog.close()
    [c] = manager.reqlog.changes()
    assert c["outcome"] == "undone" and c["measured"] == 123


@pytest.mark.parametrize("why", ["suggest", "by hand", "no room", "too long"])
def test_slots_are_left_alone(slots, why, monkeypatch):
    api, admin, settings, manager, rule, layout, wait = slots
    if why == "suggest":
        settings.scheduler.self_tune = "suggest"
        [a] = admin.get("/admin/history").json()["advice"]
        assert (a["model"], a["slots"], a["advised"]) == ("chat:7b", 2, 3)
    elif why == "by hand":
        admin.post("/admin/set", json={"model": "chat:7b", "key": "parallel", "value": "2"})
        manager._loaded["chat:7b"].last_used -= 100
    elif why == "too long":  # three such requests do not fit in what the model takes
        for _ in range(60):
            wait(20_000)
    else:
        monkeypatch.setattr(manager, "estimate", lambda *a, **kw: {0: 10**12})
    api.portal.call(manager._tune_slots)
    assert manager._loaded["chat:7b"].spec.parallel == 2 and manager.tuned == {}


def test_a_load_that_fails_goes_back(slots):
    api, admin, settings, manager, rule, layout, wait = slots
    load = manager.load

    async def fails(key, *a, **kw):
        raise RuntimeError("out of memory")

    manager.load = fails
    api.portal.call(manager._tune_slots)
    manager.load = load
    assert manager.tuned == {}
    ask(api, "A")
    assert manager._loaded["chat:7b"].spec.parallel == 2


def test_waits_and_busy_slots_reach_the_log(sched):  # noqa: F811
    api, _, _, manager = sched
    ask(api, "A")
    manager.reqlog.close()
    with closing(sqlite3.connect(manager.reqlog.path)) as db:
        [(busy, waited)] = db.execute("SELECT busy_avg, slot_wait_s FROM requests").fetchall()
    assert 0 < busy <= 1 and waited == 0  # the fake engine claims a longer time than it took
