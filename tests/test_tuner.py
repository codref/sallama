"""The nightly tuner (M8 phase 4): the simulator, its guards, and what the
manager does with its advice."""

from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from sallama import tuner
from sallama.admin import create_admin_app
from sallama.config import Settings, load_settings
from sallama.manager import ModelManager
from sallama.tuner import Facts, Job, Request, Simulator

from helpers import GB, FakeGpuHost, add_model, model_store

DAY = 86400.0
KNOBS = {"keep_alive": 1800.0, "min_residency": 60.0, "offload_protect": 600.0, "cooldown": 1800.0,
         "park_min_tokens": 512.0}


def req(start, model="a", *, seconds=10.0, session="", prompt=1000, warm=0, moe=0, after=-1, prio="interactive"):
    return Request(start, model, prio, session, seconds, seconds / 2, prompt, warm, 100, moe, after)


def job(requests, facts=None, *, knobs=None, cuts=(), loads=None):
    facts = facts or {"a": Facts([{0: 10 * GB}, {1: 10 * GB}]), "b": Facts([{0: 10 * GB}, {1: 10 * GB}])}
    return Job(sorted(requests, key=lambda r: r.start), list(cuts), facts, {0: 16 * GB, 1: 16 * GB}, loads or {},
               {**KNOBS, **(knobs or {})})


def run(j, **knobs):
    return Simulator(j, knobs).run()


def test_a_model_unloads_when_idle_and_loads_again():
    j = job([req(0), req(1000), req(4000)])
    assert run(j).loads["a"] == 2  # 3000 s later: unloaded
    assert run(j, keep_alive=3600.0).loads["a"] == 1
    assert run(j, keep_alive=60.0).loads["a"] == 3
    j.facts["a"].pinned = True
    assert run(j, keep_alive=60.0).loads["a"] == 1


def test_a_second_model_takes_the_other_gpu_and_a_third_evicts():
    facts = {m: Facts([{0: 10 * GB}, {1: 10 * GB}]) for m in "abc"}
    sim = Simulator(job([req(0, "a"), req(100, "b"), req(1000, "c"), req(1100, "b")], facts), {})
    out = sim.run()
    assert out.loads == {"a": 1, "b": 1, "c": 1}  # c took the place of a, asked for longest ago
    assert out.parts["wait"] == 0


def test_a_shutdown_unloads_whatever_the_settings():
    assert run(job([req(0), req(100)], cuts=[(50.0, "a")])).loads["a"] == 2


def test_a_lost_cache_is_read_again_unless_parked():
    facts = {"a": Facts([{0: 10 * GB}], read_s=0.001)}
    j = job([req(0, session="s", prompt=8000), req(3000, session="s", prompt=9000, warm=8000)], facts)
    assert run(j).parts["read"] == tuner.RESTORE_S  # unloaded at 1813, back within the cool-down
    assert run(j, cooldown=600.0).parts["read"] == pytest.approx(8.0)
    assert run(j, keep_alive=7200.0).parts["read"] == 0


def test_a_busy_model_is_waited_for_and_the_client_asks_later():
    facts = {m: Facts([{0: 10 * GB}], load_s=2.0) for m in "ab"}
    first = [req(0, "a", seconds=100), req(10, "b", seconds=1), req(12, "b", seconds=1, after=1),
             req(14, "b", seconds=1, after=2)]
    out = run(job(first, facts))
    assert out.parts["wait"] == pytest.approx(92)  # once: the two that follow are asked after the first is answered
    for r in first:
        r.after = -1
    assert run(job(first, facts)).parts["wait"] + run(job(first, facts)).parts["load"] > 200


def test_experts_go_to_ram_beside_a_model_in_use_and_come_back():
    facts = {"a": Facts([{0: 10 * GB}]),
             "m": Facts([{0: 12 * GB}], layouts=[(3, {0: 8 * GB}), (6, {0: 5 * GB})], layers=6, slow=1.0)}
    busy = [req(t, "a") for t in range(0, 900, 100)]
    out = run(job([*busy, req(450, "m", seconds=10)], facts))
    assert out.parts["write"] == pytest.approx(5.0)  # all six layers in RAM: twice the 5 s of writing
    assert out.loads == {"a": 1, "m": 1}
    out = run(job([*busy, req(450, "m", seconds=10)], facts), offload_protect=10.0)
    assert out.loads["a"] > 1 and out.parts["write"] == 0
    # Room again (a unloaded at 2800), m idle in between: back on the GPU.
    later = [req(450, "m"), *[req(t, "m") for t in range(1000, 5000, 200)]]
    assert run(job([*busy, *later], facts)).parts["write"] < 5.0 * len(later)


def test_a_model_in_steady_use_moves_back_when_it_gains_much():
    """Requests 20 s apart: never idle for a minute, as on 2026-12-25."""
    def written(layers):
        facts = {"a": Facts([{0: 10 * GB}], keep_alive=300.0),
                 "m": Facts([{0: 12 * GB}], layouts=[(3, {0: 5 * GB})], layers=layers, slow=layers / 3)}  # as slow either way
        return run(job([req(0, "a"), *[req(t, "m") for t in range(100, 2000, 20)]], facts)).parts["write"]

    assert 0 < written(6) < written(30)  # 3 of 6 layers are worth a reload, 3 of 30 are not


def test_a_long_prompt_reloads_with_a_larger_context():
    facts = {"a": Facts([{0: 10 * GB}], ctx=32768, contexts=[(32768, 0), (65536, 2 * GB)])}
    assert run(job([req(0), req(100, prompt=50000), req(200)], facts)).loads["a"] == 2


def two_models_in_turn(days, every=1200.0, start=0.0):
    """One card, and two models asked for in turn: each stays 60 s before the other may replace it."""
    out, t = [], start
    while t < start + days * DAY:
        out += [req(t, "a", seconds=2), req(t + 5, "b", seconds=2)]
        t += every
    return out


def test_the_search_finds_the_setting_that_costs():
    facts = {m: Facts([{0: 10 * GB}], load_s=1.0) for m in "ab"}
    j = job(two_models_in_turn(6), facts)
    j.loads = dict(run(j).loads)
    advice = tuner.advise(j)
    assert advice["change"].get("min_residency", 60) < 60, advice
    assert advice["gain_s"] > 1000 and advice["usual_gain_s"] > 1000
    assert "min_residency" not in tuner.advise(j, {"min_residency"})["change"]  # set by hand


def test_no_advice_from_too_little_or_a_simulation_that_is_off():
    facts = {m: Facts([{0: 10 * GB}], load_s=1.0) for m in "ab"}
    assert "too little" in tuner.advise(job(two_models_in_turn(1), facts))["why_not"]
    j = job(two_models_in_turn(6), facts, loads={"a": 3, "b": 2})
    advice = tuner.advise(j)
    assert not advice["change"] and "simulation is off" in advice["why_not"]


def test_one_bad_day_is_no_reason_to_change():
    facts = {m: Facts([{0: 10 * GB}], load_s=1.0) for m in "ab"}
    calm = [req(d * DAY + h * 600.0, "a", seconds=2) for d in range(10) for h in range(30)]
    j = job([*calm, *two_models_in_turn(0.2, 200.0, start=5.8 * DAY), *two_models_in_turn(0.1, 200.0, 8.9 * DAY)],
            facts)
    chosen = {"min_residency": 0.0}
    days = tuner.by_day(j, chosen)
    assert max(days) > 0.5 * sum(days)
    j = job([*calm, *two_models_in_turn(0.2, 200.0, start=9.1 * DAY), *two_models_in_turn(0.01, 300.0, DAY)], facts)
    j.loads = dict(run(j).loads)
    advice = tuner.advise(j)
    assert not advice["change"] and advice["why_not"]


def test_a_change_is_judged_on_the_days_that_followed():
    facts = {m: Facts([{0: 10 * GB}], load_s=1.0) for m in "ab"}
    after = job(two_models_in_turn(5), facts, knobs={"min_residency": 0.0})
    assert tuner.judge(after, {"min_residency": 60.0}, 0.0)["outcome"] == "kept"
    worse = job(two_models_in_turn(5), facts, knobs={"min_residency": 300.0})
    verdict = tuner.judge(worse, {"min_residency": 60.0}, 0.0)
    assert verdict["outcome"] == "undone" and verdict["measured"] < 0
    assert tuner.judge(worse, {"min_residency": 60.0}, 4 * DAY) is None  # a day is too early


def test_build_measures_speeds_and_leaves_trials_out():
    row = dict(client="x", prio="helper", session="aa", seconds=3.0, wait=1.0, prompt_ms=1000.0, gen_ms=1000.0,
               prompt=1200, cached=200, gen=100, again=0, cause="", moe=0, model="m")
    slow = {**row, "gen_ms": 2000.0, "moe": 5, "seconds": 4.0}
    raw = dict(
        requests=[*({**row, "at": 100.0 + 10 * i} for i in range(6)), *({**slow, "at": 200.0 + 10 * i} for i in range(6)),
                  {**row, "at": 300.0, "client": tuner.OURS}, {**row, "at": 310.0, "model": "gone"},
                  {**row, "at": 320.0, "cached": 0, "again": 200, "cause": "reload"}],
        loads=[[99.0, "m", 2.0], [150.0, "m", 4.0], [160.0, "m", 4.0]], unloads=[[140.0, "m", "idle"], [155.0, "m", "shutdown"]],
        models={"m": {"options": [{"0": GB}], "layers": 10}}, totals={"0": 16 * GB}, knobs=KNOBS)
    j = tuner.build(raw)
    f = j.facts["m"]
    assert len(j.requests) == 13 and f.load_s == 4.0 and j.cuts == [(155.0, "m")] and j.loads == {"m": 3}
    assert f.slow == pytest.approx(2.0)  # half the speed with half of the layers in RAM
    assert j.requests[0].start == 97.0 and j.requests[0].engine_s == 2.0
    assert j.requests[-1].warm == 200 and j.requests[-1].engine_s < 2.0
    assert j.requests[1].after == 0


# ── in the server ────────────────────────────────────────────────────────────

def fill(manager, days=6.0, now=None):
    """A log of two models that take turns on one card."""
    now = now or time.time()
    log = manager.reqlog
    for r in two_models_in_turn(days, start=now - days * DAY):
        name = {"a": "one:7b", "b": "two:7b"}[r.model]
        log._insert("requests", at=r.start + 2, model=name, served_by=name, client="c", ok=1, seconds=2.0, wait_s=0.0,
                    prompt_ms=1000, gen_ms=1000, prompt_tokens=500, cached_tokens=0, gen_tokens=50, again=0, cause="",
                    cpu_moe=0, restored=0, device="", **{"class": "interactive"})
        log._insert("loads", at=r.start, model=name, ok=1, seconds=1.0)
    log.close()
    log.open()


@pytest.fixture
def box(tmp_path):
    settings, store = Settings(home=tmp_path, config_path=tmp_path / "config.yaml"), model_store(tmp_path)
    for name in ("one:7b", "two:7b"):
        add_model(store, name, embedding=False)
    host = FakeGpuHost({"one:7b": 10 * GB, "two:7b": 10 * GB}, totals={0: 16 * GB})

    def manager():
        m = ModelManager(settings, store, engine_factory=host.engine, gpu_reader=host.read)
        m.estimate = lambda model, spec, gpus, cap=True: {0: 10 * GB}
        return m

    return settings, manager


def test_the_manager_suggests_applies_keeps_and_undoes(box, tmp_path):
    settings, make = box

    async def go():
        m = make()
        m.start()
        fill(m)
        report = await m.tune()  # suggest: the default
        assert report["change"]["min_residency"] < 60 and report["before"]["min_residency"] == 60
        assert settings.scheduler.min_residency == 60 and m.reqlog.knob_changes() == []
        settings.scheduler.self_tune = "apply"
        report = await m.tune()
        value = report["change"]["min_residency"]
        assert report["applied"] and settings.scheduler.min_residency == value
        # A reload of the file does not lose it; a restart neither.
        settings.config_path.write_text("scheduler: {self_tune: apply}\n")
        settings.apply(load_settings(settings.config_path))
        assert settings.scheduler.min_residency == value
        await m.shutdown()
        settings.tuned.clear()
        settings.use_tuned()
        assert settings.scheduler.min_residency == 60
        m = make()
        m.start()
        assert settings.scheduler.min_residency == value and m.tuner_report["applied"]
        assert (await m.tune())["why_not"] == "the last change is still on trial"
        # Set by hand: it wins at once, and the change is no longer ours to judge.
        settings.config_path.write_text("scheduler: {self_tune: apply, min_residency: 90}\n")
        settings.apply(load_settings(settings.config_path))
        assert settings.scheduler.min_residency == 90
        await m.tune()
        m.reqlog.close()
        assert {c["outcome"] for c in m.reqlog.knob_changes() if c["knob"] == "min_residency"} == {"by hand"}
        m.reqlog.open()
        await m.shutdown()

    asyncio.run(go())


def test_a_change_that_did_not_help_is_undone(box):
    settings, make = box
    settings.scheduler.self_tune = "apply"

    async def go():
        m = make()
        m.start()
        fill(m)
        at = time.time() - 5 * DAY
        m.reqlog.knob_changed(at, "min_residency", 60.0, 300.0, 50.0)
        m.reqlog.close()
        m.reqlog.open()
        settings.tuned["min_residency"] = 300.0
        settings.use_tuned()
        report = await m.tune()
        assert report["verdict"]["outcome"] == "undone"
        assert settings.scheduler.min_residency == 60 and "min_residency" not in settings.tuned
        m.reqlog.close()
        assert m.reqlog.knob_changes()[0]["outcome"] == "undone"
        m.reqlog.open()
        assert "min_residency" not in (await m.tune())["change"]  # not tried again for a while
        await m.shutdown()

    asyncio.run(go())


def test_it_runs_once_a_night_when_idle(box, monkeypatch):
    settings, make = box

    async def go():
        m = make()
        m.start()
        night = time.mktime((2026, 12, 25, 3, 30, 0, 0, 0, -1))
        assert m._tuner_due(night) and not m._tuner_due(night - 3600)
        m.tuner_report = {"at": night - 1200}
        assert not m._tuner_due(night) and m._tuner_due(night + DAY)
        async with m.use("one:7b"):
            assert not m._tuner_due(night + DAY)
        next(iter(m._loaded.values())).last_used = night + DAY - 60
        assert not m._tuner_due(night + DAY)
        settings.scheduler.self_tune = "off"
        assert not m._tuner_due(night + 3 * DAY)

        async def broken(job):
            raise RuntimeError("no luck")

        m._run_tuner = broken
        await m._tune_tonight()
        assert m.tuner_report["error"] == "no luck" and not m._tuning
        await m.shutdown()

    asyncio.run(go())


def test_admin_and_cli(box, capsys):
    from sallama.cli import _print_tuner

    settings, make = box

    async def go():
        m = make()
        m.start()
        fill(m)
        app = create_admin_app(settings, m.store, m)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://x") as c:
            report = (await c.post("/admin/tune")).json()
            history = (await c.get("/admin/history")).json()
        assert history["tuner"] == report and history["knob_changes"] == []
        _print_tuner(report)
        settings.scheduler.request_log_days = m.reqlog.keep_days = 0
        with pytest.raises(ValueError):
            await m.tune()
        await m.shutdown()

    asyncio.run(go())
    out = capsys.readouterr().out
    assert "saves about" in out and "sallama scheduler min_residency" in out
