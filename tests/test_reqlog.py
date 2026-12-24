"""Request log (M8 phase 1): rows, causes of text read again, retention."""

from __future__ import annotations

import logging
import sqlite3
import stat
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from sallama.admin import create_admin_app
from sallama.api import create_app
from sallama.cli import server_log
from sallama.config import Settings
from sallama.cooldown import Parking
from sallama.manager import ModelManager
from sallama.reqlog import BLOCK, RequestLog, Served
from sallama.scheduler import RequestInfo
from sallama.stats import Event

from helpers import add_model, model_store
from test_chat import EVENTS, TEMPLATE, ChatEngine


def rows(path, sql, *args):
    db = sqlite3.connect(path)
    try:
        return db.execute(sql, args).fetchall()
    finally:
        db.close()


@pytest.fixture
def setup(tmp_path):
    ChatEngine.instances.clear()
    ChatEngine.events, ChatEngine.fail = EVENTS, None
    settings, store = Settings(home=tmp_path), model_store(tmp_path)
    add_model(store, "chat:7b", embedding=False, chat_template=TEMPLATE)
    return settings, store, ModelManager(settings, store, engine_factory=ChatEngine)


@pytest.fixture
def reqlog(tmp_path):
    r = RequestLog(tmp_path / "requests.db")
    r.open()
    yield r
    r.close()


def ask(r, text, session, *, cached=0, slot=0, loaded_at=1.0, tokens=None, at=None, ok=True):
    info = RequestInfo(session=session, served=Served("m", loaded_at, 1, 2), needs={"log_text": text})
    r.event(Event(at or time.time(), "m", "request", ok, 1.0, tokens or len(text) // 4, cached, 10, 100.0,
                  priority="interactive", client="t", slot=slot), info)


def causes(r):
    r.close()
    return rows(r.path, "SELECT cause, again FROM requests ORDER BY rowid")


LONG = "".join(f"line {i} of a long prompt\n" for i in range(800))  # ~20k characters


def test_no_text_is_kept_and_the_file_is_private(reqlog):
    ask(reqlog, "a secret plan " * 200, "h:my-session")
    reqlog.close()
    data = b"".join(p.read_bytes() for p in reqlog.path.parent.glob("requests.db*"))
    assert b"secret" not in data and b"my-session" not in data
    assert stat.S_IMODE(reqlog.path.stat().st_mode) == 0o600


def test_hashes_share_what_prompts_share(reqlog, tmp_path):
    a, b = reqlog.blocks(LONG + "x" * BLOCK), reqlog.blocks(LONG + "y" * BLOCK)
    shared = len(LONG) // BLOCK
    assert a[:shared] == b[:shared] and a[shared] != b[shared]
    assert reqlog.blocks("z" + LONG)[0] != a[0] and reqlog.blocks("short") == []
    other = RequestLog(tmp_path / "other.db")
    other.open()
    assert other.blocks(LONG)[0] != a[0]  # another salt
    other.close()


def test_new_text_and_reused_text_have_no_cause(reqlog):
    ask(reqlog, LONG, "s1")
    ask(reqlog, LONG + "next turn", "s1", cached=len(LONG) // 4)
    assert causes(reqlog) == [("", 0), ("", 0)]


def test_causes_of_text_read_again(reqlog):
    ask(reqlog, LONG, "s1")
    ask(reqlog, LONG + "again", "s1")  # still in slot 0
    ask(reqlog, LONG + "other", "s2", slot=1)
    ask(reqlog, "B" * 9000, "s3")  # takes slot 0
    ask(reqlog, "B" * 9000 + "more", "s3", loaded_at=2.0)
    got = causes(reqlog)
    assert [c for c, _ in got] == ["", "engine", "other_conversation", "", "reload"]
    assert abs(got[1][1] - len(LONG) // 4) < BLOCK // 4 + 2  # all of it, to the block


def test_slot_taken(reqlog):
    ask(reqlog, LONG, "s1")
    ask(reqlog, "B" * 9000, "s2")
    ask(reqlog, LONG + "back", "s1")
    assert [c for c, _ in causes(reqlog)] == ["", "", "slot_taken"]


def test_failed_requests_and_old_text_do_not_count(reqlog):
    ask(reqlog, LONG, "s1", ok=False)  # never read
    ask(reqlog, LONG, "s1", at=time.time() - 2 * 86400)
    ask(reqlog, LONG, "s1")  # read two days ago: no cache lives that long
    assert [c for c, _ in causes(reqlog)] == ["", "", ""]


def test_a_restart_remembers_the_last_day(tmp_path):
    first = RequestLog(tmp_path / "requests.db")
    first.open()
    ask(first, LONG, "s1", loaded_at=1.0)
    first.close()
    second = RequestLog(tmp_path / "requests.db")
    second.open()
    ask(second, LONG, "s1", loaded_at=2.0)
    assert [c for c, _ in causes(second)] == ["", "reload"]


def test_retention_and_off(tmp_path):
    r = RequestLog(tmp_path / "requests.db", keep_days=10)
    r.open()
    ask(r, "old", "s", at=time.time() - 11 * 86400)
    ask(r, "new", "s")
    r.prune(time.time() + 86401)
    r.close()
    assert rows(r.path, "SELECT count(*) FROM requests") == [(1,)]
    off = RequestLog(tmp_path / "off.db", keep_days=0)
    off.open()
    ask(off, "x", "s")
    off.close()
    assert not off.path.exists() and off.summary(0)["models"] == []


def test_a_log_that_cannot_open_is_off(tmp_path):
    (tmp_path / "requests.db").mkdir()
    r = RequestLog(tmp_path / "requests.db")
    r.open()
    ask(r, LONG, "s")
    assert not r.on
    r.close()


def test_parks_and_how_they_end(reqlog, tmp_path):
    import asyncio

    class Engine:
        async def save_slot(self, slot, name):
            (tmp_path / "ram" / "m" / "f" / name).write_bytes(b"x")
            return {"n_saved": 3000, "n_written": 1}

        async def restore_slot(self, slot, name):
            return {"n_restored": 3000}

    async def go():
        p = Parking(tmp_path / "ram", tmp_path / "disk")
        p.observer = reqlog
        for s in ("a", "b", "b"):
            await p.park_slot("m", "f", Engine(), 0, s)
        await p.restore_session("m", "f", Engine(), "a", 0)
        p.sweep(10, 10**9, now=time.time() + 60)

    asyncio.run(go())
    reqlog.close()
    assert rows(reqlog.path, "SELECT outcome, tokens FROM parks ORDER BY rowid") == [
        ("restored", 3000), ("replaced", 3000), ("expired", 3000)]


def test_chat_requests_over_http(setup):
    settings, store, manager = setup
    body = {"model": "chat:7b", "stream": False, "messages": [{"role": "user", "content": LONG}]}
    with TestClient(create_app(settings, store, manager)) as c:
        assert c.post("/api/chat", json=body).status_code == 200
        assert c.post("/v1/chat/completions", json=body).status_code == 200
        admin = TestClient(create_admin_app(settings, store, manager))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            got = admin.get("/admin/history").json()
            if got["models"] and got["models"][0]["requests"] == 2:
                break
            time.sleep(0.05)
        assert got["on"] and got["models"][0]["requests"] == 2 and got["models"][0]["loads"] == 1
    got = rows(settings.home / "requests.db", "SELECT model, served_by, class, slots_busy, slots, ctx > 0, "
                                              "length(blocks) FROM requests")
    assert len(got) == 2
    for r in got:
        assert r[:3] == ("chat:7b", "chat:7b", "interactive") and r[3] == 1 and r[4] >= 1 and r[5] == 1
        assert r[6] >= 8 * (len(LONG) // BLOCK)


def test_nothing_is_written_without_a_server(setup):
    settings, _, manager = setup
    manager.stats.request("chat:7b", seconds=1)
    assert not (settings.home / "requests.db").exists()


def test_server_log_rotates_and_skips_admin_polls(tmp_path):
    h = server_log(tmp_path / "server.log")
    h.setFormatter(logging.Formatter("%(message)s"))
    access = logging.Logger("uvicorn.access")
    access.addHandler(h)
    fmt = '%s - "%s %s HTTP/%s" %d'
    access.info(fmt, "", "GET", "/admin/state", "1.1", 200)
    access.info(fmt, "", "GET", "/admin/state", "1.1", 500)
    access.info(fmt, "", "POST", "/admin/unload", "1.1", 200)
    access.info(fmt, "127.0.0.1:1", "GET", "/api/tags", "1.1", 200)
    lines = (tmp_path / "server.log").read_text().splitlines()
    assert len(lines) == 3 and "500" in lines[0] and "unload" in lines[1] and "tags" in lines[2]
    h.maxBytes = 100
    for _ in range(20):
        access.info("x" * 60)
    assert len(list(tmp_path.glob("server.log*"))) == 5
    h.close()


def test_history_command(setup, monkeypatch, capsys):
    from sallama import cli

    settings, store, manager = setup
    manager.reqlog.open()
    info = RequestInfo(session="s", served=Served("chat:7b", 1.0, 1, 2), needs={"log_text": LONG})
    for busy in (1, 2):
        info.served.slots_busy = busy
        manager.reqlog.event(Event(time.time(), "chat:7b", "request", True, 1.0, 5000, 0, 100, 1000.0, slot=0), info)
    manager.reqlog.close()
    admin = TestClient(create_admin_app(settings, store, manager))

    class Client:
        def __init__(self, settings):
            pass

        def call(self, method, path, **kw):
            r: httpx.Response = admin.request(method, path, **kw)
            return r.json()

    monkeypatch.setattr(cli, "AdminClient", Client)
    monkeypatch.setattr(cli, "load_settings", lambda *_: settings)
    assert cli.main(["history"]) == 0
    out = capsys.readouterr().out
    assert "chat:7b" in out and "in its slot, but not reused" in out and "by slots busy: 1: 100, 2: 100" in out
