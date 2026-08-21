import asyncio
import logging
import os

import pytest

from jupyterlab_live_content.ws_api import LiveContentManager
from jupyterlab_live_content.ws_schema import ServerUpdate


class FakeClient:
    """Stand-in for a websocket handler; records broadcast payloads."""

    def __init__(self):
        self.sent = []

    def write_message(self, payload):
        self.sent.append(payload)


def make_manager(root="/tmp/live-root"):
    return LiveContentManager(root_dir=root, log=logging.getLogger("test"))


def _emit(mgr, path):
    """Route a coarse server_update synchronously (no ContentsManager)."""
    mgr._route(path, ServerUpdate(path=path))


def test_broadcast_only_reaches_subscribed_clients():
    mgr = make_manager()
    c1, c2 = FakeClient(), FakeClient()
    mgr.add_client(c1)
    mgr.add_client(c2)

    mgr.subscribe(c1, "a.txt")
    mgr.subscribe(c2, "a.txt")
    mgr.subscribe(c2, "b.txt")

    _emit(mgr, "a.txt")
    assert [m["path"] for m in c1.sent] == ["a.txt"]
    assert [m["path"] for m in c2.sent] == ["a.txt"]

    _emit(mgr, "b.txt")
    assert len(c1.sent) == 1  # not subscribed to b.txt
    assert len(c2.sent) == 2

    # A path nobody has open reaches nobody.
    _emit(mgr, "unopened.txt")
    assert len(c1.sent) == 1
    assert len(c2.sent) == 2


def test_unsubscribe_and_disconnect_stop_updates():
    mgr = make_manager()
    c1 = FakeClient()
    mgr.add_client(c1)
    mgr.subscribe(c1, "a.txt")

    mgr.unsubscribe(c1, "a.txt")
    _emit(mgr, "a.txt")
    assert c1.sent == []

    # Re-subscribe then fully disconnect: the client is dropped from all paths.
    mgr.subscribe(c1, "a.txt")
    mgr.remove_client(c1)
    _emit(mgr, "a.txt")
    assert c1.sent == []


def test_to_api_path():
    root = "/tmp/live-root"
    mgr = make_manager(root)
    assert mgr._to_api_path(os.path.join(root, "sub", "f.txt")) == "sub/f.txt"
    assert mgr._to_api_path(root) is None  # the root itself
    assert mgr._to_api_path("/etc/passwd") is None  # outside root


def test_to_os_path_rejects_paths_outside_root(tmp_path):
    mgr = make_manager(str(tmp_path))
    assert mgr._to_os_path("sub/notebook.ipynb") == str(
        tmp_path / "sub" / "notebook.ipynb"
    )
    assert mgr._to_os_path("../outside.ipynb") is None


@pytest.mark.asyncio
async def test_watchers_follow_subscriptions_and_share_directories(tmp_path):
    notebooks = tmp_path / "notebooks"
    notebooks.mkdir()
    first = notebooks / "first.ipynb"
    second = notebooks / "second.ipynb"
    first.write_text("{}")
    second.write_text("{}")

    mgr = make_manager(str(tmp_path))
    c1, c2 = FakeClient(), FakeClient()
    mgr.add_client(c1)
    mgr.add_client(c2)

    # A connected client alone does not start a filesystem watcher.
    assert mgr._watch_tasks == {}

    mgr.subscribe(c1, "notebooks/first.ipynb")
    parent = str(notebooks)
    first_task = mgr._watch_tasks[parent]
    assert mgr._watched_paths[parent] == {"notebooks/first.ipynb"}

    # Files in the same directory share one non-recursive watcher.
    mgr.subscribe(c2, "notebooks/second.ipynb")
    assert mgr._watch_tasks[parent] is first_task
    assert mgr._watched_paths[parent] == {
        "notebooks/first.ipynb",
        "notebooks/second.ipynb",
    }

    mgr.unsubscribe(c1, "notebooks/first.ipynb")
    assert parent in mgr._watch_tasks
    assert mgr._watched_paths[parent] == {"notebooks/second.ipynb"}

    # The watcher is cancelled after the last open file in its directory closes.
    mgr.remove_client(c2)
    assert parent not in mgr._watch_tasks
    assert parent not in mgr._watched_paths
    await asyncio.sleep(0)
    assert first_task.cancelled()


@pytest.mark.asyncio
async def test_stop_cancels_all_directory_watchers(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    (first_dir / "a.txt").write_text("")
    (second_dir / "b.txt").write_text("")

    mgr = make_manager(str(tmp_path))
    client = FakeClient()
    mgr.subscribe(client, "first/a.txt")
    mgr.subscribe(client, "second/b.txt")
    tasks = list(mgr._watch_tasks.values())

    mgr.stop()
    assert mgr._watch_tasks == {}
    assert mgr._watched_paths == {}
    await asyncio.sleep(0)
    assert all(task.cancelled() for task in tasks)
