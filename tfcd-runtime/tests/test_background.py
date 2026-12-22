import threading
from types import SimpleNamespace

import pytest

from tfcd.background import CAPACITY, Background


def watch(i):
    return dict(
        event="observation",
        agreement="行走",
        clip=i,
        sha256="e" * 64,
        observations={"torso": {"word": "行走"}},
    )


def test_drain_in_order_without_sharing_input():
    delivered = []
    clock = SimpleNamespace(require_all=False, feed=lambda e: dict(channel=e))
    task = Background(clock, delivered.append)
    with task.running():
        e = watch(5)
        task.submit(e)
        e["agreement"] = "changed"
        task.submit({"event": "gap"})
    assert task.accepted == task.processed == 2
    assert delivered[0]["channel"]["agreement"] == "行走"
    assert "observations" not in delivered[0]["channel"]
    assert delivered[1]["channel"] == {"event": "gap"}
    assert 0 < task.peak <= CAPACITY
    with pytest.raises(RuntimeError):
        task.submit(watch(6))


def test_bounded_producer_and_failure():
    entered = threading.Event()
    resume = threading.Event()

    def block(e):
        entered.set()
        assert resume.wait(5)

    task = Background(SimpleNamespace(require_all=False, feed=block), lambda _: None)
    with pytest.raises(RuntimeError, match="queue full"), task.running():
        task.submit(watch(0))
        assert entered.wait(5)
        try:
            for i in range(1, CAPACITY + 2):
                task.submit(watch(i))
        finally:
            resume.set()
    assert task.peak == CAPACITY and task.processed == 1 and not task.worker.is_alive()


def test_callback_fault_and_stale_fail_closed(monkeypatch):
    def fail(_):
        raise OSError("callback broke")

    task = Background(SimpleNamespace(require_all=False, feed=lambda _: dict(status="sim")), fail)
    with pytest.raises(RuntimeError) as caught, task.running():
        task.submit(watch(5))
    assert isinstance(caught.value.__cause__, OSError)
    monkeypatch.setattr("tfcd.background.MAX_WAIT", -1)
    task = Background(SimpleNamespace(require_all=False, feed=fail), fail)
    with pytest.raises(RuntimeError) as caught, task.running():
        task.submit(watch(6))
    assert "stale" in str(caught.value.__cause__)
    assert task.processed == 0
