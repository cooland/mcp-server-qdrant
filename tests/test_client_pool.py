import asyncio
import logging
from unittest.mock import AsyncMock

import pytest

from mcp_server_qdrant import qdrant as qdrant_module
from mcp_server_qdrant.qdrant import (
    QdrantBusyError,
    QdrantClientClosedError,
    QdrantClientExpiredError,
    QdrantClientPool,
)


class FakeClient:
    def __init__(self, location=None, api_key=None, path=None, **kwargs):
        self.location = location
        self.api_key = api_key
        self.path = path
        self.kwargs = kwargs
        self.closed = False

    async def close(self):
        self.closed = True


class FakeTime:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now


@pytest.fixture
def fake_clients(monkeypatch):
    monkeypatch.setattr(qdrant_module, "AsyncQdrantClient", FakeClient)


async def test_same_api_key_reuses_one_client(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=5)
    client = await pool.client("key-a")
    assert await pool.client("key-a") is client
    assert client.api_key == "key-a"


async def test_different_api_keys_get_different_clients(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=5)
    a = await pool.client("key-a")
    b = await pool.client("key-b")
    default = await pool.client()
    assert len({id(a), id(b), id(default)}) == 3
    assert b.api_key == "key-b"
    assert default.api_key is None


async def test_default_api_key_is_used_when_none_given(fake_clients):
    pool = QdrantClientPool(
        "http://localhost:6333", default_api_key="configured", max_size=2
    )
    client = await pool.client()
    assert client.api_key == "configured"
    assert await pool.client() is client
    assert await pool.client("configured") is client


async def test_lru_evicts_least_recently_used_client(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=2)
    first = await pool.client("first")
    second = await pool.client("second")
    assert await pool.client("first") is first
    third = await pool.client("third")
    await asyncio.sleep(0)

    assert second.closed
    assert not first.closed
    assert not third.closed
    assert await pool.client("first") is first
    assert await pool.client("third") is third
    assert await pool.client("second") is not second


async def test_idle_clients_expire_after_ttl(fake_clients, monkeypatch):
    fake_time = FakeTime()
    monkeypatch.setattr(qdrant_module, "time", fake_time)
    pool = QdrantClientPool("http://localhost:6333", max_size=3, ttl=10)

    idle = await pool.client("idle")
    fake_time.now += 5
    fresh = await pool.client("fresh")
    fake_time.now += 7
    new = await pool.client("new")
    await asyncio.sleep(0)

    assert idle.closed
    assert not fresh.closed
    assert not new.closed


async def test_close_all_closes_every_client(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=2)
    first = await pool.client("first")
    second = await pool.client("second")
    await pool.close_all()

    assert first.closed
    assert second.closed
    assert not pool._closing_tasks
    assert not pool._active
    assert await pool.client("first") is not first


async def test_active_counter_is_cleared_after_requests(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=1)
    await pool.client("key-a")
    assert not pool._active

    await pool.client("key-b")
    assert not pool._active


async def test_active_counter_is_cleared_after_ttl_expiry(fake_clients, monkeypatch):
    fake_time = FakeTime()
    monkeypatch.setattr(qdrant_module, "time", fake_time)
    pool = QdrantClientPool("http://localhost:6333", max_size=2, ttl=10)
    entered = asyncio.Event()
    hold = asyncio.Event()

    async def request():
        async with pool.use("key-a"):
            entered.set()
            await hold.wait()

    task = asyncio.create_task(request())
    await entered.wait()

    fake_time.now += 11
    pool.evict_expired()
    await asyncio.sleep(0)

    with pytest.raises(QdrantClientExpiredError):
        await task
    assert not pool._active


async def test_local_mode_ignores_api_key(fake_clients):
    pool = QdrantClientPool(":memory:", max_size=2)
    first = await pool.client("key-a")
    assert await pool.client("key-b") is first
    assert first.api_key is None
    assert first.location == ":memory:"


async def test_ssl_verification_is_enabled_by_default(fake_clients):
    pool = QdrantClientPool("https://qdrant.example.com:6333")
    client = await pool.client()
    assert "verify" not in client.kwargs
    assert "check_compatibility" not in client.kwargs


async def test_ssl_verification_can_be_disabled(fake_clients):
    pool = QdrantClientPool("https://qdrant.example.com:6333", ssl_verify=False)
    client = await pool.client()
    assert client.kwargs["verify"] is False
    assert client.kwargs["check_compatibility"] is False


async def test_use_allows_parallel_requests_for_same_key(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=2)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def first():
        async with pool.use("key-a"):
            entered.set()
            await release.wait()

    first_task = asyncio.create_task(first())
    await entered.wait()

    async with pool.use("key-a") as client:
        assert client.api_key == "key-a"

    release.set()
    await first_task
    assert not pool._active


async def test_use_rejects_request_over_key_concurrency(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=2, key_concurrency=2)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def hold():
        async with pool.use("key-a"):
            entered.set()
            await release.wait()

    tasks = [asyncio.create_task(hold()) for _ in range(2)]
    await entered.wait()
    await asyncio.sleep(0.01)

    with pytest.raises(QdrantBusyError, match="parallel requests"):
        await pool.client("key-a")

    release.set()
    await asyncio.gather(*tasks)
    assert not pool._active


async def test_use_runs_different_keys_in_parallel(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=2)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow():
        async with pool.use("key-a"):
            entered.set()
            await release.wait()

    slow_task = asyncio.create_task(slow())
    await entered.wait()

    async with pool.use("key-b") as client:
        assert client.api_key == "key-b"

    release.set()
    await slow_task


async def test_use_waits_for_free_client_when_pool_is_full(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=1)
    order = []
    entered = asyncio.Event()
    release = asyncio.Event()

    async def first():
        async with pool.use("key-a"):
            entered.set()
            await release.wait()
            order.append("first-done")

    async def second():
        async with pool.use("key-b") as client:
            order.append("second-start")
            return client

    first_task = asyncio.create_task(first())
    await entered.wait()
    second_task = asyncio.create_task(second())
    await asyncio.sleep(0.01)
    assert order == []

    release.set()
    await asyncio.gather(first_task, second_task)
    assert order == ["first-done", "second-start"]


async def test_evict_expired_closes_idle_clients(fake_clients, monkeypatch):
    fake_time = FakeTime()
    monkeypatch.setattr(qdrant_module, "time", fake_time)
    pool = QdrantClientPool("http://localhost:6333", max_size=2, ttl=10)
    client = await pool.client("key-a")

    fake_time.now += 11
    pool.evict_expired()
    await asyncio.sleep(0)
    assert client.closed


async def test_evict_expired_cancels_request_in_use(fake_clients, monkeypatch):
    fake_time = FakeTime()
    monkeypatch.setattr(qdrant_module, "time", fake_time)
    pool = QdrantClientPool("http://localhost:6333", max_size=2, ttl=10)
    entered = asyncio.Event()
    hold = asyncio.Event()
    held = {}

    async def request():
        async with pool.use("key-a") as client:
            held["client"] = client
            entered.set()
            await hold.wait()

    task = asyncio.create_task(request())
    await entered.wait()

    fake_time.now += 11
    pool.evict_expired()
    await asyncio.sleep(0)

    with pytest.raises(QdrantClientExpiredError, match="TTL expired"):
        await task
    assert held["client"].closed

    async with pool.use("key-a") as new_client:
        assert new_client is not held["client"]
        assert not new_client.closed


async def test_error_in_request_closed_by_ttl_becomes_expired_error(
    fake_clients, monkeypatch
):
    fake_time = FakeTime()
    monkeypatch.setattr(qdrant_module, "time", fake_time)
    pool = QdrantClientPool("http://localhost:6333", max_size=2, ttl=10)

    async def request():
        async with pool.use("key-a"):
            fake_time.now += 11
            pool.evict_expired()
            raise RuntimeError("Cannot send a request, as the client has been closed")

    with pytest.raises(QdrantClientExpiredError, match="TTL expired"):
        await request()


async def test_request_fails_when_pool_is_full_and_acquire_times_out(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=1, acquire_timeout=0.05)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def busy():
        async with pool.use("key-a"):
            entered.set()
            await release.wait()

    busy_task = asyncio.create_task(busy())
    await entered.wait()

    with pytest.raises(QdrantBusyError, match="pool is full"):
        await pool.client("key-b")

    release.set()
    await busy_task


async def test_close_errors_are_logged(fake_clients, caplog):
    pool = QdrantClientPool("http://localhost:6333", max_size=2)
    client = await pool.client("key-a")
    client.close = AsyncMock(side_effect=RuntimeError("close failed"))

    with caplog.at_level(logging.WARNING):
        await pool.close_all()

    assert "Failed to close a Qdrant client: close failed" in caplog.text


async def test_overflow_reuses_client_created_by_same_key(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=2)
    entered = {name: asyncio.Event() for name in ("other1", "other2")}
    releases = {name: asyncio.Event() for name in ("other1", "other2")}
    seen = {}

    async def occupy(name):
        async with pool.use(name):
            entered[name].set()
            await releases[name].wait()

    async def key_a_request(name):
        async with pool.use("key-a") as client:
            seen[name] = client

    other1 = asyncio.create_task(occupy("other1"))
    other2 = asyncio.create_task(occupy("other2"))
    await entered["other1"].wait()
    await entered["other2"].wait()

    first_a = asyncio.create_task(key_a_request("first"))
    second_a = asyncio.create_task(key_a_request("second"))
    await asyncio.sleep(0.01)
    assert not first_a.done()
    assert not second_a.done()

    releases["other1"].set()
    await asyncio.gather(first_a, second_a)
    assert seen["first"] is seen["second"]

    releases["other2"].set()
    await asyncio.gather(other1, other2)
    assert not pool._active


async def test_close_all_cancels_request_in_use(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=2)
    entered = asyncio.Event()
    hold = asyncio.Event()
    held = {}

    async def request():
        async with pool.use("key-a") as client:
            held["client"] = client
            entered.set()
            await hold.wait()

    task = asyncio.create_task(request())
    await entered.wait()

    await pool.close_all()

    with pytest.raises(QdrantClientClosedError, match="shutting down"):
        await task
    assert held["client"].closed


async def test_close_all_wakes_overflow_waiter(fake_clients):
    pool = QdrantClientPool("http://localhost:6333", max_size=1)
    entered = asyncio.Event()
    hold = asyncio.Event()

    async def holder():
        async with pool.use("key-a"):
            entered.set()
            await hold.wait()

    holder_task = asyncio.create_task(holder())
    await entered.wait()

    waiter_task = asyncio.create_task(pool.client("key-b"))
    await asyncio.sleep(0.01)
    assert not waiter_task.done()

    await pool.close_all()

    with pytest.raises(QdrantClientClosedError, match="shutting down"):
        await holder_task
    with pytest.raises(QdrantClientClosedError, match="shutting down"):
        await waiter_task


async def test_background_close_error_is_logged(fake_clients, caplog):
    pool = QdrantClientPool("http://localhost:6333", max_size=1)
    first = await pool.client("key-a")
    first.close = AsyncMock(side_effect=RuntimeError("close failed"))

    with caplog.at_level(logging.WARNING):
        await pool.client("key-b")
        await asyncio.sleep(0.01)

    assert "Failed to close a Qdrant client: close failed" in caplog.text
