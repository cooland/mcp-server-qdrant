import asyncio

import pytest

from mcp_server_qdrant.qdrant import Entry, QdrantBusyError, QdrantConnector


class FakeEmbeddingProvider:
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.block = False

    async def embed_documents(self, documents):
        self.started.set()
        if self.block:
            await self.release.wait()
        return [[0.1, 0.2] for _ in documents]

    async def embed_query(self, query):
        return [0.1, 0.2]

    def get_vector_name(self):
        return "fake"

    def get_vector_size(self):
        return 2


def make_connector(provider: FakeEmbeddingProvider, **kwargs) -> QdrantConnector:
    return QdrantConnector(
        qdrant_url=":memory:",
        qdrant_api_key=None,
        collection_name="serialized",
        embedding_provider=provider,
        **kwargs,
    )


async def test_parallel_requests_for_same_key_are_allowed():
    provider = FakeEmbeddingProvider()
    connector = make_connector(provider)
    provider.block = True

    store_task = asyncio.create_task(connector.store(Entry(content="hello")))
    await provider.started.wait()

    results = await connector.search("hello")
    assert results == []

    provider.release.set()
    await store_task


async def test_extra_request_for_same_key_is_rejected():
    provider = FakeEmbeddingProvider()
    connector = make_connector(provider, pool_key_concurrency=1)
    provider.block = True

    store_task = asyncio.create_task(connector.store(Entry(content="hello")))
    await provider.started.wait()

    with pytest.raises(QdrantBusyError, match="parallel requests"):
        await connector.search("hello")

    provider.release.set()
    await store_task


async def test_start_cleanup_returns_task_only_with_ttl():
    provider = FakeEmbeddingProvider()
    connector = QdrantConnector(
        qdrant_url="http://localhost:6333",
        qdrant_api_key=None,
        collection_name="cleanup",
        embedding_provider=provider,
        pool_ttl=10,
    )

    task = connector.start_cleanup()
    assert task is not None
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await connector.close()

    assert make_connector(provider).start_cleanup() is None
