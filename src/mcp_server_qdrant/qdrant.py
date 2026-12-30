import asyncio
import logging
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from mcp_server_qdrant.embeddings.base import EmbeddingProvider
from mcp_server_qdrant.settings import METADATA_PATH

logger = logging.getLogger(__name__)

Metadata = dict[str, Any]
ArbitraryFilter = dict[str, Any]

# The default of the Qdrant client's `port` setting. The client uses it for any URL
# without a port, even an https one.
DEFAULT_QDRANT_PORT = 6333


def qdrant_address(url: str) -> str:
    """
    The address the Qdrant client connects to for this URL, with the port written
    out: `https://example.com/qdrant` becomes `https://example.com:6333/qdrant`.
    Anything that isn't an http(s) URL, such as ":memory:", is returned unchanged.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        return url
    try:
        if parts.port is not None:
            return url
    except ValueError:
        # Not a valid port; the client reports that itself.
        return url
    return urlunsplit(parts._replace(netloc=f"{parts.netloc}:{DEFAULT_QDRANT_PORT}"))


def _has_path_but_no_port(url: str) -> bool:
    """
    True for an http(s) URL with a path and no port, such as
    `https://example.com/qdrant`. Qdrant itself is served at the root, so a path
    usually means a reverse proxy, which rarely listens on 6333.
    """
    parts = urlsplit(url)
    return (
        parts.scheme in ("http", "https")
        and parts.path not in ("", "/")
        and qdrant_address(url) != url
    )


class Entry(BaseModel):
    """
    A single entry in the Qdrant collection.
    """

    content: str
    metadata: Metadata | None = None


class SearchResults(list[Entry]):
    """
    The entries found by a search. It is a plain list of entries, plus the
    number of matching points that were skipped because their payload has no
    "document" field.
    """

    def __init__(self, entries: Iterable[Entry] = (), skipped: int = 0):
        super().__init__(entries)
        self.skipped = skipped


class IncompatibleCollectionError(ValueError):
    """
    The collection's vectors do not match the configured embedding model.
    """


class QdrantClientExpiredError(RuntimeError):
    """
    The pooled Qdrant client was closed because its TTL expired while the
    request was still running.
    """


class QdrantClientClosedError(RuntimeError):
    """
    The pooled Qdrant client was closed because the pool was shut down while
    the request was still running or waiting for a client.
    """


class QdrantBusyError(RuntimeError):
    """
    A request could not get a client: either the key already serves its
    configured number of parallel requests, or the pool is full and the acquire
    timeout passed.
    """


CLIENT_EXPIRED_MESSAGE = (
    "The Qdrant client was closed because its TTL expired during the request. "
    "Please retry."
)

CLIENT_CLOSED_MESSAGE = (
    "The Qdrant client was closed because the server is shutting down. Please retry."
)

POOL_BUSY_MESSAGE = (
    "The Qdrant connection pool is full and all clients are busy. Please retry."
)

KEY_BUSY_MESSAGE = (
    "Too many parallel requests with the same Qdrant API key. Please retry."
)

# The shortest interval of the background task that closes idle clients.
MIN_CLEANUP_INTERVAL = 1.0
MAX_CLEANUP_INTERVAL = 60.0


class QdrantConnector:
    """
    Encapsulates the connection to a Qdrant server and all the methods to interact with it.
    :param qdrant_url: The URL of the Qdrant server.
    :param qdrant_api_key: The API key to use for the Qdrant server.
    :param collection_name: The name of the default collection to use. If not provided, each tool will require
                            the collection name to be provided.
    :param embedding_provider: The embedding provider to use.
    :param qdrant_local_path: The path to the storage directory for the Qdrant client, if local mode is used.
    """

    def __init__(
        self,
        qdrant_url: str | None,
        qdrant_api_key: str | None,
        collection_name: str | None,
        embedding_provider: EmbeddingProvider,
        qdrant_local_path: str | None = None,
        field_indexes: dict[str, models.PayloadSchemaType] | None = None,
        pool_max_size: int = 1,
        pool_ttl: float | None = None,
        pool_acquire_timeout: float | None = None,
        pool_key_concurrency: int = 2,
        ssl_verify: bool = True,
    ):
        self._qdrant_url = qdrant_url.rstrip("/") if qdrant_url else None
        if self._qdrant_url and _has_path_but_no_port(self._qdrant_url):
            logger.warning(
                "QDRANT_URL has a path but no port, so the server connects to %s. "
                "If Qdrant is behind a reverse proxy, include the proxy's port in "
                "QDRANT_URL, for example https://example.com:443/qdrant.",
                qdrant_address(self._qdrant_url),
            )
        self._default_collection_name = collection_name
        self._embedding_provider = embedding_provider
        self._client_pool = QdrantClientPool(
            qdrant_url=qdrant_url,
            default_api_key=qdrant_api_key,
            qdrant_local_path=qdrant_local_path,
            max_size=pool_max_size,
            ttl=pool_ttl,
            acquire_timeout=pool_acquire_timeout,
            key_concurrency=pool_key_concurrency,
            ssl_verify=ssl_verify,
        )
        self._field_indexes = field_indexes
        # Local mode ignores payload indexes: it never reports them and warns
        # every time one is created.
        self._is_local = qdrant_local_path is not None or qdrant_url == ":memory:"

    async def close(self) -> None:
        await self._client_pool.close_all()

    def start_cleanup(self) -> asyncio.Task[None] | None:
        """
        Start the background task that closes idle clients once their TTL
        passes. Returns None when TTL is not configured.
        """
        ttl = self._client_pool.ttl
        if ttl is None:
            return None
        return asyncio.create_task(self._cleanup_expired_loop(ttl))

    async def _cleanup_expired_loop(self, ttl: float) -> None:
        interval = min(max(ttl / 2, MIN_CLEANUP_INTERVAL), MAX_CLEANUP_INTERVAL)
        while True:
            await asyncio.sleep(interval)
            self._client_pool.evict_expired()

    def connection_error_message(self, error: BaseException) -> str | None:
        """
        If the error means nothing answered at the Qdrant address (the connection
        was refused or timed out before it was made), describe it with the address
        the server tried, port included. Return None for any other error, including
        errors that Qdrant itself sent back, which already say what went wrong.
        """
        if not self._qdrant_url or self._qdrant_url == ":memory:":
            return None
        seen: set[int] = set()
        current: BaseException | None = error
        while current is not None and id(current) not in seen:
            if isinstance(current, (httpx.ConnectError, httpx.ConnectTimeout)):
                return (
                    f"Could not connect to Qdrant at {qdrant_address(self._qdrant_url)}. "
                    "Check that Qdrant is running and reachable at this address. If it "
                    "listens on another port or sits behind a proxy, include the port "
                    "in QDRANT_URL."
                )
            seen.add(id(current))
            current = current.__cause__ or current.__context__
        return None

    async def get_collection_names(self, *, api_key: str | None = None) -> list[str]:
        """
        Get the names of all collections in the Qdrant server.
        :param api_key: The Qdrant API key to use for this request, optional.
        :return: A list of collection names.
        """
        async with self._client_pool.use(api_key) as client:
            response = await client.get_collections()
            return [collection.name for collection in response.collections]

    async def store(
        self,
        entry: Entry,
        *,
        collection_name: str | None = None,
        api_key: str | None = None,
    ):
        """
        Store some information in the Qdrant collection, along with the specified metadata.
        :param entry: The entry to store in the Qdrant collection.
        :param collection_name: The name of the collection to store the information in, optional. If not provided,
                                the default collection is used.
        :param api_key: The Qdrant API key to use for this request, optional.
        """
        collection_name = collection_name or self._default_collection_name
        assert collection_name is not None
        async with self._client_pool.use(api_key) as client:
            await self._ensure_collection_exists(collection_name, client)

            # Embed the document
            # ToDo: instead of embedding text explicitly, use `models.Document`,
            # it should unlock usage of server-side inference.
            embeddings = await self._embedding_provider.embed_documents([entry.content])

            # Add to Qdrant
            vector_name = self._embedding_provider.get_vector_name()
            payload = {"document": entry.content, METADATA_PATH: entry.metadata}
            await client.upsert(
                collection_name=collection_name,
                points=[
                    models.PointStruct(
                        id=uuid.uuid4().hex,
                        vector={vector_name: embeddings[0]},
                        payload=payload,
                    )
                ],
            )

    async def search(
        self,
        query: str,
        *,
        collection_name: str | None = None,
        limit: int = 10,
        query_filter: models.Filter | None = None,
        api_key: str | None = None,
    ) -> SearchResults:
        """
        Find points in the Qdrant collection. If there are no entries found, an empty list is returned.
        Points without a "document" field in their payload are skipped and counted in
        ``SearchResults.skipped``.
        :param query: The query to use for the search.
        :param collection_name: The name of the collection to search in, optional. If not provided,
                                the default collection is used.
        :param limit: The maximum number of entries to return.
        :param query_filter: The filter to apply to the query, if any.
        :param api_key: The Qdrant API key to use for this request, optional.

        :return: The entries found.
        """
        collection_name = collection_name or self._default_collection_name
        assert collection_name is not None
        async with self._client_pool.use(api_key) as client:
            collection_info = await self._get_collection(collection_name, client)
            if collection_info is None:
                return SearchResults()
            self._check_vectors(collection_name, collection_info)
            # In read-only mode, search is the only call that reaches the collection.
            await self._create_missing_indexes(collection_name, collection_info, client)

            # Embed the query
            # ToDo: instead of embedding text explicitly, use `models.Document`,
            # it should unlock usage of server-side inference.

            query_vector = await self._embedding_provider.embed_query(query)
            vector_name = self._embedding_provider.get_vector_name()

            # Search in Qdrant
            search_results = await client.query_points(
                collection_name=collection_name,
                query=query_vector,
                using=vector_name,
                limit=limit,
                query_filter=query_filter,
            )

            results = SearchResults()
            for point in search_results.points:
                payload = point.payload or {}
                if "document" not in payload:
                    results.skipped += 1
                    continue
                results.append(
                    Entry(content=payload["document"], metadata=payload.get("metadata"))
                )
            if results.skipped:
                logger.warning(
                    "Skipped %d point(s) without a 'document' payload field in collection %r",
                    results.skipped,
                    collection_name,
                )
            return results

    async def _get_collection(
        self, collection_name: str, client: AsyncQdrantClient
    ) -> models.CollectionInfo | None:
        """
        Get the collection's info, or None if it does not exist. This replaces a
        separate existence check, so validating the collection costs no extra request.
        """
        try:
            return await client.get_collection(collection_name)
        except UnexpectedResponse as e:
            # Remote mode: the server returns 404 for a missing collection.
            if e.status_code == 404:
                return None
            raise
        except ValueError as e:
            # Local mode raises ValueError("Collection ... not found").
            if "not found" in str(e).lower():
                return None
            raise

    def _check_vectors(
        self, collection_name: str, collection_info: models.CollectionInfo
    ) -> None:
        """
        Raise a clear error if the collection has no vector with the name and size
        that the embedding model produces. Without this check, Qdrant rejects the
        request with a cryptic "Not existing vector name" or dimension error.
        """
        expected_name = self._embedding_provider.get_vector_name()
        expected_size = self._embedding_provider.get_vector_size()
        vectors = collection_info.config.params.vectors

        if isinstance(vectors, dict):
            params = vectors.get(expected_name)
            if params is not None and params.size == expected_size:
                return
            names = ", ".join(
                f"'{name}' (size {p.size})" for name, p in vectors.items()
            )
            found = f"named vectors {names}" if names else "no dense vectors"
        elif vectors is not None:
            found = f"a single unnamed vector (size {vectors.size})"
        else:
            found = "no dense vectors"

        raise IncompatibleCollectionError(
            f"Collection '{collection_name}' does not match the embedding model this "
            f"server uses. The server needs a vector named '{expected_name}' with size "
            f"{expected_size}, but the collection has {found}. The vector name and size "
            "come from EMBEDDING_MODEL: use the model the collection was created with, "
            "or use a different collection."
        )

    async def _create_missing_indexes(
        self,
        collection_name: str,
        collection_info: models.CollectionInfo,
        client: AsyncQdrantClient,
    ) -> None:
        """
        Create the payload indexes for the filterable fields that the collection
        doesn't have yet. The collection may predate a filterable field, or may have
        been created outside this server. Without the index, filtering is slow, and
        collections in strict mode, the default on Qdrant Cloud, reject the filter.

        If the API key isn't allowed to create indexes, log a warning and carry on.
        """
        if not self._field_indexes or self._is_local:
            return
        existing = collection_info.payload_schema or {}
        for field_name, field_type in self._field_indexes.items():
            if field_name in existing:
                continue
            try:
                await client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=field_type,
                )
            except UnexpectedResponse as e:
                if e.status_code != 403:
                    raise
                logger.warning(
                    "Collection %r has no payload index on %r, and the API key is not "
                    "allowed to create one. Filters on this field may fail: create the "
                    "index with a key that has write access to the collection.",
                    collection_name,
                    field_name,
                )
                # Every other index would be refused the same way.
                return

    async def _ensure_collection_exists(
        self, collection_name: str, client: AsyncQdrantClient
    ) -> None:
        """
        Ensure that the collection exists, creating it if necessary.

        Safe against concurrent callers: the check-then-create window is not
        atomic against the server, so two callers can both see the collection
        as missing and both attempt to create it. The loser gets a "collection
        already exists" error, which we treat as success because the
        collection now exists.

        :param collection_name: The name of the collection to ensure exists.
        """
        collection_info = await self._get_collection(collection_name, client)
        if collection_info is not None:
            self._check_vectors(collection_name, collection_info)
            await self._create_missing_indexes(collection_name, collection_info, client)
            return

        vector_size = self._embedding_provider.get_vector_size()
        vector_name = self._embedding_provider.get_vector_name()

        try:
            await client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    vector_name: models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    )
                },
            )
        except ValueError as e:
            # Local mode raises ValueError("Collection ... already exists")
            # when another caller wins the race between us. Treat as success.
            if "already exists" not in str(e).lower():
                raise
        except UnexpectedResponse as e:
            # Remote mode: server returns 409 Conflict on duplicate create.
            if e.status_code != 409:
                raise

        # Creating a payload index that already exists succeeds, so callers
        # that lost the race above can safely repeat this.
        if self._field_indexes:
            for field_name, field_type in self._field_indexes.items():
                await client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=field_type,
                )


@dataclass
class _PooledClient:
    """A pooled client and the state of the requests that use it."""

    client: AsyncQdrantClient
    last_used: float
    tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    failure: type[RuntimeError] | None = None


class QdrantClientPool:
    """
    LRU + TTL pool of AsyncQdrantClient instances grouped by api_key.
    A key serves up to a configured number of parallel requests and extra
    requests fail with QdrantBusyError. Expired and evicted clients are closed
    automatically.
    """

    def __init__(
        self,
        qdrant_url: str | None,
        default_api_key: str | None = None,
        qdrant_local_path: str | None = None,
        max_size: int = 1,
        ttl: float | None = None,
        acquire_timeout: float | None = None,
        key_concurrency: int = 2,
        ssl_verify: bool = True,
    ):
        self._qdrant_url = qdrant_url
        self._default_api_key = default_api_key
        self._qdrant_local_path = qdrant_local_path
        self._max_size = max(1, max_size)
        self._ttl = ttl if (ttl is not None and ttl > 0) else None
        self._acquire_timeout = (
            acquire_timeout
            if (acquire_timeout is not None and acquire_timeout > 0)
            else None
        )
        self._key_concurrency = max(1, key_concurrency)
        self._ssl_verify = ssl_verify
        self._is_local = qdrant_local_path is not None or qdrant_url == ":memory:"

        # key -> pooled client, ordered by last access time
        self._pool: OrderedDict[str | None, _PooledClient] = OrderedDict()
        self._closing_tasks: set[asyncio.Task[Any]] = set()
        # key -> number of requests that use it right now, so a client in use
        # is never evicted and a key serves no more than _key_concurrency.
        self._active: dict[str | None, int] = {}
        # Incremented by close_all so requests waiting for a free client wake up.
        self._epoch = 0
        # Serializes eviction when the pool is full.
        self._overflow_lock = asyncio.Lock()
        self._pool_free = asyncio.Condition()

    @property
    def ttl(self) -> float | None:
        return self._ttl

    def effective_key(self, api_key: str | None = None) -> str | None:
        if self._is_local:
            return None
        return api_key or self._default_api_key

    async def client(self, api_key: str | None = None) -> AsyncQdrantClient:
        """Return the pooled client for the api_key, creating it when missing."""
        async with self.use(api_key) as client:
            return client

    @asynccontextmanager
    async def use(self, api_key: str | None = None) -> AsyncIterator[AsyncQdrantClient]:
        """
        Yield a client for one request.

        A key serves up to the configured number of parallel requests; an extra
        request fails with QdrantBusyError at once. A request waits for a free
        client, when the pool is full and has to evict one, until the acquire
        timeout passes.
        """
        key = self.effective_key(api_key)
        active = self._active.get(key, 0)
        if active >= self._key_concurrency:
            raise QdrantBusyError(KEY_BUSY_MESSAGE)
        self._active[key] = active + 1
        try:
            entry = await self._acquire(key)
            task = asyncio.current_task()
            if task is not None:
                entry.tasks.add(task)
            try:
                yield entry.client
            except asyncio.CancelledError:
                failure = self._failure_for(entry)
                if failure is not None:
                    if task is not None and hasattr(task, "uncancel"):
                        task.uncancel()
                    raise failure from None
                raise
            except Exception as error:
                failure = self._failure_for(entry)
                if failure is not None:
                    raise failure from error
                raise
            else:
                failure = self._failure_for(entry)
                if failure is not None:
                    raise failure
            finally:
                if task is not None:
                    entry.tasks.discard(task)
        finally:
            remaining = self._active.get(key, 0) - 1
            if remaining > 0:
                self._active[key] = remaining
            else:
                self._active.pop(key, None)
            async with self._pool_free:
                self._pool_free.notify_all()

    def _failure_for(self, entry: _PooledClient) -> RuntimeError | None:
        if entry.failure is QdrantClientExpiredError:
            return QdrantClientExpiredError(CLIENT_EXPIRED_MESSAGE)
        if entry.failure is QdrantClientClosedError:
            return QdrantClientClosedError(CLIENT_CLOSED_MESSAGE)
        return None

    async def _acquire(self, key: str | None) -> _PooledClient:
        now = time.monotonic()
        self._evict_expired(now)
        if key in self._pool:
            return self._touch(key, now)
        if len(self._pool) < self._max_size:
            return self._create(key, now)

        if self._acquire_timeout is None:
            return await self._acquire_overflow(key)
        try:
            return await asyncio.wait_for(
                self._acquire_overflow(key), self._acquire_timeout
            )
        except asyncio.TimeoutError:
            raise QdrantBusyError(POOL_BUSY_MESSAGE) from None

    async def _acquire_overflow(self, key: str | None) -> _PooledClient:
        epoch = self._epoch
        # The pool is full: evict the least recently used idle client.
        async with self._overflow_lock:
            while True:
                if epoch != self._epoch:
                    raise QdrantClientClosedError(CLIENT_CLOSED_MESSAGE)
                now = time.monotonic()
                self._evict_expired(now)
                if key in self._pool:
                    return self._touch(key, now)
                if len(self._pool) < self._max_size:
                    return self._create(key, now)
                victim = self._oldest_idle_key()
                if victim is not None:
                    evicted = self._pool.pop(victim)
                    logger.debug("Evicted the least recently used Qdrant client")
                    self._schedule_close(evicted.client)
                    return self._create(key, now)
                async with self._pool_free:
                    await self._pool_free.wait()

    def evict_expired(self) -> None:
        """Close connections whose TTL has passed."""
        self._evict_expired(time.monotonic())

    def _evict_expired(self, now: float) -> None:
        """Remove and close connections that exceeded their TTL, even if a
        request is still using them."""
        if self._ttl is None or self._is_local:
            return
        for key, entry in list(self._pool.items()):
            if now - entry.last_used > self._ttl:
                self._pool.pop(key)
                logger.debug("Closed a Qdrant client whose TTL expired")
                if self._active.get(key, 0) > 0:
                    entry.failure = QdrantClientExpiredError
                    self._cancel_entry_tasks(entry)
                self._schedule_close(entry.client)

    def _cancel_entry_tasks(self, entry: _PooledClient) -> None:
        current = asyncio.current_task()
        for task in list(entry.tasks):
            if task is not current:
                task.cancel()

    def _oldest_idle_key(self) -> str | None:
        # OrderedDict is ordered by last access time, so the first idle entry
        # is the least recently used one.
        for key in self._pool:
            if self._active.get(key, 0) == 0:
                return key
        return None

    def _touch(self, key: str | None, now: float) -> _PooledClient:
        entry = self._pool[key]
        # Update the access time and move the entry to the end (LRU).
        entry.last_used = now
        self._pool.move_to_end(key)
        return entry

    def _create(self, key: str | None, now: float) -> _PooledClient:
        client_kwargs: dict[str, Any] = {}
        if not self._ssl_verify:
            # The client passes `verify` to httpx. Its server version check
            # uses a bare httpx call that always verifies, so skip it as well.
            client_kwargs["verify"] = False
            client_kwargs["check_compatibility"] = False

        client = AsyncQdrantClient(
            location=self._qdrant_url,
            api_key=key,
            path=self._qdrant_local_path,
            **client_kwargs,
        )
        entry = _PooledClient(client=client, last_used=now)
        self._pool[key] = entry
        return entry

    def _schedule_close(self, client: AsyncQdrantClient) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning(
                "No running event loop, could not close an evicted Qdrant client"
            )
            return
        task = loop.create_task(client.close())
        self._closing_tasks.add(task)
        task.add_done_callback(self._close_done)

    def _close_done(self, task: asyncio.Task[Any]) -> None:
        self._closing_tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.warning("Failed to close a Qdrant client: %s", error)

    async def close_all(self) -> None:
        entries = list(self._pool.values())
        for entry in entries:
            if entry.tasks:
                entry.failure = QdrantClientClosedError
        self._pool.clear()
        self._active.clear()
        self._epoch += 1
        for entry in entries:
            self._cancel_entry_tasks(entry)
        async with self._pool_free:
            self._pool_free.notify_all()
        pending = list(self._closing_tasks)
        self._closing_tasks.clear()

        if entries:
            results = await asyncio.gather(
                *(entry.client.close() for entry in entries),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    logger.warning("Failed to close a Qdrant client: %s", result)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
