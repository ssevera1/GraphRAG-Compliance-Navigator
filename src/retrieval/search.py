"""Hybrid retrieval: vector similarity + graph traversal."""

from __future__ import annotations

import hashlib
import logging
import queue
import re
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, Callable, TypeVar

from langchain_core.embeddings import Embeddings

from src.storage.graph import KnowledgeGraph

logger = logging.getLogger(__name__)


# ── Dummy embeddings (for tests — no API key required) ───────────────────────

class DummyEmbeddings(Embeddings):
    """Deterministic 64-dim mock embeddings derived from MD5 hashes.

    Useful for unit tests where semantic similarity is not required.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> list[float]:
        digest = hashlib.md5(text.encode()).hexdigest()
        return [int(c, 16) / 15.0 for c in digest[:64].ljust(64, "0")]


def _is_valid_embedding(embedding: Any) -> bool:
    """Validate that an embedding is well-formed.
    
    Parameters
    ----------
    embedding:
        An embedding vector from the embedder.
    
    Returns
    -------
    bool
        True if embedding is a non-empty list of floats.
    """
    if embedding is None:
        return False
    if not isinstance(embedding, list):
        return False
    if not embedding:
        return False
    return all(isinstance(x, (int, float)) for x in embedding)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors.

    Parameters
    ----------
    a, b:
        Embedding vectors.

    Returns
    -------
    float
        Similarity score in [0, 1], or 0.0 if either vector is None or empty.

    Raises
    ------
    ValueError
        If vectors have different lengths.
    """
    if a is None or b is None:
        return 0.0
    if not a or not b:
        return 0.0
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x * x for x in a) ** 0.5
    mag_b = sum(x * x for x in b) ** 0.5
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


# ── In-memory vector store ──────────────────────────────────────────────────

def _default_embedder() -> Embeddings:
    """Lazy-load HuggingFaceEmbeddings so the import cost is paid only when needed."""
    from langchain_huggingface import HuggingFaceEmbeddings  # noqa: WPS433

    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


@dataclass
class VectorStore:
    """Minimal in-memory vector index.

    Parameters
    ----------
    embedder:
        Any LangChain ``Embeddings`` implementation.  Defaults to
        ``HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")`` when
        *None* is provided.
    embed_timeout:
        Timeout in seconds for each embedding attempt. Defaults to 10.
    embed_max_retries:
        Maximum number of retries for embedding calls. Defaults to 2.

    The real worst-case latency of one embedding is
    ``embed_timeout * (embed_max_retries + 1)`` plus backoff, about 30s with
    the defaults. Keep it within the 30s per-arm budget in ``hybrid_search``:
    that pool cannot abandon a stuck worker, so a larger budget here blocks
    the whole query for its full length.
    """

    embedder: Embeddings = field(default=None)  # type: ignore[assignment]
    documents: list[str] = field(default_factory=list)
    embeddings: list[list[float]] = field(default_factory=list)
    embed_timeout: float = field(default=10.0)
    embed_max_retries: int = field(default=2)

    def __post_init__(self) -> None:
        if self.embedder is None:
            self.embedder = _default_embedder()

    def _embed_with_retry(self, text: str) -> list[float]:
        """Embed *text*, retrying with backoff, bounded by ``embed_timeout``.

        Uses a worker thread (not ``signal.alarm``) so this is safe to call
        from any thread - including the ``ThreadPoolExecutor`` workers that
        ``hybrid_search`` runs the vector arm on, where ``signal.signal()``
        would raise ``ValueError``. Raises on retry exhaustion; callers
        decide whether that should propagate or be treated as empty.
        """

        def _call_with_timeout() -> list[float]:
            return _run_with_timeout(
                lambda: self.embedder.embed_query(text), self.embed_timeout
            )

        return _retry_with_backoff(
            _call_with_timeout,
            max_retries=self.embed_max_retries,
            initial_delay=0.1,
            backoff_factor=2.0,
        )

    def add(self, text: str) -> None:
        embedding = self._embed_with_retry(text)

        if not _is_valid_embedding(embedding):
            logger.warning(
                "embedder.embed_query() returned malformed embedding for text %r; "
                "skipping document",
                text[:50],
            )
            return
        self.documents.append(text)
        self.embeddings.append(embedding)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not self.documents:
            return []

        try:
            q_emb = self._embed_with_retry(query)
        except Exception as e:
            logger.warning(
                "Failed to embed query after %d retries: %s; "
                "returning empty results",
                self.embed_max_retries,
                str(e),
            )
            return []

        if not _is_valid_embedding(q_emb):
            logger.warning(
                "embedder.embed_query() returned malformed embedding for query; "
                "returning empty results"
            )
            return []
        scored: list[dict[str, Any]] = [
            {"text": doc, "score": cosine_similarity(q_emb, emb)}
            for doc, emb in zip(self.documents, self.embeddings)
        ]
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]


# ── Entity mention detection ────────────────────────────────────────────────

def _extract_entity_names_from_query(query: str) -> list[str]:
    """Heuristic: pull capitalised multi-word names and known acronyms."""
    # Match sequences of capitalised words (e.g. "Acme Corp") and
    # uppercase acronyms (e.g. "GDPR").
    tokens = re.findall(r"\b[A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*)*\b", query)
    # Deduplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique


# ── Retry logic ─────────────────────────────────────────────────────────────

T = TypeVar("T")


def _retry_with_backoff(
    func: Callable[[], T],
    max_retries: int = 3,
    initial_delay: float = 0.1,
    backoff_factor: float = 2.0,
) -> T:
    """Execute function with exponential backoff retry on failure.

    Parameters
    ----------
    func:
        Callable to execute.
    max_retries:
        Maximum number of retry attempts.
    initial_delay:
        Initial delay in seconds before first retry.
    backoff_factor:
        Multiplier for delay after each retry.

    Returns
    -------
    T
        Result of successful function execution.

    Raises
    ------
    Exception
        If all retries are exhausted.
    """
    delay = initial_delay
    last_exception: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            return func()
        except Exception as e:
            last_exception = e
            if attempt < max_retries:
                time.sleep(delay)
                delay *= backoff_factor
            else:
                break

    raise last_exception if last_exception else RuntimeError(
        "Function failed after retries with no exception captured"
    )


def _run_with_timeout(func: Callable[[], T], timeout: float) -> T:
    """Run *func* in a background thread, bounded by *timeout* seconds.

    Unlike submitting to a ``ThreadPoolExecutor`` and calling
    ``shutdown(wait=False)``, the worker here is a daemon thread: if *func*
    never returns, this call still returns on time and the leaked thread
    does not block interpreter shutdown (``ThreadPoolExecutor`` workers are
    non-daemon and are joined by an atexit hook, so a hung call made that
    way hangs process exit too).  The thread itself still leaks and keeps
    running until it finishes or the process exits - Python has no safe way
    to cancel a running thread - but the caller is never blocked on it.
    """
    outcome: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

    def _target() -> None:
        try:
            outcome.put(("ok", func()))
        except BaseException as exc:  # noqa: BLE001 - re-raised as-is below
            outcome.put(("error", exc))

    threading.Thread(target=_target, daemon=True).start()
    try:
        kind, value = outcome.get(timeout=timeout)
    except queue.Empty:
        raise TimeoutError(f"call timed out after {timeout}s") from None
    if kind == "error":
        raise value
    return value


# ── Hybrid search ────────────────────────────────────────────────────────────

# Sentinel for "the iterable was empty", distinct from any record a graph
# backend could legitimately yield (including None, which _is_valid_neighbour
# rejects as a malformed record rather than as an absence).
_NO_NEIGHBOURS: Any = object()


def _is_valid_neighbour(neighbour: Any) -> bool:
    """Check if a neighbour structure is well-formed.
    
    Parameters
    ----------
    neighbour:
        A neighbour result from the knowledge graph.
    
    Returns
    -------
    bool
        True if the neighbour is a non-empty dict with required structure.
    """
    if not isinstance(neighbour, dict):
        return False
    if not neighbour:
        return False
    return True


def _is_valid_result_list(results: Any) -> bool:
    """Validate that a hybrid search arm's results are well-formed.

    An empty list is a normal outcome (e.g. no extracted entity names, or
    every candidate entity legitimately having no neighbours, or a query
    with no vector matches) and must not be treated as malformed - only
    reject results that aren't a list of dicts. In the graph arm's caller,
    every item appended to `results` already passed `_is_valid_neighbour`,
    so the per-item check here is defense-in-depth against a future caller,
    not a live path. For the vector arm, a duck-typed `vector_store` may
    hand back tuples or bare strings instead of `{"text": ..., "score": ...}`
    dicts, so the per-item check is a live path there.

    Parameters
    ----------
    results:
        The result from a vector or graph search operation.

    Returns
    -------
    bool
        True if results is a list of non-empty dicts (possibly empty list).
    """
    if not isinstance(results, list):
        return False
    return all(isinstance(item, dict) and item for item in results)


@dataclass
class HybridResult:
    vector_results: list[dict] = field(default_factory=list)
    graph_results: list[dict] = field(default_factory=list)


def hybrid_search(
    query: str,
    vector_store: VectorStore,
    knowledge_graph: KnowledgeGraph,
    top_k: int = 5,
    graph_timeout: float = 20.0,
    graph_call_timeout: float = 5.0,
    graph_call_max_retries: int = 2,
) -> HybridResult:
    """Run vector similarity and graph traversal **in parallel**.

    Parameters
    ----------
    query:
        Natural-language question.
    vector_store:
        In-memory vector index to search against.
    knowledge_graph:
        Neo4j-backed graph for neighbourhood lookups.
    top_k:
        Number of vector results to return.
    graph_timeout:
        Total time budget, in seconds, for collecting neighbours of every
        extracted entity name - not a per-call timeout, so it does not grow
        with the number of entities found in the query. Defaults to 20.0.
    graph_call_timeout:
        Individual timeout in seconds for each get_neighbours() call.
        Defaults to 5.0.
    graph_call_max_retries:
        Maximum number of retries for each get_neighbours() call.
        Defaults to 2.

    Returns
    -------
    HybridResult
        Combined results from both retrieval paths.
    """
    entity_names = _extract_entity_names_from_query(query)

    def _vector_search() -> list[dict]:
        return _retry_with_backoff(lambda: vector_store.search(query, top_k=top_k))

    def _graph_search() -> list[dict]:
        if not entity_names:
            return []

        def _get_neighbours_with_retry(name: str, timeout: float) -> Any:
            """Fetch neighbours for entity with retry and timeout."""
            def _call_with_timeout() -> Any:
                return _run_with_timeout(
                    lambda: knowledge_graph.get_neighbours(name), timeout
                )
            return _retry_with_backoff(
                _call_with_timeout,
                max_retries=graph_call_max_retries,
                initial_delay=0.1,
                backoff_factor=2.0,
            )

        def _collect_neighbours() -> list[dict]:
            results: list[dict] = []
            deadline = time.monotonic() + graph_timeout
            for name in entity_names:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"graph arm exceeded its {graph_timeout}s budget "
                        f"before processing entity {name!r}"
                    )

                try:
                    neighbours = _get_neighbours_with_retry(
                        name, min(remaining, graph_call_timeout)
                    )
                except (TimeoutError, Exception) as e:
                    logger.warning(
                        "get_neighbours(%r) failed after retry attempts: %s; "
                        "skipping this entity",
                        name,
                        str(e),
                    )
                    continue

                if neighbours is None:
                    logger.warning(
                        "get_neighbours(%r) returned None, expected an iterable "
                        "of dicts; skipping this entity",
                        name,
                    )
                    continue

                # Deliberately an iterable check rather than isinstance(list):
                # get_neighbours currently materialises a list comprehension
                # over the Neo4j cursor, but streaming those records instead is
                # a plausible refactor, and a stricter check would then discard
                # every neighbour for every entity.
                if isinstance(neighbours, (str, bytes)) or not isinstance(
                    neighbours, Iterable
                ):
                    logger.warning(
                        "get_neighbours(%r) returned %s, expected an iterable "
                        "of dicts; skipping this entity",
                        name,
                        type(neighbours).__name__,
                    )
                    continue

                # Peek rather than materialise: list() here would drain the
                # cursor the comment above is written to keep streamable.
                # DEBUG, not WARNING - _extract_entity_names_from_query is a
                # capitalisation heuristic, so the sentence-initial word of
                # almost every query ("What", "Which", "Under") arrives here
                # as a non-node and legitimately has no neighbours. Warning on
                # that would bury the actionable warnings below it.
                iterator = iter(neighbours)
                first = next(iterator, _NO_NEIGHBOURS)
                if first is _NO_NEIGHBOURS:
                    logger.debug(
                        "get_neighbours(%r) returned no neighbours; this "
                        "entity contributes nothing to the graph arm",
                        name,
                    )
                    continue

                for neighbour in chain([first], iterator):
                    if not _is_valid_neighbour(neighbour):
                        logger.warning(
                            "get_neighbours(%r) yielded an invalid record (%s); "
                            "skipping that record",
                            name,
                            "empty dict"
                            if isinstance(neighbour, dict)
                            else type(neighbour).__name__,
                        )
                        continue
                    results.append(neighbour)
            return results

        return _collect_neighbours()

    hybrid = HybridResult()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            pool.submit(_vector_search): "vector",
            pool.submit(_graph_search): "graph",
        }
        for future in as_completed(futures):
            label = futures[future]
            try:
                result = future.result(timeout=30)
            except FuturesTimeoutError:
                # as_completed() only yields futures that are already done, so
                # this never fires because an arm ran past the 30s passed to
                # future.result() below - it fires because concurrent.futures
                # .TimeoutError is the builtin TimeoutError (3.11+), so an arm
                # that raises its own TimeoutError (e.g. _embed_with_retry's
                # embed_timeout, or a Neo4j socket.timeout) lands here too.
                logger.warning(
                    "%s arm of hybrid_search raised a timeout; it contributes "
                    "no results to this query",
                    label,
                    exc_info=True,
                )
                if label == "vector":
                    hybrid.vector_results = []
                else:
                    hybrid.graph_results = []
                continue
            except Exception:
                # Without this, a total failure of one arm is indistinguishable
                # from that arm legitimately finding nothing - the same
                # invisibility the per-record skips above were fixed for.
                logger.warning(
                    "%s arm of hybrid_search failed; it contributes no results "
                    "to this query",
                    label,
                    exc_info=True,
                )
                if label == "vector":
                    hybrid.vector_results = []
                else:
                    hybrid.graph_results = []
                continue

            if result is None:
                logger.warning(
                    "%s arm of hybrid_search returned None; treating as empty "
                    "results",
                    label,
                )
                if label == "vector":
                    hybrid.vector_results = []
                else:
                    hybrid.graph_results = []
                continue
            if not _is_valid_result_list(result):
                logger.warning(
                    "%s arm returned malformed results (expected list of "
                    "non-empty dicts); treating as empty results",
                    label,
                )
                if label == "vector":
                    hybrid.vector_results = []
                else:
                    hybrid.graph_results = []
                continue
            if len(result) == 0:
                logger.debug(
                    "%s arm of hybrid_search returned empty results",
                    label,
                )
            if label == "vector":
                hybrid.vector_results = result
            else:
                hybrid.graph_results = result

    return hybrid
