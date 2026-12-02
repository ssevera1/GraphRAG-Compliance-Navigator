"""Tests for the hybrid retrieval pipeline.

These tests mock the Neo4j driver so they run without a live database.
"""

from __future__ import annotations

import logging
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from src.ingestion.extractor import (
    Entity,
    ExtractionResult,
    NodeType,
    EdgeType,
    Relationship,
)
from src.retrieval.search import (
    DummyEmbeddings,
    HybridResult,
    VectorStore,
    hybrid_search,
    _extract_entity_names_from_query,
)
from src.storage.graph import KnowledgeGraph


# ── Fixtures ─────────────────────────────────────────────────────────────────

SAMPLE_DOCUMENTS = [
    "Article 5 of GDPR requires data minimisation.",
    "Acme Corp was found to violate GDPR Article 17.",
    "Clause 12.3 requires annual compliance audits.",
    "Beta Inc complies with SOX Section 302.",
    "GDPR Article 25 mandates data protection by design.",
]

SAMPLE_EXTRACTION = ExtractionResult(
    entities=[
        Entity(name="GDPR", type=NodeType.REGULATION),
        Entity(name="Article 17", type=NodeType.CLAUSE),
        Entity(name="Article 5", type=NodeType.CLAUSE),
        Entity(name="Article 25", type=NodeType.CLAUSE),
        Entity(name="Acme Corp", type=NodeType.COMPANY),
    ],
    relationships=[
        Relationship(
            source="Acme Corp", target="Article 17", type=EdgeType.VIOLATES,
        ),
        Relationship(
            source="Article 17", target="GDPR", type=EdgeType.REQUIRES,
        ),
        Relationship(
            source="Article 5", target="GDPR", type=EdgeType.REQUIRES,
        ),
        Relationship(
            source="Article 25", target="GDPR", type=EdgeType.REQUIRES,
        ),
    ],
)


def _build_vector_store() -> VectorStore:
    vs = VectorStore(embedder=DummyEmbeddings())
    for doc in SAMPLE_DOCUMENTS:
        vs.add(doc)
    return vs


def _mock_knowledge_graph() -> KnowledgeGraph:
    """Create a KnowledgeGraph with a mocked Neo4j driver."""
    with patch("src.storage.graph.GraphDatabase") as mock_gdb:
        mock_driver = MagicMock()
        mock_gdb.driver.return_value = mock_driver
        kg = KnowledgeGraph("bolt://localhost:7687", "neo4j", "test")

    # Pre-build an adjacency map to simulate graph storage.
    adjacency: dict[str, list[dict]] = {
        "GDPR": [
            {
                "source": "GDPR",
                "relationship": "REQUIRES",
                "target": "Article 17",
                "target_labels": ["Clause"],
                "rel_props": {},
            },
            {
                "source": "GDPR",
                "relationship": "REQUIRES",
                "target": "Article 5",
                "target_labels": ["Clause"],
                "rel_props": {},
            },
            {
                "source": "GDPR",
                "relationship": "REQUIRES",
                "target": "Article 25",
                "target_labels": ["Clause"],
                "rel_props": {},
            },
        ],
        "Article 17": [
            {
                "source": "Acme Corp",
                "relationship": "VIOLATES",
                "target": "Article 17",
                "target_labels": ["Clause"],
                "rel_props": {},
            },
            {
                "source": "Article 17",
                "relationship": "REQUIRES",
                "target": "GDPR",
                "target_labels": ["Regulation"],
                "rel_props": {},
            },
        ],
        "Acme Corp": [
            {
                "source": "Acme Corp",
                "relationship": "VIOLATES",
                "target": "Article 17",
                "target_labels": ["Clause"],
                "rel_props": {},
            },
        ],
    }

    def _fake_get_neighbours(name: str) -> list[dict]:
        return adjacency.get(name, [])

    kg.get_neighbours = _fake_get_neighbours  # type: ignore[assignment]
    return kg


# ── Tests ────────────────────────────────────────────────────────────────────

class TestEntityExtraction:
    """Verify the heuristic entity-name extractor on queries."""

    def test_extracts_acronym(self):
        names = _extract_entity_names_from_query("What clauses violate GDPR?")
        assert "GDPR" in names

    def test_extracts_multi_word_entity(self):
        names = _extract_entity_names_from_query(
            "Show violations for Acme Corp"
        )
        assert "Acme Corp" in names

    def test_returns_empty_for_lowercase_query(self):
        names = _extract_entity_names_from_query("list all clauses")
        assert names == []


class TestVectorStore:
    """Sanity-check the mock vector store."""

    def test_search_returns_results(self):
        vs = _build_vector_store()
        results = vs.search("GDPR violation", top_k=3)
        assert len(results) == 3
        assert all("text" in r and "score" in r for r in results)

    def test_search_scores_are_bounded(self):
        vs = _build_vector_store()
        results = vs.search("data protection")
        for r in results:
            assert 0.0 <= r["score"] <= 1.0


class TestHybridSearch:
    """End-to-end hybrid search with mocked graph backend."""

    def test_what_clauses_violate_gdpr(self):
        """The flagship query: 'What clauses violate GDPR?'"""
        vs = _build_vector_store()
        kg = _mock_knowledge_graph()

        result = hybrid_search(
            query="What clauses violate GDPR?",
            vector_store=vs,
            knowledge_graph=kg,
        )

        assert isinstance(result, HybridResult)

        # Vector arm should return relevant documents.
        assert len(result.vector_results) > 0
        texts = [r["text"] for r in result.vector_results]
        assert any("GDPR" in t for t in texts)

        # Graph arm should find neighbours of "GDPR".
        assert len(result.graph_results) > 0
        graph_targets = {r["target"] for r in result.graph_results}
        # GDPR's clause neighbours must include Article 17 (the violated one).
        assert "Article 17" in graph_targets

    def test_relationship_types_present(self):
        """Graph results should carry relationship type metadata."""
        vs = _build_vector_store()
        kg = _mock_knowledge_graph()

        result = hybrid_search(
            query="What clauses violate GDPR?",
            vector_store=vs,
            knowledge_graph=kg,
        )

        rel_types = {r["relationship"] for r in result.graph_results}
        assert "REQUIRES" in rel_types

    def test_unknown_entity_returns_empty_graph(self):
        """Querying an entity not in the graph should still succeed."""
        vs = _build_vector_store()
        kg = _mock_knowledge_graph()

        result = hybrid_search(
            query="Does Zebra Inc comply with HIPAA?",
            vector_store=vs,
            knowledge_graph=kg,
        )

        assert isinstance(result, HybridResult)
        # Vector search still works; graph may be empty for unknowns.
        assert len(result.vector_results) > 0


class _FlakyEmbeddings(DummyEmbeddings):
    """Fails ``fail_times`` calls (optionally sleeping first), then succeeds."""

    def __init__(self, fail_times: int = 0, sleep: float = 0.0) -> None:
        self.fail_times = fail_times
        self.sleep = sleep
        self.calls = 0

    def embed_query(self, text: str) -> list[float]:
        import time

        self.calls += 1
        if self.sleep:
            time.sleep(self.sleep)
        if self.calls <= self.fail_times:
            raise RuntimeError(f"embedding backend flaked (call {self.calls})")
        return super().embed_query(text)


class TestEmbedTimeoutAndRetry:
    """search()'s timeout must be thread-safe, and retries must behave."""

    def test_search_runs_inside_hybrid_search_worker_thread(self):
        """Regression test: signal.alarm() crashes off the main thread.

        hybrid_search always runs the vector arm on a ThreadPoolExecutor
        worker (search.py's _vector_search), so VectorStore.search() must
        not depend on signal-based timeouts, which raise ValueError outside
        the main thread.
        """
        vs = _build_vector_store()
        kg = _mock_knowledge_graph()

        result = hybrid_search(
            query="What clauses violate GDPR?",
            vector_store=vs,
            knowledge_graph=kg,
        )

        assert len(result.vector_results) > 0

    def test_retry_then_succeed(self):
        vs = VectorStore(
            embedder=_FlakyEmbeddings(fail_times=2),
            embed_max_retries=3,
        )
        vs.add("Article 5 of GDPR requires data minimisation.")

        assert len(vs.documents) == 1

    def test_retry_exhaustion_raises_from_add(self):
        vs = VectorStore(
            embedder=_FlakyEmbeddings(fail_times=10),
            embed_max_retries=2,
        )

        with pytest.raises(RuntimeError, match="embedding backend flaked"):
            vs.add("Article 5 of GDPR requires data minimisation.")

        assert vs.documents == []

    def test_retry_exhaustion_returns_empty_from_search(self, caplog):
        vs = _build_vector_store()
        vs.embedder = _FlakyEmbeddings(fail_times=10)
        vs.embed_max_retries = 1

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            results = vs.search("What clauses violate GDPR?")

        assert results == []
        assert "Failed to embed query" in caplog.text

    def test_embed_timeout_is_enforced(self):
        vs = VectorStore(
            embedder=_FlakyEmbeddings(sleep=0.2),
            embed_timeout=0.05,
            embed_max_retries=0,
        )

        with pytest.raises(TimeoutError):
            vs.add("Article 5 of GDPR requires data minimisation.")

    def test_default_retry_budget_fits_hybrid_search_arm(self):
        vs = VectorStore(embedder=_FlakyEmbeddings())
        assert vs.embed_timeout * (vs.embed_max_retries + 1) <= 30.0


class TestVectorArmObservability:
    """A malformed vector_store.search response must be visible, not silent.

    Mirrors TestGraphTraversalObservability: a duck-typed vector_store can
    hand back something other than list[dict] (e.g. a FAISS/Chroma-style
    store returning [(Document, score), ...]), and that must be caught and
    logged rather than crashing downstream consumers that index r["text"].
    """

    def test_non_list_response_is_logged_and_skipped(self, caplog):
        vs = MagicMock()
        vs.search.return_value = 42
        kg = _mock_knowledge_graph()

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            result = hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        assert result.vector_results == []
        assert len(result.graph_results) > 0, "the healthy arm must still answer"
        assert "vector arm returned malformed results" in caplog.text

    def test_list_of_tuples_response_is_logged_and_skipped(self, caplog):
        """A list of (text, score) tuples must not be mistaken for list[dict]."""
        vs = MagicMock()
        vs.search.return_value = [("Article 5 requires data minimisation.", 0.9)]
        kg = _mock_knowledge_graph()

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            result = hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        assert result.vector_results == []
        assert len(result.graph_results) > 0, "the healthy arm must still answer"
        assert "vector arm returned malformed results" in caplog.text


class TestExtractionResult:
    """Validate the pydantic models used for extraction output."""

    def test_sample_extraction_is_valid(self):
        assert len(SAMPLE_EXTRACTION.entities) == 5
        assert len(SAMPLE_EXTRACTION.relationships) == 4

    def test_entity_types(self):
        types = {e.type for e in SAMPLE_EXTRACTION.entities}
        assert NodeType.REGULATION in types
        assert NodeType.CLAUSE in types
        assert NodeType.COMPANY in types

    def test_relationship_types(self):
        types = {r.type for r in SAMPLE_EXTRACTION.relationships}
        assert EdgeType.VIOLATES in types
        assert EdgeType.REQUIRES in types


class TestGraphTraversalObservability:
    """A malformed get_neighbours response must be visible, not silent.

    Without these, 'the entity genuinely has no neighbours' and 'the graph
    backend returned garbage' are indistinguishable at the call site.
    """

    def _kg_returning(self, value, only_for="GDPR"):
        """Return `value` for one entity; the extractor also yields "What"."""
        kg = MagicMock(spec=KnowledgeGraph)
        kg.get_neighbours = lambda name: value if name == only_for else []
        return kg

    def test_none_response_is_logged_and_skipped(self, caplog):
        vs = _build_vector_store()
        kg = self._kg_returning(None)

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            result = hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        assert result.graph_results == []
        assert "returned None" in caplog.text
        assert "GDPR" in caplog.text

    def test_non_iterable_response_is_logged_and_skipped(self, caplog):
        vs = _build_vector_store()
        kg = self._kg_returning(42)

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            result = hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        assert result.graph_results == []
        assert "returned int" in caplog.text

    def test_string_response_is_treated_as_invalid_not_iterated(self, caplog):
        """A str is iterable, but iterating it yields characters, not records."""
        vs = _build_vector_store()
        kg = self._kg_returning("not a record list")

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            result = hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        assert result.graph_results == []
        assert "returned str" in caplog.text

    def test_malformed_record_is_logged_and_the_rest_survive(self, caplog):
        """One bad record must not discard the good ones alongside it."""
        good = {
            "source": "GDPR",
            "relationship": "REQUIRES",
            "target": "Article 5",
            "target_labels": ["Clause"],
            "rel_props": {},
        }
        vs = _build_vector_store()
        kg = self._kg_returning([good, "junk", {}, None])

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            result = hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        assert result.graph_results == [good]
        assert "invalid record (str)" in caplog.text
        assert "invalid record (empty dict)" in caplog.text
        assert "invalid record (NoneType)" in caplog.text

    def test_generator_response_is_accepted(self):
        """A streamed cursor must not be discarded by an over-strict check."""
        good = {
            "source": "GDPR",
            "relationship": "REQUIRES",
            "target": "Article 5",
            "target_labels": ["Clause"],
            "rel_props": {},
        }
        vs = _build_vector_store()
        kg = MagicMock(spec=KnowledgeGraph)
        kg.get_neighbours = lambda name: (r for r in ([good] if name == "GDPR" else []))

        result = hybrid_search(
            query="What clauses violate GDPR?",
            vector_store=vs,
            knowledge_graph=kg,
        )

        assert result.graph_results == [good]

    def test_well_formed_response_logs_nothing(self, caplog):
        vs = _build_vector_store()
        kg = _mock_knowledge_graph()

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        assert caplog.text == ""

    def test_empty_neighbours_is_debug_not_warning(self, caplog):
        """Most extracted names are not graph nodes; that is not a failure.

        _extract_entity_names_from_query is a capitalisation heuristic, so the
        leading word of nearly every query ("What", "Which", "Under") reaches
        get_neighbours and legitimately has none. Logging that at WARNING would
        fire once per non-entity token per query and bury the malformed-record
        warnings that share this logger.
        """
        vs = _build_vector_store()
        kg = _mock_knowledge_graph()

        with caplog.at_level(logging.DEBUG, logger="src.retrieval.search"):
            hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        empty_records = [
            r for r in caplog.records if "returned no neighbours" in r.message
        ]
        assert empty_records, "the empty lookup should still be observable"
        assert [r.levelno for r in empty_records] == [logging.DEBUG]
        assert "'What'" in empty_records[0].getMessage()
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_legitimately_empty_graph_results_do_not_log_warning(self, caplog):
        """An entity with no neighbours yields [], which is not malformed."""
        vs = _build_vector_store()
        kg = self._kg_returning([])

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            result = hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        assert result.graph_results == []
        assert caplog.text == ""

    def test_peeking_for_emptiness_does_not_drop_the_first_record(self):
        """Emptiness is decided by consuming one record - it must be put back."""
        records = [
            {
                "source": "GDPR",
                "relationship": "REQUIRES",
                "target": f"Article {n}",
                "target_labels": ["Clause"],
                "rel_props": {},
            }
            for n in (5, 17, 25)
        ]
        vs = _build_vector_store()
        kg = MagicMock(spec=KnowledgeGraph)
        kg.get_neighbours = lambda name: (
            r for r in (records if name == "GDPR" else [])
        )

        result = hybrid_search(
            query="What clauses violate GDPR?",
            vector_store=vs,
            knowledge_graph=kg,
        )

        assert result.graph_results == records


class TestHybridArmFailureIsVisible:
    """A whole arm collapsing must not look like a query with no matches."""

    def test_graph_arm_failure_is_logged_and_vector_survives(self, caplog):
        vs = _build_vector_store()
        kg = MagicMock(spec=KnowledgeGraph)

        def _boom(name):
            raise RuntimeError("neo4j is down")

        kg.get_neighbours = _boom

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            result = hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        assert result.graph_results == []
        assert len(result.vector_results) > 0, "the healthy arm must still answer"
        assert "graph arm of hybrid_search failed" in caplog.text
        assert "neo4j is down" in caplog.text

    def test_vector_arm_failure_is_logged_and_graph_survives(self, caplog):
        vs = MagicMock()
        vs.search.side_effect = RuntimeError("embedding backend unreachable")
        kg = _mock_knowledge_graph()

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            result = hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        assert result.vector_results == []
        assert len(result.graph_results) > 0, "the healthy arm must still answer"
        assert "vector arm of hybrid_search failed" in caplog.text

    def test_graph_arm_does_not_retry_on_top_of_get_neighbours(self, caplog):
        """get_neighbours() already retries internally (src/storage/graph.py).

        A second retry layer here would stack its own backoff on top of
        that one and blow the 30s per-arm budget enforced by the
        `future.result(timeout=30)` in hybrid_search - see the docstring on
        `VectorStore` for the sibling budget this mirrors. Regression test
        for that nesting: this must call get_neighbours exactly once per
        entity name, not retry it with extra sleeps.
        """
        vs = _build_vector_store()
        kg = MagicMock(spec=KnowledgeGraph)
        calls: list[str] = []

        def _boom(name):
            calls.append(name)
            raise RuntimeError("neo4j is down")

        kg.get_neighbours = _boom

        with patch("src.retrieval.search.time.sleep") as sleep:
            with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
                result = hybrid_search(
                    query="What clauses violate GDPR?",
                    vector_store=vs,
                    knowledge_graph=kg,
                )

        assert result.graph_results == []
        assert len(calls) == len(set(calls)), "each entity name was retried"
        assert not sleep.called, "no backoff sleep should happen in this arm"

    def test_healthy_query_logs_no_arm_failure(self, caplog):
        vs = _build_vector_store()
        kg = _mock_knowledge_graph()

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        assert "hybrid_search failed" not in caplog.text

    def test_arm_timeout_error_is_logged_with_cause_and_traceback(self, caplog):
        """An arm that raises TimeoutError itself (e.g. embed_timeout exhausted)
        must be logged with its real cause and traceback, not mislabelled as
        having exceeded the 30s future.result() budget it never actually hit -
        as_completed() only yields futures that are already done, so that
        budget can't be the real cause here.
        """
        vs = MagicMock()
        vs.search.side_effect = TimeoutError("embedding timed out after 10.0s")
        kg = _mock_knowledge_graph()

        with caplog.at_level(logging.WARNING, logger="src.retrieval.search"):
            result = hybrid_search(
                query="What clauses violate GDPR?",
                vector_store=vs,
                knowledge_graph=kg,
            )

        assert result.vector_results == []
        assert len(result.graph_results) > 0, "the healthy arm must still answer"
        assert "vector arm of hybrid_search raised a timeout" in caplog.text
        assert "exceeded 30s timeout budget" not in caplog.text
        assert "embedding timed out after 10.0s" in caplog.text

    def test_graph_timeout_does_not_leave_a_non_daemon_thread(self):
        """A get_neighbours() call that never returns must not be left running
        on a non-daemon thread. ThreadPoolExecutor workers are non-daemon and
        get joined by an atexit hook, so a hung call wrapped that way would
        hang interpreter shutdown even after hybrid_search itself returns.
        """
        vs = _build_vector_store()
        kg = MagicMock(spec=KnowledgeGraph)
        kg.get_neighbours = lambda name: threading.Event().wait()

        before = set(threading.enumerate())
        start = time.monotonic()
        result = hybrid_search(
            query="What clauses violate GDPR?",
            vector_store=vs,
            knowledge_graph=kg,
            graph_timeout=0.2,
        )
        elapsed = time.monotonic() - start

        assert elapsed < 5, "a hung get_neighbours call must not block hybrid_search"
        assert result.graph_results == []

        leaked = set(threading.enumerate()) - before
        assert leaked, "expected the hung get_neighbours call to leave a thread behind"
        assert all(t.daemon for t in leaked), (
            "a leaked worker thread must be a daemon thread, or it blocks "
            "interpreter shutdown forever once it never returns"
        )

    def test_graph_timeout_is_a_shared_budget_not_per_entity(self):
        """graph_timeout must bound the whole graph arm, not each
        get_neighbours call individually - a per-call timeout lets the
        worst case grow with the number of entities extracted from the
        query instead of staying fixed.
        """
        vs = _build_vector_store()
        kg = MagicMock(spec=KnowledgeGraph)
        kg.get_neighbours = lambda name: (time.sleep(0.25), [])[1]

        start = time.monotonic()
        result = hybrid_search(
            # Extracts two entity names: "What" and "GDPR".
            query="What clauses violate GDPR?",
            vector_store=vs,
            knowledge_graph=kg,
            graph_timeout=0.3,
        )
        elapsed = time.monotonic() - start

        assert result.graph_results == []
        assert elapsed < 0.42, (
            "graph_timeout should bound the whole arm to ~0.3s; two "
            "0.25s-per-entity calls bounded individually would take ~0.5s"
        )
