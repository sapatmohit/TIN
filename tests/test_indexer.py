import numpy as np
from pipeline.indexer import FAISSIndexer


def test_flatip_build_and_search():
    d = 64
    indexer = FAISSIndexer(dimension=d, index_type="FlatIP")
    assert indexer.index_type == "FlatIP"
    assert indexer.index_size == 0


def test_fit_and_search():
    d = 64
    n = 50
    rng = np.random.RandomState(42)
    embeddings = rng.randn(n, d).astype(np.float32)
    ids = [f"CAND-{i:04d}" for i in range(n)]

    indexer = FAISSIndexer(dimension=d)
    indexer.fit(embeddings, ids)
    assert indexer.index_size == n

    query = rng.randn(d).astype(np.float32)
    result_ids, scores = indexer.search(query, k=5)
    assert len(result_ids) == 5
    assert len(scores) == 5
    assert result_ids[0].startswith("CAND-")


def test_search_returns_correct_k():
    d = 64
    n = 20
    ids = [f"C-{i}" for i in range(n)]
    emb = np.random.randn(n, d).astype(np.float32)

    indexer = FAISSIndexer(dimension=d)
    indexer.fit(emb, ids)

    result_ids, _ = indexer.search(np.random.randn(d).astype(np.float32), k=3)
    assert len(result_ids) == 3

    result_ids, _ = indexer.search(np.random.randn(d).astype(np.float32), k=50)
    assert len(result_ids) == 20


def test_search_empty_index():
    d = 64
    indexer = FAISSIndexer(dimension=d)
    query = np.random.randn(d).astype(np.float32)
    ids, scores = indexer.search(query, k=10)
    assert ids == []
    assert scores == []


def test_fit_mismatched_counts():
    d = 64
    indexer = FAISSIndexer(dimension=d)
    try:
        indexer.fit(np.random.randn(10, d).astype(np.float32), ["a"] * 5)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_normalize():
    d = 64
    indexer = FAISSIndexer(dimension=d)
    vectors = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normalized = indexer.normalize(vectors)
    assert np.abs(np.linalg.norm(normalized[0]) - 1.0) < 1e-6
    # Zero vector stays zero (np.where prevents NaN but 0/1 = 0)
    assert np.linalg.norm(normalized[1]) == 0.0


def test_reset():
    d = 32
    n = 10
    ids = [f"C-{i}" for i in range(n)]
    emb = np.random.randn(n, d).astype(np.float32)

    indexer = FAISSIndexer(dimension=d)
    indexer.fit(emb, ids)
    assert indexer.index_size == n

    indexer.reset()
    assert indexer.index_size == 0
    assert indexer.candidate_ids == []


def test_ivf_fallback_to_flatip():
    d = 1024
    n = 50
    ids = [f"C-{i}" for i in range(n)]
    emb = np.random.randn(n, d).astype(np.float32)

    indexer = FAISSIndexer(dimension=d, index_type="IVF")
    indexer.fit(emb, ids)
    # Should fall back to FlatIP since n is too small for IVF
    assert indexer.index_type == "FlatIP"
    assert indexer.index_size == n
