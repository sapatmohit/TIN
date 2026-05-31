from pipeline.reranker import CrossEncoderReranker


class FakeEmbedder:
    def embed(self, texts):
        import numpy as np
        rng = np.random.RandomState(42)
        embs = rng.randn(len(texts), 1024).astype(np.float32)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        return embs / norms

    def embed_text(self, text):
        import numpy as np
        emb = np.random.RandomState(42).randn(1024).astype(np.float32)
        return emb / np.linalg.norm(emb)


def test_rerank_empty():
    rr = CrossEncoderReranker(fallback_embedder=FakeEmbedder())
    result = rr.rerank("test query", [], top_k=10)
    assert result == []


def test_rerank_returns_correct_count():
    rr = CrossEncoderReranker(fallback_embedder=FakeEmbedder())
    candidates = [
        {"id": f"C{i}", "name": f"User {i}", "title": "Engineer", "skills": ["Python"], "experience": "5 years"}
        for i in range(20)
    ]
    result = rr.rerank("test query", candidates, top_k=5)
    assert len(result) == 5


def test_rerank_sorts_by_score():
    rr = CrossEncoderReranker(fallback_embedder=FakeEmbedder())
    candidates = [
        {"id": f"C{i}", "name": f"User {i}", "title": "Engineer", "skills": ["Python"], "experience": "5 years"}
        for i in range(10)
    ]
    result = rr.rerank("test query", candidates, top_k=10)
    scores = [r["reranker_score"] for r in result]
    for i in range(len(scores) - 1):
        assert scores[i] >= scores[i + 1]


def test_rerank_adds_score_fields():
    rr = CrossEncoderReranker(fallback_embedder=FakeEmbedder())
    candidates = [
        {"id": "C1", "name": "User", "title": "Engineer", "skills": ["Python"], "experience": "3 years"}
    ]
    result = rr.rerank("test query", candidates, top_k=5)
    assert "reranker_score" in result[0]
    assert "reranker_rank" in result[0]
    assert result[0]["reranker_rank"] == 1


def test_rerank_skills_as_string():
    rr = CrossEncoderReranker(fallback_embedder=FakeEmbedder())
    candidates = [
        {"id": "C1", "name": "User", "title": "Engineer", "skills": "Python, Docker", "experience": ""}
    ]
    result = rr.rerank("test query", candidates, top_k=5)
    assert len(result) == 1


def test_rerank_no_fallback():
    rr = CrossEncoderReranker()
    candidates = [
        {"id": "C1", "name": "User", "title": "Engineer", "skills": ["Python"], "experience": "3 years"}
    ]
    result = rr.rerank("test query", candidates, top_k=5)
    assert len(result) == 1
    # Without embedder, if cross-encoder is available we get a normalized score;
    # otherwise default is 0.5. Either is valid.
    assert result[0]["reranker_score"] in (0.0, 0.5)
