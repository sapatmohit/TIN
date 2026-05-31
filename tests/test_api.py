from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "reranker_available" in data
    assert "device" in data


def test_rank_empty_jd():
    resp = client.post("/rank", json={
        "jd_text": "",
        "candidates": [{"id": "C1", "skills": ["Python"]}],
    })
    assert resp.status_code == 400


def test_rank_empty_candidates():
    resp = client.post("/rank", json={
        "jd_text": "Senior Engineer",
        "candidates": [],
    })
    assert resp.status_code == 400


def test_rank_single_candidate():
    resp = client.post("/rank", json={
        "jd_text": "Senior Python Engineer. Required: Python, Docker.",
        "candidates": [{
            "id": "C001",
            "name": "Test User",
            "title": "Software Engineer",
            "skills": ["Python", "Docker"],
            "experience": "5 years",
            "education": "",
            "location": "",
            "remote": False,
        }],
        "top_k": 1,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["total_candidates"] == 1
    assert data["returned_count"] == 1
    assert len(data["results"]) == 1
    assert data["results"][0]["candidate_id"] == "C001"
    assert "timing_ms" in data


def test_rank_top_k():
    resp = client.post("/rank", json={
        "jd_text": "Engineer role. Required: Python.",
        "candidates": [
            {"id": f"C{i:04d}", "skills": ["Python"]}
            for i in range(10)
        ],
        "top_k": 3,
    })
    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 3


def test_rank_result_structure():
    resp = client.post("/rank", json={
        "jd_text": "Senior Python Engineer. Required: Python, Docker, AWS.",
        "candidates": [{
            "id": "C001",
            "name": "Test",
            "title": "Engineer",
            "skills": ["Python", "Docker", "AWS"],
            "experience": "5 years at Infosys",
            "education": "B.Tech in CS",
            "location": "Bangalore",
            "remote": False,
        }],
        "top_k": 1,
    })
    data = resp.json()
    r = data["results"][0]
    assert "candidate_id" in r
    assert "final_score" in r
    assert "semantic_match" in r
    assert "skills_overlap" in r
    assert "explanation" in r
