from pipeline.jd_parser import JobRequirements
from pipeline.scorer import MultiSignalScorer


SAMPLE_CANDIDATE = {
    "id": "C001",
    "name": "Test User",
    "title": "Senior Software Engineer",
    "skills": ["Python", "Docker", "Kubernetes", "AWS", "PostgreSQL"],
    "experience": "8 years at Flipkart as senior backend engineer",
    "education": "B.Tech Computer Science, IIT Bombay",
    "remote": True,
}

SAMPLE_JOB = JobRequirements(
    required_skills=["python", "docker", "kubernetes", "aws", "postgresql"],
    preferred_skills=["go", "kafka"],
    seniority="senior",
    experience_range=(5, 10),
    domain="fintech",
    remote=True,
)


def test_scorer_returns_ranked():
    scorer = MultiSignalScorer(SAMPLE_JOB)
    candidates = [dict(SAMPLE_CANDIDATE)]
    candidates[0]["reranker_score"] = 0.9
    results = scorer.score(candidates)
    assert len(results) == 1
    assert results[0]["rank"] == 1
    assert results[0]["final_score"] > 0


def test_scorer_skills_overlap():
    scorer = MultiSignalScorer(SAMPLE_JOB)
    score = scorer._skills_overlap(SAMPLE_CANDIDATE)
    assert score > 0.5  # 5/5 required skills matched
    assert score <= 1.0


def test_scorer_skills_overlap_partial():
    job = JobRequirements(required_skills=["python", "go", "rust", "react"])
    scorer = MultiSignalScorer(job)
    c = dict(SAMPLE_CANDIDATE)
    score = scorer._skills_overlap(c)
    assert score == 0.25  # only "python" matches


def test_scorer_skills_overlap_empty_requirements():
    job = JobRequirements(required_skills=[])
    scorer = MultiSignalScorer(job)
    assert scorer._skills_overlap(SAMPLE_CANDIDATE) == 0.0


def test_scorer_career_signal():
    scorer = MultiSignalScorer(SAMPLE_JOB)
    score = scorer._career_signal(SAMPLE_CANDIDATE)
    assert 0 <= score <= 1.0


def test_scorer_metadata_match():
    scorer = MultiSignalScorer(SAMPLE_JOB)
    score = scorer._metadata_match(SAMPLE_CANDIDATE)
    assert score > 0  # remote matches


def test_scorer_behavioral_signal():
    c = dict(SAMPLE_CANDIDATE)
    c["title"] = "Lead Software Engineer"
    scorer = MultiSignalScorer(SAMPLE_JOB)
    score = scorer._behavioral_signal(c)
    assert score > 0  # "Lead" in title
    assert score <= 1.0


def test_scorer_top_matching_skills():
    scorer = MultiSignalScorer(SAMPLE_JOB)
    skills = scorer._top_matching_skills(SAMPLE_CANDIDATE)
    assert len(skills) == 5
    assert "python" in skills
    assert "docker" in skills


def test_scorer_cutoff():
    scorer = MultiSignalScorer(SAMPLE_JOB)
    c = dict(SAMPLE_CANDIDATE)
    c["reranker_score"] = 0.0
    c["skills"] = []  # Zero skills overlap too
    c["experience"] = "No relevant experience"
    c["remote"] = False
    results = scorer.score([c])
    assert len(results) == 0


def test_scorer_explanation():
    scorer = MultiSignalScorer(SAMPLE_JOB)
    c = dict(SAMPLE_CANDIDATE)
    c["reranker_score"] = 0.85
    results = scorer.score([c])
    assert "Final" in results[0]["explanation"]
    assert "Semantic" in results[0]["explanation"]
    assert "Skills" in results[0]["explanation"]


def test_scorer_multiple_candidates():
    scorer = MultiSignalScorer(SAMPLE_JOB)
    candidates = []
    for i in range(5):
        c = dict(SAMPLE_CANDIDATE)
        c["id"] = f"C{i:04d}"
        c["reranker_score"] = 0.9 - (i * 0.1)
        candidates.append(c)
    results = scorer.score(candidates)
    assert len(results) == 5
    scores = [r["final_score"] for r in results]
    for i in range(len(scores) - 1):
        assert scores[i] >= scores[i + 1]


def test_scorer_empty():
    scorer = MultiSignalScorer(SAMPLE_JOB)
    results = scorer.score([])
    assert results == []
