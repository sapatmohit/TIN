from pipeline.embedder import CandidateEmbedder, DEFAULT_FIELD_MAP


def test_default_field_map():
    assert DEFAULT_FIELD_MAP["name"] == "name"
    assert DEFAULT_FIELD_MAP["skills"] == "skills"
    assert DEFAULT_FIELD_MAP["experience"] == "experience"


def test_build_profile_text():
    embedder = CandidateEmbedder()
    c = {
        "id": "C001",
        "name": "Test User",
        "title": "Software Engineer",
        "skills": ["Python", "Docker"],
        "experience": "5 years",
        "education": "B.Tech",
        "location": "Bangalore",
        "remote": True,
    }
    text = embedder.build_profile_text(c)
    assert "Test User" in text
    assert "Software Engineer" in text
    assert "Python" in text
    assert "Docker" in text
    assert "5 years" in text
    assert "B.Tech" in text
    assert "Remote: Yes" in text


def test_build_profile_text_missing_fields():
    embedder = CandidateEmbedder()
    c = {"id": "C001"}
    text = embedder.build_profile_text(c)
    assert "Name:" in text
    assert "Title:" in text
    assert "Skills:" in text


def test_build_profile_text_skills_as_string():
    embedder = CandidateEmbedder()
    c = {
        "id": "C001",
        "name": "Test",
        "title": "Engineer",
        "skills": "Python, Docker, Kubernetes",
        "experience": "",
        "education": "",
    }
    text = embedder.build_profile_text(c)
    assert "Python" in text
    assert "Docker" in text
    assert "Kubernetes" in text


def test_build_profile_text_remote_false():
    embedder = CandidateEmbedder()
    c = {
        "id": "C001",
        "name": "Test",
        "title": "Engineer",
        "skills": [],
        "experience": "",
        "education": "",
        "remote": False,
    }
    text = embedder.build_profile_text(c)
    assert "Remote" not in text


def test_custom_field_map():
    field_map = {
        "name": "full_name",
        "title": "job_title",
        "skills": "skill_set",
        "experience": "work_history",
    }
    embedder = CandidateEmbedder(field_map=field_map)
    assert embedder.field_map["name"] == "full_name"
    c = {
        "id": "C001",
        "full_name": "Custom User",
        "job_title": "Dev Lead",
        "skill_set": ["Go", "K8s"],
        "work_history": "10 years",
    }
    text = embedder.build_profile_text(c)
    assert "Custom User" in text
    assert "Dev Lead" in text
    assert "Go" in text


def test_embed_single_text():
    embedder = CandidateEmbedder()
    emb = embedder.embed_text("test query")
    assert emb.shape == (1024,)
    assert emb.dtype in ("float32", "float16")  # fp16 on MPS


def test_embed_multiple_texts():
    embedder = CandidateEmbedder()
    embs = embedder.embed(["a", "b", "c"])
    assert embs.shape == (3, 1024)
