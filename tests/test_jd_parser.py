from pipeline.jd_parser import JDParser, JobRequirements


def test_parse_required_skills():
    parser = JDParser()
    text = "Required Skills: Python, PostgreSQL, Docker"
    req = parser.parse(text)
    assert "python" in req.required_skills
    assert "postgresql" in req.required_skills
    assert "docker" in req.required_skills


def test_parse_preferred_skills():
    parser = JDParser()
    text = """Required Skills:
- Python

Preferred Skills:
- Go
- Kafka"""
    req = parser.parse(text)
    assert "python" in req.required_skills
    assert "go" in req.preferred_skills
    assert "kafka" in req.preferred_skills


def test_parse_seniority():
    parser = JDParser()
    assert parser.parse("Senior Engineer").seniority == "senior"
    assert parser.parse("Junior Developer").seniority == "entry"
    assert parser.parse("Lead Architect").seniority == "lead"
    assert parser.parse("Principal Engineer").seniority == "lead"
    assert parser.parse("Intern wanted").seniority == "intern"
    assert parser.parse("No level mentioned").seniority == ""


def test_parse_experience():
    parser = JDParser()
    assert parser.parse("5+ years of experience").experience_range == (5, 99)
    assert parser.parse("3-5 years experience").experience_range == (3, 5)
    assert parser.parse("10+ years exp").experience_range == (10, 99)
    assert parser.parse("No mention").experience_range == (0, 99)


def test_parse_domain():
    parser = JDParser()
    assert parser.parse("Domain: fintech").domain == "fintech"
    assert parser.parse("SaaS enterprise").domain == "saas"
    assert parser.parse("Healthcare industry").domain == "healthcare"
    assert parser.parse("No domain").domain == ""


def test_parse_remote():
    parser = JDParser()
    assert parser.parse("Remote position").remote is True
    assert parser.parse("On-site only").remote is False


def test_parse_education():
    parser = JDParser()
    req = parser.parse("PhD in CS preferred. Bachelor's required.")
    assert "phd" in req.education_required
    assert "bachelors" in req.education_required


def test_parse_location():
    parser = JDParser()
    req = parser.parse("Based in Bangalore. Remote OK.")
    if parser.nlp:
        assert req.location == "Bangalore"


def test_parse_empty_text():
    parser = JDParser()
    req = parser.parse("")
    assert req.required_skills == []
    assert req.preferred_skills == []
    assert req.seniority == ""
    assert req.experience_range == (0, 99)


def test_job_requirements_dataclass():
    req = JobRequirements(
        required_skills=["python", "docker"],
        seniority="senior",
        experience_range=(3, 7),
        domain="fintech",
        remote=True,
    )
    assert req.required_skills == ["python", "docker"]
    assert req.seniority == "senior"
    assert req.experience_range == (3, 7)
    assert req.domain == "fintech"
    assert req.remote is True
