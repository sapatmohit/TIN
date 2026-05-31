import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class JobRequirements:
    required_skills: list[str] = field(default_factory=list)
    preferred_skills: list[str] = field(default_factory=list)
    seniority: str = ""
    experience_range: tuple[int, int] = (0, 99)
    domain: str = ""
    remote: bool = False
    embedding: Optional[list[float]] = None


SKILL_KEYWORDS = {
    "python", "java", "javascript", "typescript", "go", "rust", "c++", "c#",
    "sql", "nosql", "mongodb", "postgresql", "redis", "elasticsearch",
    "react", "angular", "vue", "node.js", "django", "flask", "fastapi",
    "docker", "kubernetes", "terraform", "aws", "gcp", "azure",
    "machine learning", "deep learning", "nlp", "computer vision",
    "pytorch", "tensorflow", "scikit-learn", "pandas", "spark",
    "git", "ci/cd", "jenkins", "github actions",
    "graphql", "rest", "grpc", "kafka", "rabbitmq",
}

SENIORITY_PATTERNS = [
    (r"\blead\b|\bprincipal\b|\bhead\b|\bstaff\b", "lead"),
    (r"\bsenior\b|\bsr\.?\b", "senior"),
    (r"\bmid(?:-level)?\b|\bintermediate\b", "mid"),
    (r"\bjunior\b|\bjr\.?\b|\bentry\b|\bassociate\b", "entry"),
    (r"\bintern\b", "intern"),
]


def parse_jd(text: str) -> JobRequirements:
    lower = text.lower()

    required_skills = []
    preferred_skills = []

    for skill in SKILL_KEYWORDS:
        if skill in lower:
            required_skills.append(skill)

    preferred_match = re.search(r"(?:preferred|nice.to.have|bonus)\s*[::]*\s*(.+?)(?:\.|$)", lower)
    if preferred_match:
        raw = preferred_match.group(1)
        for skill in SKILL_KEYWORDS:
            if skill in raw and skill not in required_skills:
                preferred_skills.append(skill)

    seniority = ""
    for pattern, level in SENIORITY_PATTERNS:
        if re.search(pattern, lower):
            seniority = level
            break

    exp_pattern = r"(\d+)\+?\s*(?:years?|yrs?)(?:\s+of)?\s*(?:experience|exp)"
    exp_matches = re.findall(exp_pattern, lower)
    experience_range = (0, 99)
    if exp_matches:
        nums = [int(x) for x in exp_matches]
        experience_range = (min(nums), max(nums))

    domain = ""
    domain_keywords = {
        "healthcare": "healthcare",
        "fintech": "fintech",
        "e-commerce": "ecommerce",
        "saas": "saas",
        "enterprise": "enterprise",
    }
    for kw, label in domain_keywords.items():
        if kw in lower:
            domain = label
            break

    remote = bool(re.search(r"\bremote\b", lower))

    return JobRequirements(
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        seniority=seniority,
        experience_range=experience_range,
        domain=domain,
        remote=remote,
    )
