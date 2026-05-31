import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import spacy
from loguru import logger

from config import STAGE1_MODEL, DEVICE


@dataclass
class JobRequirements:
    required_skills: List[str] = field(default_factory=list)
    preferred_skills: List[str] = field(default_factory=list)
    seniority: str = ""
    experience_range: Tuple[int, int] = (0, 99)
    education_required: List[str] = field(default_factory=list)
    domain: str = ""
    remote: bool = False
    location: str = ""
    embedding: Optional[np.ndarray] = None


SKILL_KEYWORDS = {
    # Languages
    "python", "java", "javascript", "typescript", "go", "rust", "c++", "c#",
    "ruby", "php", "swift", "kotlin", "scala", "matlab", "perl",
    "shell", "bash", "powershell", "groovy",
    # Databases
    "sql", "nosql", "mysql", "postgresql", "postgres", "mongodb", "redis",
    "elasticsearch", "cassandra", "dynamodb", "bigquery", "snowflake",
    "oracle", "sqlite", "mariadb", "cosmosdb", "firestore",
    # Frontend
    "react", "angular", "vue", "svelte", "next.js", "nuxt", "redux",
    "html", "css", "sass", "tailwind", "bootstrap", "webpack", "vite",
    # Backend
    "node.js", "nodejs", "express", "django", "flask", "fastapi",
    "spring boot", "spring", "asp.net", "ruby on rails", "laravel",
    "graphql", "rest api", "rest", "grpc", "apollo",
    # Cloud & Infra
    "docker", "kubernetes", "k8s", "terraform", "ansible", "pulumi",
    "aws", "gcp", "azure", "cloudformation", "serverless",
    "jenkins", "github actions", "gitlab ci", "circleci", "ci/cd",
    "nginx", "apache", "istio", "envoy",
    # Data & ML
    "machine learning", "deep learning", "nlp", "computer vision",
    "pytorch", "tensorflow", "keras", "scikit-learn", "sklearn",
    "pandas", "numpy", "scipy", "spark", "pyspark", "hadoop",
    "airflow", "dbt", "kafka", "rabbitmq", "pub/sub",
    "llm", "langchain", "rag", "vector database", "chromadb",
    "generative ai", "genai", "fine-tuning", "lora", "qlora",
    # DevOps & Tools
    "git", "github", "gitlab", "bitbucket", "jira", "confluence",
    "prometheus", "grafana", "datadog", "sentry",
    "sonarqube", "snyk", "vault",
    # Mobile
    "react native", "flutter", "android", "ios",
}

SENIORITY_PATTERNS = [
    (r"\blead\b|\bprincipal\b|\bhead\b|\bstaff\b", "lead"),
    (r"\bsenior\b|\bsr\.?\b", "senior"),
    (r"\bmid(?:-level)?\b|\bintermediate\b", "mid"),
    (r"\bjunior\b|\bjr\.?\b|\bentry\b|\bassociate\b", "entry"),
    (r"\bintern\b", "intern"),
]

SECTION_PATTERNS = [
    (r"(?:required|must.have|essential|key)\s*(?:skills|qualifications|requirements)", "required"),
    (r"(?:preferred|nice.to.have|bonus|good.to.have|plus|desired)", "preferred"),
]

EDUCATION_KEYWORDS = {
    "phd": "phd",
    "ph.d.": "phd",
    "doctorate": "phd",
    "master": "masters",
    "m.s.": "masters",
    "ms": "masters",
    "masters": "masters",
    "bachelor": "bachelors",
    "b.s.": "bachelors",
    "bs": "bachelors",
    "bachelors": "bachelors",
    "b.e.": "bachelors",
    "b.tech": "bachelors",
    "m.tech": "masters",
}


class JDParser:
    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found. NER features disabled.")
            self.nlp = None

    def parse(self, text: str) -> JobRequirements:
        lower = text.lower()
        job_req = JobRequirements()

        # Section-based skill extraction
        sections = self._split_sections(text)
        req_skills_raw = []
        pref_skills_raw = []

        for section_text, section_type in sections:
            if section_type == "required":
                req_skills_raw.extend(self._extract_skills_list(section_text))
            elif section_type == "preferred":
                pref_skills_raw.extend(self._extract_skills_list(section_text))

        if not req_skills_raw:
            req_skills_raw = self._extract_skills_list(text)

        for skill in SKILL_KEYWORDS:
            esc = re.escape(skill)
            pattern = rf"(?<![a-z]){esc}(?![a-z])" if len(skill) <= 3 else esc
            context = " ".join(req_skills_raw).lower() if req_skills_raw else lower
            if re.search(pattern, context):
                job_req.required_skills.append(skill)
            elif pref_skills_raw:
                pref_context = " ".join(pref_skills_raw).lower()
                if re.search(pattern, pref_context):
                    job_req.preferred_skills.append(skill)

        job_req.required_skills = self._deduplicate_skills(job_req.required_skills)
        job_req.preferred_skills = self._deduplicate_skills(job_req.preferred_skills)

        for pattern, level in SENIORITY_PATTERNS:
            if re.search(pattern, lower):
                job_req.seniority = level
                break

        job_req.experience_range = self._extract_experience_range(lower)
        job_req.education_required = self._extract_education(lower)
        job_req.domain = self._extract_domain(lower)
        job_req.remote = bool(re.search(r"\bremote\b", lower))

        if self.nlp:
            doc = self.nlp(text[:5000])
            for ent in doc.ents:
                if ent.label_ == "GPE" and not job_req.location:
                    job_req.location = ent.text
                    break

        return job_req

    def set_embedding(self, job_req: JobRequirements, text: str):
        from FlagEmbedding import FlagModel
        model = FlagModel(
            STAGE1_MODEL,
            query_instruction_for_retrieval="",
            use_fp16=True if DEVICE in ("cuda", "mps") else False,
            devices=[DEVICE] if DEVICE != "cpu" else None,
        )
        emb = model.encode([text])[0]
        job_req.embedding = emb

    def _split_sections(self, text: str) -> list[tuple[str, str]]:
        lines = text.split("\n")
        sections = []
        current_section = []
        current_type = "body"

        for line in lines:
            lower = line.strip().lower()
            matched = False
            for pattern, stype in SECTION_PATTERNS:
                if re.search(pattern, lower):
                    if current_section:
                        sections.append((" ".join(current_section), current_type))
                    current_section = []
                    current_type = stype
                    matched = True
                    break
            if not matched:
                current_section.append(line)

        if current_section:
            sections.append((" ".join(current_section), current_type))

        return sections

    def _extract_skills_list(self, text: str) -> list[str]:
        items = []
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("-") or line.startswith("*") or line.startswith("•"):
                items.append(line.lstrip("-*• ").strip())
            elif re.match(r"^\d+\.", line):
                items.append(re.sub(r"^\d+\.\s*", "", line).strip())
        return items

    def _deduplicate_skills(self, skills: list[str]) -> list[str]:
        seen = []
        for s in skills:
            if s not in seen:
                seen.append(s)
        # Remove subsumed skills: "rest" is subsumed by "rest api"
        result = []
        for s in seen:
            if not any(s != other and s in other for other in seen):
                result.append(s)
        return result

    def _extract_experience_range(self, lower: str) -> tuple[int, int]:
        patterns = [
            r"(\d+)\s*-\s*(\d+)\s*(?:years?|yrs?)",
            r"(\d+)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:\w+\s+){0,5}?(?:experience|exp)",
            r"(?:experience|exp)\s*(?:of|:)?\s*(\d+)\s*-\s*(\d+)",
            r"(\d+)\+?\s*(?:years?|yrs?)\s+experience",
        ]
        for pat in patterns:
            match = re.search(pat, lower)
            if match:
                groups = match.groups()
                if len(groups) == 2:
                    return (int(groups[0]), int(groups[1]))
                return (int(groups[0]), 99)
        return (0, 99)

    def _extract_education(self, lower: str) -> list[str]:
        found = []
        for keyword, level in EDUCATION_KEYWORDS.items():
            if re.search(rf"\b{re.escape(keyword)}\b", lower):
                if level not in found:
                    found.append(level)
        return found

    def _extract_domain(self, lower: str) -> str:
        domain_keywords = {
            "healthcare": "healthcare",
            "fintech": "fintech",
            "e-commerce": "ecommerce",
            "ecommerce": "ecommerce",
            "saas": "saas",
            "enterprise": "enterprise",
            "cybersecurity": "cybersecurity",
            "security": "cybersecurity",
            "edtech": "edtech",
            "education": "edtech",
            "ai/ml": "ai_ml",
            "artificial intelligence": "ai_ml",
            "blockchain": "blockchain",
            "gaming": "gaming",
        }
        for kw, label in domain_keywords.items():
            if kw in lower:
                return label
        return ""
