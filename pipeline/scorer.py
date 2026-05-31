import re
from typing import Optional

from loguru import logger

from config import WEIGHTS, EXPERIENCE_SCORE_MAP, MIN_SCORE_CUTOFF

SKILL_ALIASES = {
    "ml": "machine learning",
    "k8s": "kubernetes",
    "ai": "artificial intelligence",
    "genai": "generative ai",
    "sql": "mysql postgresql sqlite",
    "js": "javascript",
    "ts": "typescript",
    "node": "node.js",
    "reactjs": "react",
    "expressjs": "express",
}



class MultiSignalScorer:
    def __init__(self, job_req, weights: Optional[dict] = None):
        self.job_req = job_req
        self.weights = weights or WEIGHTS

    def score(self, candidates: list[dict]) -> list[dict]:
        results = []
        for c in candidates:
            semantic = c.get("reranker_score", 0.0)
            skills = self._skills_overlap(c)
            career = self._career_signal(c)
            metadata = self._metadata_match(c)
            behavioral = self._behavioral_signal(c)

            final = (
                self.weights["semantic_match"] * semantic
                + self.weights["skills_overlap"] * skills
                + self.weights["career_signal"] * career
                + self.weights["metadata_match"] * metadata
                + self.weights["behavioral_signal"] * behavioral
            )

            if final < MIN_SCORE_CUTOFF:
                continue

            top_skills = self._top_matching_skills(c)
            explanation = self._generate_explanation(
                c, final, semantic, skills, career, metadata, behavioral
            )

            results.append({
                "candidate_id": c.get("id", ""),
                "name": c.get("name", ""),
                "final_score": round(final, 4),
                "semantic_match": round(semantic, 4),
                "skills_overlap": round(skills, 4),
                "career_signal": round(career, 4),
                "metadata_match": round(metadata, 4),
                "behavioral_signal": round(behavioral, 4),
                "top_matching_skills": ", ".join(top_skills[:5]),
                "explanation": explanation,
            })

        results.sort(key=lambda x: x["final_score"], reverse=True)
        for rank, r in enumerate(results, 1):
            r["rank"] = rank

        return results

    def _skills_overlap(self, c) -> float:
        req = set(s.lower() for s in self.job_req.required_skills)
        cand = self._get_candidate_skills(c)
        if not req:
            return 0.0
        overlap = len(req & cand) / len(req)

        if self.job_req.preferred_skills:
            pref = set(s.lower() for s in self.job_req.preferred_skills)
            pref_match = len(pref & cand) / len(pref) if pref else 0
            overlap = 0.7 * overlap + 0.3 * pref_match

        return min(overlap, 1.0)

    def _career_signal(self, c) -> float:
        exp_text = c.get("experience", "")
        years = self._extract_years(exp_text)
        level = self._detect_level(exp_text)

        req_seniority = self.job_req.seniority
        req_min, req_max = self.job_req.experience_range

        exp_score = 0.5
        if req_min > 0 or req_max < 99:
            if req_min <= years <= req_max:
                exp_score = 1.0
            elif years < req_min:
                exp_score = years / req_min * 0.8
            else:
                exp_score = max(0, 1.0 - (years - req_max) / req_max)

        level_score = 0.0
        if req_seniority and level:
            req_val = EXPERIENCE_SCORE_MAP.get(req_seniority, 0.5)
            cand_val = EXPERIENCE_SCORE_MAP.get(level, 0.5)
            diff = req_val - cand_val
            if diff <= 0:
                level_score = 1.0
            elif diff <= 0.2:
                level_score = 0.8
            elif diff <= 0.4:
                level_score = 0.5
            else:
                level_score = 0.3
        else:
            level_score = 0.5

        return 0.5 * exp_score + 0.5 * level_score

    def _metadata_match(self, c) -> float:
        score = 0.0
        parts = 0

        # Domain match: full + partial tiers
        if self.job_req.domain:
            text = f"{c.get('experience', '')} {c.get('title', '')} {c.get('education', '')}"
            lower = text.lower()
            domain_lower = self.job_req.domain.lower()
            if domain_lower in lower:
                score += 0.4
            elif any(seg in lower for seg in domain_lower.replace("_", " ").split()):
                score += 0.2
            parts += 1

        # Remote match: yes + partial (hybrid/office)
        if self.job_req.remote:
            cand_remote = c.get("remote", False)
            if cand_remote is True:
                score += 0.3
            elif isinstance(cand_remote, str) and "remote" in cand_remote.lower():
                score += 0.15
            parts += 1

        # Education match: full + partial tiers
        if self.job_req.education_required:
            cand_edu = c.get("education", "").lower()
            edu_matched = [e for e in self.job_req.education_required if e in cand_edu]
            if edu_matched:
                score += 0.3
            else:
                edu_keywords = ["b.tech", "b.e.", "b.s.", "m.tech", "m.s.", "phd", "bca", "mca"]
                if any(k in cand_edu for k in edu_keywords):
                    score += 0.1
            parts += 1

        # Location match
        if self.job_req.location:
            cand_loc = c.get("location", "").lower()
            if self.job_req.location.lower() in cand_loc:
                score += 0.2
            elif any(city in cand_loc for city in ["bangalore", "bengaluru", "pune", "hyderabad", "mumbai", "delhi", "gurgaon", "chennai"]):
                score += 0.1
            parts += 1

        if parts == 0:
            return 0.5

        return round(min(score, 1.0), 4)

    def _behavioral_signal(self, c) -> float:
        text = f"{c.get('title', '')} {c.get('experience', '')}".lower()

        # Leadership indicators
        leadership = {"lead", "manager", "head", "principal", "director", "staff", "vp", "vice president", "chief", "cto"}
        lead_score = 0.0
        if any(w in text for w in leadership):
            lead_score = 0.4

        # Mentorship / team-building indicators
        mentorship = {"mentor", "leadership", "team lead", "managed", "cross-functional", "stakeholder"}
        mentor_score = 0.0
        if any(w in text for w in mentorship):
            mentor_score = 0.3

        # Tenure stability indicator
        tenure_score = 0.0
        years = self._extract_years(text)
        if years >= 5:
            tenure_score = 0.2
        elif years >= 3:
            tenure_score = 0.1

        # Initiative / ownership indicators
        initiative = {"built", "designed", "architected", "founded", "created", "led", "spearheaded", "owned"}
        init_score = 0.0
        if any(w in text for w in initiative):
            init_score = 0.1

        return min(lead_score + mentor_score + tenure_score + init_score, 1.0)

    def _top_matching_skills(self, c) -> list[str]:
        req = set(s.lower() for s in self.job_req.required_skills)
        cand = self._get_candidate_skills(c)
        preferred = set(s.lower() for s in self.job_req.preferred_skills)
        matched = list(req & cand)
        matched_pref = [s for s in preferred & cand if s not in matched]
        return matched + matched_pref

    def _get_candidate_skills(self, c) -> set[str]:
        raw = c.get("skills", [])
        if isinstance(raw, str):
            raw = [s.strip() for s in raw.replace(",", ";").split(";") if s.strip()]
        skills = set(s.lower() for s in raw)
        expanded = set(skills)
        for alias, full in SKILL_ALIASES.items():
            if alias in skills:
                expanded.update(full.split())
        return expanded

    def _extract_years(self, text: str) -> int:
        text = text.lower()
        # Range: "3-5 years"
        m = re.search(r"(\d+)\s*[-–]\s*(\d+)\s*(?:years?|yrs?)", text)
        if m:
            return (int(m.group(1)) + int(m.group(2))) // 2
        # "5+ years of experience" or "5 years experience"
        m = re.search(r"(\d+)\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+\S+){0,5}?\s*(?:experience|exp)\b", text)
        if m:
            return int(m.group(1))
        # "5 years at / in / as / with Company" or just "5 years" at text start
        matches = re.findall(r"(?:^|[;,])\s*(\d+)\s*(?:years?|yrs?)\s+(?:at|as|in|of|with)", text)
        if matches:
            return int(matches[0])
        # Solo mention at end of text
        m = re.search(r"(\d+)\s*(?:years?|yrs?)\s*$", text)
        if m:
            return int(m.group(1))
        return 0

    def _detect_level(self, text: str) -> str:
        text = text.lower()
        if any(w in text for w in ("lead", "principal", "head", "staff", "director", "vp", "chief")):
            return "lead"
        if "senior" in text or "sr." in text:
            return "senior"
        if "mid" in text or "intermediate" in text:
            return "mid"
        if "junior" in text or "jr." in text or "entry" in text:
            return "entry"
        if "intern" in text:
            return "intern"
        return ""

    def _generate_explanation(
        self, c, final: float, semantic: float, skills: float,
        career: float, metadata: float, behavioral: float,
    ) -> str:
        parts = [f"Final score {final:.3f}"]

        signal_labels = [
            (semantic, "Semantic", 0.70, "strong semantic alignment with JD"),
            (skills, "Skills", 0.50, f"matched {len(self._top_matching_skills(c))} of {len(self.job_req.required_skills)} required skills"),
            (career, "Career", 0.60, "experience level and tenure aligned"),
            (metadata, "Metadata", 0.50, "domain/education fit"),
            (behavioral, "Behavioral", 0.50, "leadership and initiative indicators"),
        ]

        strengths = []
        for val, label, threshold, msg in signal_labels:
            parts.append(f"{label} ({val:.2f})")
            if val >= threshold:
                strengths.append(msg)

        if strengths:
            parts.append("— " + "; ".join(strengths))

        top_skills = self._top_matching_skills(c)[:3]
        if top_skills:
            parts.append(f"Key skills: {', '.join(top_skills)}")

        return " | ".join(parts)
