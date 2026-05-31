import numpy as np
from loguru import logger

from config import WEIGHTS, EXPERIENCE_SCORE_MAP, MIN_SCORE_CUTOFF


class MultiSignalScorer:
    def __init__(self, job_req):
        self.job_req = job_req
        self.weights = WEIGHTS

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
            explanation = self._generate_explanation(c, final, semantic, skills, career, metadata, behavioral)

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
        cand = set(s.lower() for s in c.get("skills", []))
        if not req:
            return 0.0
        overlap = len(req & cand) / len(req)
        return overlap

    def _career_signal(self, c) -> float:
        cand_level = self._detect_level(c.get("experience", ""))
        req_level = self.job_req.seniority
        if not req_level or not cand_level:
            return 0.5
        return EXPERIENCE_SCORE_MAP.get(cand_level, 0.5)

    def _metadata_match(self, c) -> float:
        score = 0.0
        if self.job_req.domain and self.job_req.domain.lower() in c.get("experience", "").lower():
            score += 0.5
        if self.job_req.remote and c.get("remote", False):
            score += 0.5
        return min(score, 1.0)

    def _behavioral_signal(self, c) -> float:
        leadership = {"lead", "manager", "head", "principal", "director"}
        text = f"{c.get('title', '')} {c.get('experience', '')}".lower()
        if any(w in text for w in leadership):
            return 1.0
        return 0.3

    def _top_matching_skills(self, c) -> list[str]:
        req = set(s.lower() for s in self.job_req.required_skills)
        cand = set(s.lower() for s in c.get("skills", []))
        return list(req & cand)

    def _detect_level(self, experience_text: str) -> str:
        text = experience_text.lower()
        if any(w in text for w in ("lead", "principal", "head", "staff", "director")):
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

    def _generate_explanation(self, c, final, semantic, skills, career, metadata, behavioral) -> str:
        parts = [
            f"Final score {final:.3f} — ",
            f"Semantic match ({semantic:.2f})",
            f"Skills overlap ({skills:.2f})",
            f"Career signal ({career:.2f})",
            f"Metadata match ({metadata:.2f})",
            f"Behavioral ({behavioral:.2f})",
        ]
        if semantic >= 0.7:
            parts.append(" — Strong semantic alignment")
        if skills >= 0.5:
            parts.append(f" — {'/'.join(self._top_matching_skills(c)[:3])}")
        return " | ".join(parts)
