# Changelog

## [v1.0.0] — Initial Release

### Added
- JD Parser Agent with skill + seniority + experience extraction
- BGE large embeddings (BAAI/bge-large-en-v1.5) for candidate vectorization
- FAISS IVF index for sub-100ms first stage recall
- BGE cross-encoder reranker for precision second stage
- Multi-signal weighted scoring (semantic + skills + career + metadata + behavioral)
- Explainability string per ranked candidate
- Rich CLI leaderboard output
- Ranked CSV output in submission format

## [v2.0.0] — Planned

### Planned
- TIN Social Footprint Layer
- LinkedIn profile cross-verification
- GitHub activity scoring
- Twitter/X professional signal detection
- Social score as 6th signal in weighted formula
