# Evidence-Based Research Agent — Project Status

## Objective
Build an evidence-grounded research agent that produces structured reports with traceable citations and explicit uncertainty.

## Deadline
December 15, 2026 — Day 10

## Current progress
Day 2 — Reliable model adapter and retrieval foundations implemented.

## Completed
- [x] Development environment
- [x] Secure API configuration
- [x] Real LLM connectivity
- [x] ResearchInput and Claim schemas
- [x] Structured claim extractor
- [x] Reusable model adapter
- [x] Bounded retries and error classification
- [x] Offline reliability tests
- [x] Invalid structured response rejection
- [x] Insufficient-evidence response handling
- [x] Document and Chunk schemas
- [x] Sample document corpus

## Test results
- Tests collected: 22
- Tests passed: 22
- Tests failed: 0
- Execution time: 0.96 seconds

## Architecture decisions
- Python-first implementation.
- Groq as the initial LLM provider.
- Strict Pydantic validation.
- Schema-constrained generation.
- Dependency injection for model clients.
- HTTP timeout of 30 seconds in the current demo client.
- SDK automatic retries disabled in the current demo client.
- Application-level maximum of two request attempts.
- Fixed one-second retry delay.
- Offline unit testing using mocks.
- Character offsets for evidence provenance.
- BM25 as the planned initial retrieval method.

## Known limitations
- No automated document ingestion or retrieval.
- No automated exact source correspondence verification.
- No semantic claim verification.
- HTTP 429 recovery not implemented.
- Single-claim extraction.
- No backend API or browser interface.
- Sample documents are manually authored development fixtures.
- AI evaluation metrics not yet measured.

## Next milestone — Day 3
- Document ingestion.
- Stable document and chunk identifiers.
- Provenance-preserving chunking.
- Initial BM25 retrieval.
- Retrieval correctness tests.
