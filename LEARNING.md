# AI Engineering Learning Log

## Day 1 — December 6, 2026

### Concepts covered
- LLM APIs, inference and environment setup.
- Prompt engineering, message roles, temperature and top-p sampling.
- Few-shot prompting versus fine-tuning.
- JSON Schema, Pydantic, constrained decoding and token masking.
- Dependency injection, mocking and automated testing with pytest.

### Practical implementation
- Configured the isolated Conda environment and Groq integration.
- Implemented structured claim extraction and Pydantic data contracts.

## Day 2 — December 7, 2026

### Concepts covered
- Structured-output failures, HTTP timeouts and bounded retries.
- Retry amplification, exception inheritance and propagation.
- Parameterized tests and mocking external dependencies.
- RAG indexing, chunking, overlap and source provenance.
- Character offsets and cross-field validation.

### Practical implementation
- Created a reusable model adapter with a two-attempt retry policy.
- Integrated retries into claim extraction.
- Implemented Document and Chunk schemas and prepared sample documents.

## Day 3 — December 8, 2026

### Concepts covered
- Dense embeddings and semantic similarity.
- RAG indexing and querying.
- BM25, IDF, term-frequency saturation and length normalization.
- Deterministic hashing and source identity.
- Provenance-preserving chunking, defensive copying and index consistency.

### Practical implementation
- Hardened schema and model-response validation.
- Implemented UTF-8 document ingestion and deterministic identifiers.
- Implemented overlapping chunks and reusable BM25 retrieval.
- Integrated single-passage RAG.

## Day 4 — December 9–13, 2026

### Concepts covered
- Agent loops versus fixed workflows.
- Multi-query RAG orchestration.
- Protocol, TypeVar and dependency inversion.
- Configuration management and composition root.
- Atomic claims, nested structured outputs and abstention.
- Citation integrity versus semantic support.
- Software testing versus AI evaluation.

### Practical implementation
- Introduced immutable source records, typed structured generation and centralized settings.
- Implemented research planning and deduplicated evidence collection.
- Implemented structured report generation and exact citation verification.
- Added end-to-end orchestration, explicit research outcomes and CLI error handling.

## Day 5 — December 13–14, 2026

### Concepts covered
- Tool schemas, registries, dispatch and argument validation.
- Sequential and parallel tool calls.
- Context windows, token allocation and relevance filtering.
- Context compression and memory systems.
- Run-level execution budgets and retry amplification.
- Monotonic clocks, cooperative deadlines and request timeouts.
- Token usage tracking, logging and latency measurement.
- Mock configuration and test isolation.

### Practical implementation
- Added a shared API request-count budget.
- Limited completion tokens per request.
- Implemented cumulative reported token usage tracking.
- Added a cooperative execution deadline and dynamic request timeouts.
- Implemented generation-stage, retry and latency logging.
- Updated mock responses and isolated live test fixtures.

### Engineering decisions
- Retained the existing fixed research workflow.
- Deferred native tool calling and unnecessary context-management abstractions.
- Deferred structured-generation recovery while preserving existing transport retries.

## Day 6 — December 15, 2026

### Concepts covered
- Verification gates and deterministic versus semantic validation.
- Acceptance criteria, guardrails and defense in depth.
- Direct and indirect prompt injection, jailbreaks and trust boundaries.
- Semantic support, contradiction, insufficient evidence and relevance.
- Batched LLM verification and response correspondence validation.
- Centralized acceptance policies and derived state.
- Fail-closed execution and error propagation.
- Provider rate limits (RPM and TPM) and completion-token budgets.
- Retry-After handling, bounded regeneration and callback functions.

### Practical implementation
- Implemented batched semantic verification with strict response contracts.
- Integrated citation validity, semantic support and relevance into claim acceptance.
- Updated research statuses and CLI reporting.
- Hardened report generation and verification prompts.
- Added semantic verification, adversarial and integration tests.
- Made completion-token limits configurable.
- Implemented live-test pacing.
- Added bounded recovery for HTTP 429 and json_validate_failed errors.
- Enforced request and deadline budgets before retry waiting.

### Engineering decisions
- Retained separate deterministic and probabilistic verification stages.
- Used one batched semantic verification request per report.
- Preserved strict validation without repairing malformed model output.
- Retained the fixed modular research workflow.

### Next action
Day 7 — Formal AI evaluation, retrieval quality and evidence coverage.
