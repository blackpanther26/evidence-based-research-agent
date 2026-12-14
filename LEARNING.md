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

### Next action
Day 6 — Verification Gates and Guardrails. Implement semantic claim verification and adversarial checks.
