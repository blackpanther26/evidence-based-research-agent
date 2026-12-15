# Evidence-Based Research Agent — Project Status

## Objective

Build an evidence-grounded research agent that produces structured reports with traceable citations, semantic verification and explicit uncertainty.

## Deadline

December 15, 2026 — Day 10.

## Current Progress

Day 6 — Working evidence-grounded research pipeline with deterministic citation verification, batched semantic verification, bounded recovery and explicit claim acceptance.

## Completed

- [x] Groq integration, strict Pydantic contracts and centralized settings.
- [x] Typed structured-generation adapter and dependency injection.
- [x] Immutable source records, document ingestion and deterministic IDs.
- [x] Provenance-preserving chunking and BM25 retrieval.
- [x] Research planning and deduplicated multi-query evidence collection.
- [x] Atomic-claim generation, explicit limitations and abstention.
- [x] Exact source ID and quotation verification.
- [x] Batched semantic support and relevance verification.
- [x] Centralized claim acceptance policy and derived research statuses.
- [x] End-to-end research orchestration and CLI.
- [x] Prompt hardening and untrusted-data boundaries.
- [x] Bounded retries, request limits and configurable completion-token limits.
- [x] Cooperative deadlines and dynamic request timeouts.
- [x] HTTP 429 and structured-generation failure recovery.
- [x] Token usage, generation-stage and latency logging.
- [x] Offline regression, live adversarial tests and evaluation pacing.

## Architecture Decisions

- Flat modular Python architecture with a fixed research workflow.
- StructuredLLM protocol and reusable GroqAdapter.
- Strict structured outputs and local Pydantic validation.
- Two attempts per logical generation, with SDK retries disabled.
- Provider-aware retry delays and budget checks before retry waiting.
- Fresh adapter per research run, with at most six API attempts.
- Configurable completion-token limit, defaulting to 4,096.
- Cooperative 90-second execution budget and request timeouts capped at 30 seconds.
- Immutable Document and Chunk records with deterministic SHA-256 identifiers.
- 400-character chunks, 60-character overlap and BM25 retrieval.
- 1–3 research queries, top three results per query and at most nine unique chunks.
- Up to eight draft claims, 1–3 references per claim and three model-reported limitations.
- Separate deterministic citation verification and batched LLM-based semantic verification.
- Claims accepted only when citation-valid, semantically supported and relevant.
- Fail-closed execution when verification cannot complete.
- Native tool calling deferred because the current workflow does not require it.
- [Architecture board](https://app.excalidraw.com/s/VzgxSvxpxp/5xRohjAP7I8)

## Known Limitations

- Lexical retrieval, planner drift and chunk boundaries can affect evidence quality.
- Semantic judgments are probabilistic and susceptible to correlated model errors.
- Source accuracy, atomicity, model-reported limitations and corpus-wide contradictions are not independently verified.
- Prompt hardening does not guarantee injection resistance.
- No strict cumulative token budget or comprehensive input-size limits.
- Cooperative deadlines do not guarantee hard wall-clock cancellation.
- Failed requests may consume unreported tokens.
- Provider rate limits can still cause execution failures.
- Formal AI evaluation and CLI output regression testing remain pending.
- No backend API, browser UI, CI or deployment.

## Next Milestone — Day 7

- Build a representative labelled evaluation dataset.
- Evaluate retrieval recall, citation integrity, semantic support precision and answer coverage.
- Evaluate conflicting evidence, partial support and adversarial cases.
- Establish a baseline before modifying chunking or retrieval.
- Improve retrieval and verification based on measured failures.
- Track quality, latency and token consumption.
