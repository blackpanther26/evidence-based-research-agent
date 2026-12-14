# Evidence-Based Research Agent — Project Status

## Objective

Build an evidence-grounded research agent that produces structured reports with traceable citations and explicit uncertainty.

## Deadline

December 15, 2026 — Day 10.

## Current Progress

Day 5 — Working multi-source research prototype with request limits, token tracking, cooperative deadlines and basic logging.

## Completed

- [x] Groq integration, strict Pydantic contracts and centralized settings.
- [x] Typed structured-generation adapter and dependency injection.
- [x] Immutable source records, document ingestion and deterministic IDs.
- [x] Provenance-preserving chunking and BM25 retrieval.
- [x] Research planning and deduplicated multi-query evidence collection.
- [x] Atomic-claim generation, explicit limitations and abstention.
- [x] Exact source ID and quotation verification.
- [x] End-to-end research orchestration and CLI.
- [x] Bounded transport retries and API request limits.
- [x] Completion-token limits and token usage tracking.
- [x] Cooperative execution deadline and dynamic request timeouts.
- [x] Generation-stage, retry and latency logging.
- [x] Offline regression and opt-in live LLM tests.

## Architecture Decisions

- Flat modular Python architecture with a fixed research workflow.
- StructuredLLM protocol and reusable GroqAdapter.
- Strict structured outputs and local Pydantic validation.
- Two attempts per logical generation, one-second retry delay and SDK retries disabled.
- Fresh adapter per research run, with a maximum of six API attempts including retries.
- Maximum 4,096 completion tokens per request.
- Cooperative 90-second execution budget with request timeouts capped at 30 seconds.
- Immutable Document and Chunk records with deterministic SHA-256 identifiers.
- 400-character chunks, 60-character overlap and BM25 retrieval.
- 1–3 research queries, top three results per query and at most nine unique chunks.
- Up to eight draft claims, 1–3 references per claim and three model-reported limitations.
- Independent citation verification; invalid references cause claim rejection.
- Native tool calling deferred because the current workflow does not require it.
- [Architecture board](https://app.excalidraw.com/s/VzgxSvxpxp/5xRohjAP7I8)

## Known Limitations

- Lexical retrieval, planner drift and chunk boundaries can affect evidence quality.
- Semantic support, relevance and atomicity are not independently verified.
- No strict cumulative token budget or comprehensive input-size limits.
- Cooperative deadline does not guarantee hard wall-clock cancellation.
- Failed requests may consume unreported tokens.
- Comprehensive error handling and formal AI evaluation remain pending.
- No backend API, browser UI, CI or deployment.

## Next Milestone — Day 6

- Study Verification Gates and Guardrails.
- Implement semantic verification separately from citation verification.
- Introduce explicit semantic support verdicts.
- Test unsupported claims, misleading evidence and prompt injection.
- Preserve abstention, execution limits and regression coverage.
