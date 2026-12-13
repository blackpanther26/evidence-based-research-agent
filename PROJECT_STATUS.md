# Evidence-Based Research Agent — Project Status

## Objective

Build an evidence-grounded research agent that produces structured reports with traceable citations and explicit uncertainty.

## Deadline

December 15, 2026 — Day 10 (unchanged; schedule behind plan).

## Current Progress

Day 4 — Working multi-source research prototype; fixed Python workflow and CLI. Final source review completed December 13, 2026 (main tree 172461cbae53ca48f863ce6a6f6b487cdff32ce9). Not production-ready.

## Completed

- [x] Environment, Groq integration, strict Pydantic contracts and centralized settings.
- [x] Typed structured-generation adapter, injected dependencies and bounded transport retries.
- [x] Immutable source records, UTF-8 ingestion, deterministic IDs and provenance-preserving chunking.
- [x] In-memory BM25 retrieval with deterministic ranking and defensive copying.
- [x] Research planning and deduplicated multi-query evidence collection.
- [x] Atomic-claim draft generation, explicit limitations and abstention.
- [x] Independent exact source ID/quote verification and per-claim verdicts.
- [x] End-to-end orchestration, CLI and controlled LLM failure handling.
- [x] Offline integration and opt-in live LLM tests.

## Test Results

- Reported: 159 offline tests passed, 4 skipped (0.21 s); 4 live tests passed (4.49 s).
- Live model: openai/gpt-oss-20b. Synthetic multi-source comparison and abstention passed.
- SQLite/PostgreSQL comparison: 6/8 draft claims passed citation checks on a successful run; earlier HTTP 400 json_validate_failed and another request failure. Root cause unresolved.
- Code inspected on GitHub; tests not independently rerun.

## Architecture Decisions

- Flat modular Python architecture; fixed workflow rather than autonomous agent.
- StructuredLLM protocol and GroqAdapter; strict Pydantic validation, explicit error categories.
- Two API attempts, one-second retry delay, 30-second client timeout, SDK retries disabled; no blanket HTTP 400 retry.
- Frozen Document/Chunk; SHA-256 filename/content IDs and exact parent spans.
- 400-character chunks, 60-character overlap; BM25 baseline.
- 1–3 queries, top 3 per query; at most 9 unique chunks, query associations preserved.
- Up to 8 draft claims, 1–3 references per claim, up to 3 model-reported limitations.
- Reject any claim with an invalid reference; preserve draft and verdicts; citation validity is not semantic support.
- Fast offline regressions plus opt-in live tests.
- [Architecture board](https://app.excalidraw.com/s/VzgxSvxpxp/5xRohjAP7I8)

## Known Limitations

- Intermittent structured-generation failures; no run-level budget, regeneration policy or complete diagnostics.
- Character chunk boundaries, lexical retrieval and planner drift; exact quotes sometimes rejected.
- Semantic support, relevance, atomicity and contradiction resolution not enforced; model limitations unverified.
- Mutable draft/verdict internals; trusted in-process contracts.
- CLI handles LLM errors but not all input, configuration or ingestion errors; rejected quote diagnostics not yet printed.
- Small corpus, no formal AI evaluation, safe input limits or production observability.
- No backend API, UI, CI or deployment; README incomplete.

## Next Milestone — Day 5

- Classify provider-generation vs request failures; bounded recovery without retry amplification.
- Enforce call/token/time budgets and safe diagnostics; regression and live tests.
- Preserve failure vs abstention and exact citation integrity.
- Prioritize semantic verification, evaluation and a reproducible release; defer optional agent-loop expansion if deadline requires.
