# AI Engineering Learning Log

## Day 1 — December 6, 2026

### Lessons completed
- LLM APIs and environment setup
- Prompt Engineering: Techniques & Patterns
- Structured Outputs and Pydantic — Day 1 portion

### Concepts learned
- LLM inference and API integration
- Prompt conditioning and message roles
- Temperature and top-p sampling
- Few-shot prompting versus fine-tuning
- JSON, JSON Schema and runtime validation
- Constrained decoding and token masking
- Dependency injection
- Mocking external dependencies
- Automated testing with pytest

### Practical achievements
- Configured an isolated Conda environment.
- Integrated Groq API.
- Implemented Pydantic data contracts.
- Implemented structured claim extraction.
- Tested valid and invalid model responses.

### Next action
Improve model adapter reliability and prepare document ingestion foundations on Day 2.

## Day 2 — December 7, 2026

### Concepts studied
- Structured output failures and recovery.
- HTTP timeouts and bounded retries.
- Retry amplification and exponential backoff.
- Exception inheritance and propagation.
- Dependency injection, mocking and parameterized tests.
- RAG architecture: indexing and querying.
- Document chunking, overlap and source provenance.
- Character offsets and cross-field Pydantic validation.

### Practical implementation
- Created a reusable model adapter with a two-attempt retry budget.
- Integrated retry handling into the existing claim extractor.
- Implemented offline tests for transient and non-retryable failures.
- Tested invalid structured output and insufficient-evidence responses.
- Implemented Document and Chunk schemas.
- Prepared three sample source documents.

### Independent practice
- Increased the retry budget temporarily and observed the expected test failure.
- Identified the distinction between schema validity and source correspondence.

### Remaining understanding gaps
- Reinforce cross-document validation during ingestion.
- Continue developing independent mocking and debugging skills.

### Test results
- 22 tests passed in 0.96 seconds.

## Day 3 — December 8, 2026

### Concepts covered
- Dense embeddings and semantic similarity.
- RAG indexing and querying phases.
- BM25, IDF, term-frequency saturation and length normalization.
- Deterministic hashing and source identity.
- Local and relational schema invariants.
- Provenance-preserving chunking.
- Defensive copying and index consistency.
- Regression and integration testing.

### Practical implementation
- Hardened schema and model response validation.
- Implemented UTF-8 document ingestion.
- Generated deterministic document and chunk identifiers.
- Implemented overlapping character-based chunking.
- Implemented reusable BM25 retrieval.
- Successfully executed live single-passage RAG using Groq.

### Verified results
- 87 tests passed in 1.00 seconds, reported local run.
- Three source documents containing 1,555 characters loaded successfully.
- Live SQLite claim returned a matching source ID and exact supporting quotation.
- Unrelated query returned no retrieval results.

### Next action
Implement a typed structured-generation adapter, research planning and an end-to-end multi-passage research pipeline.
