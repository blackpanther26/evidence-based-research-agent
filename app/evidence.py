from dataclasses import dataclass

from app.schemas import Chunk, ResearchPlan
from app.retriever import BM25Retriever


TOP_K_PER_QUERY = 3


@dataclass
class EvidenceCollection:

    chunks: list[Chunk]
    query_sources: dict[str, list[str]]


def collect_evidence(
    plan: ResearchPlan,
    retriever: BM25Retriever,
) -> EvidenceCollection:

    unique_chunks: dict[str, Chunk] = {}
    query_sources: dict[str, list[str]] = {}

    for query in plan.subquestions:

        results = retriever.search(
            query,
            top_k=TOP_K_PER_QUERY,
        )

        source_ids: list[str] = []

        for result in results:

            chunk = result.chunk
            chunk_id = chunk.chunk_id

            if chunk_id not in unique_chunks:
                unique_chunks[chunk_id] = chunk

            source_ids.append(chunk_id)

        query_sources[query] = source_ids

    return EvidenceCollection(
        chunks=list(unique_chunks.values()),
        query_sources=query_sources,
    )
