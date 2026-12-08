import re

from rank_bm25 import BM25Okapi

from app.schemas import Chunk, RetrievalResult


DEFAULT_TOP_K = 5


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


class BM25Retriever:

    def __init__(self, chunks: list[Chunk]):

        if not chunks:
            raise ValueError("Corpus must not be empty")

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Duplicate chunk IDs")

        self._chunks: list[Chunk] = []
        self._tokenized_corpus: list[list[str]] = []

        for chunk in chunks:

            tokens = tokenize(chunk.text)

            if tokens:
                self._chunks.append(
                    chunk.model_copy(deep=True)
                )
                self._tokenized_corpus.append(tokens)

        if not self._chunks:
            raise ValueError(
                "Corpus contains no searchable tokens"
            )

        self._token_sets = [
            set(tokens)
            for tokens in self._tokenized_corpus
        ]

        self._index = BM25Okapi(
            self._tokenized_corpus
        )

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[RetrievalResult]:

        if type(top_k) is not int or top_k <= 0:
            raise ValueError(
                "top_k must be a positive integer"
            )

        query_tokens = tokenize(query)

        if not query_tokens:
            raise ValueError(
                "Query contains no searchable tokens"
            )

        query_terms = set(query_tokens)

        scores = self._index.get_scores(query_tokens)

        candidate_indices = [
            i
            for i, tokens in enumerate(self._token_sets)
            if query_terms.intersection(tokens)
        ]

        ranked_indices = sorted(
            candidate_indices,
            key=lambda i: (
                -float(scores[i]),
                self._chunks[i].chunk_id,
            ),
        )

        return [
            RetrievalResult(
                chunk=self._chunks[i].model_copy(deep=True),
                score=float(scores[i]),
            )
            for i in ranked_indices[:top_k]
        ]
