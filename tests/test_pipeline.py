import json
from unittest.mock import Mock

from app.ingestion import load_documents
from app.chunking import chunk_documents
from app.retriever import BM25Retriever
from app.schemas import ResearchInput
from app.claim_extractor import extract_claim
from app.model_adapter import GroqAdapter

def test_retrieval_to_claim_pipeline(tmp_path):
    passage = "SQLite permits only one writer at a time."

    (tmp_path / "sqlite.txt").write_text(
        passage, encoding="utf-8"
    )

    documents = load_documents(tmp_path)
    chunks = chunk_documents(documents)
    retriever = BM25Retriever(chunks)

    results = retriever.search("SQLite writer", top_k=1)

    assert len(results) == 1

    chunk = results[0].chunk

    request = ResearchInput(
        question="Does SQLite support concurrent writes?",
        source_id=chunk.chunk_id,
        passage=chunk.text,
    )

    client = Mock()
    choice = Mock()

    choice.finish_reason = "stop"
    choice.message.content = json.dumps({
        "answer": "Only one writer is permitted.",
        "source_id": chunk.chunk_id,
        "quote": passage,
        "status": "answered",
    })

    client.chat.completions.create.return_value.choices = [
        choice
    ]

    client.chat.completions.create.return_value.usage = None
    llm = GroqAdapter(client, "test-model")
    claim = extract_claim(request, llm)

    assert claim.status == "answered"
    assert claim.source_id == chunk.chunk_id
    assert claim.quote in chunk.text

    assert chunk.text == documents[0].text[
        chunk.start_char:chunk.end_char
    ]

    client.chat.completions.create.assert_called_once()

    messages = (
        client.chat.completions.create.call_args.kwargs[
            "messages"
        ]
    )

    assert json.loads(messages[1]["content"]) == (
        request.model_dump()
    )
