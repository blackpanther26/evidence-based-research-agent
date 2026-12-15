
import logging

from pathlib import Path

from app.config import load_settings
from app.model_adapter import (
    GroqAdapter,
    create_groq_client,
    LLMError
)
from app.ingestion import load_documents
from app.chunking import chunk_documents
from app.retriever import BM25Retriever
from app.research import run_research


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    logging.getLogger("httpx").setLevel(logging.WARNING)

    directory = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "documents"
    )

    documents = load_documents(directory)
    chunks = chunk_documents(documents)

    retriever = BM25Retriever(chunks)

    question = input("Research question: ").strip()

    settings = load_settings()
    client = create_groq_client(settings)

    try:
        llm = GroqAdapter(
            client=client,
            model=settings.groq_model,
        )

        result = run_research(
            question,
            retriever,
            llm,
        )

    except LLMError as exc:
        print("\nResearch execution failed.")
        print("Reason:", str(exc))

        cause = exc.__cause__

        print("Exception type:", type(cause).__name__)
        print("HTTP status:", getattr(cause, "status_code", None))

        body = getattr(cause, "body", None)

        if isinstance(body, dict):
            error = body.get("error", body)

            if isinstance(error, dict):
                print("Error code:", error.get("code"))

        return 1

    finally:
        client.close()

    print("\nStatus:", result.status)

    print("\nResearch plan:")

    for query in result.plan.subquestions:
        print("-", query)

    print("\nRetrieved chunks:", len(result.evidence.chunks))

    print("\nAccepted claims (LLM-assessed support):")

    if not result.accepted_claims:
        print("- No claims passed all verification checks.")

    for claim in result.citation_valid_claims:

        print("\n-", claim.statement)

        for reference in claim.evidence:

            print("  Source:", reference.source_id)
            print("  Quote:", reference.quote)

    print("\nRejected claims:")

    assessments_by_index = {
        assessment.claim_index: assessment
        for assessment in result.semantic_assessments
    }

    for verdict in result.rejected_claims:

        print("-", verdict.claim.statement)

        for issue in verdict.issues:
            print(" ", issue.source_id, issue.reason)

        assessment = assessments_by_index.get(
            verdict.claim_index
        )

        if assessment is not None:

            print("  Semantic status:", assessment.status)
            print("  Relevant:", assessment.relevant)
            print("  Model assessment:", assessment.reason)

        elif verdict.citation_valid:

            print("  Semantic assessment unavailable")

    print("\nLimitations:")

    if result.draft is None:
        print("- No matching evidence was retrieved.")

    else:
        for limitation in result.draft.limitations:
            print("- Model-reported:", limitation)

    print(
        "- Semantic assessments are model-generated "
        "and may be incorrect."
    )

    print(
        "- Source accuracy and corpus-wide contradictions "
        "are not independently verified."
    )
    
    print("\nReported token usage:")
    print("Input tokens:", llm.prompt_tokens)
    print("Completion tokens:", llm.completion_tokens)
    print(
        "Total tokens:",
        llm.prompt_tokens + llm.completion_tokens,
    )


if __name__ == "__main__":
    raise SystemExit(main())
