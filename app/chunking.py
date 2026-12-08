from app.schemas import Document, Chunk


DEFAULT_CHUNK_SIZE = 400
DEFAULT_OVERLAP = 60


def generate_chunk_id(
    document_id: str,
    start_char: int,
    end_char: int,
) -> str:
    return f"{document_id}:{start_char}:{end_char}"


def validate_chunk(
    chunk: Chunk,
    document: Document,
) -> None:

    if chunk.document_id != document.document_id:
        raise ValueError("Document ID mismatch")

    if not (
        0 <= chunk.start_char
        < chunk.end_char
        <= len(document.text)
    ):
        raise ValueError("Chunk offsets out of bounds")

    expected_text = document.text[
        chunk.start_char:chunk.end_char
    ]

    if chunk.text != expected_text:
        raise ValueError(
            "Chunk text does not match parent document"
        )


def chunk_document(
    document: Document,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if not 0 <= overlap < chunk_size:
        raise ValueError(
            "Overlap must be nonnegative and smaller than chunk size"
        )

    chunks: list[Chunk] = []
    stride = chunk_size - overlap
    text = document.text

    for start in range(0, len(text), stride):

        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end]

        if chunk_text.strip():

            chunk = Chunk(
                chunk_id=generate_chunk_id(
                    document.document_id,
                    start,
                    end,
                ),
                document_id=document.document_id,
                text=chunk_text,
                start_char=start,
                end_char=end,
            )

            validate_chunk(chunk, document)
            chunks.append(chunk)

        if end == len(text):
            break

    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:

    chunks: list[Chunk] = []

    for document in documents:
        chunks.extend(
            chunk_document(
                document,
                chunk_size,
                overlap,
            )
        )

    return chunks
