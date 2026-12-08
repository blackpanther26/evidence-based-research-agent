import hashlib
import json
from pathlib import Path

from app.schemas import Document


SUPPORTED_EXTENSIONS = {".txt", ".md"}

def generate_document_id(
    filename: str,
    text: str
) -> str:
    payload = json.dumps(
        [filename, text],
        ensure_ascii=False, # Preserve non-ASCII characters in the text
        separators=(",", ":"), # Use compact separators to reduce the size of the JSON string
    ).encode("utf-8")

    digest = hashlib.sha256(payload).hexdigest()

    return f"doc_{digest}"

def load_document(path: Path) -> Document:
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension: {path.suffix}"
        )

    if not path.is_file():
        raise FileNotFoundError(
            f"Document file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
        newline="" # Preserve original line endings
    ) as file:
        text = file.read()

    return Document(
        document_id=generate_document_id(path.name, text),
        filename=path.name,
        text=text,
    )

def load_documents(directory: Path) -> list[Document]:
    if not directory.is_dir():
        raise NotADirectoryError(
            f"Invalid document directory: {directory}"
        )

    paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not paths:
        raise ValueError("No supported documents found")

    return [load_document(path) for path in paths]
