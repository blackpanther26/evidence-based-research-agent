import pytest
from pydantic import ValidationError

from app.ingestion import (
    generate_document_id,
    load_document,
    load_documents,
)

def test_document_id_is_deterministic():
    first = generate_document_id("sqlite.txt", "SQLite")
    second = generate_document_id("sqlite.txt", "SQLite")

    assert first == second


def test_document_id_changes_with_content():
    first = generate_document_id("sqlite.txt", "SQLite")
    second = generate_document_id("sqlite.txt", "SQLite DB")

    assert first != second


def test_document_id_changes_with_filename():
    first = generate_document_id("first.txt", "SQLite")
    second = generate_document_id("second.txt", "SQLite")

    assert first != second

def test_load_document_preserves_text(tmp_path):
    path = tmp_path / "sqlite.txt"

    original = "SQLite   supports\r\ntransactions.\n"

    path.write_bytes(original.encode("utf-8"))

    document = load_document(path)

    assert document.text == original
    assert document.filename == "sqlite.txt"
    assert document.document_id == generate_document_id(
        path.name, original
    )

@pytest.mark.parametrize("text", ["", "   \n"])
def test_load_document_rejects_blank_text(tmp_path, text):
    path = tmp_path / "empty.txt"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValidationError):
        load_document(path)


def test_load_document_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "document.csv"
    path.write_text("data", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported"):
        load_document(path)


def test_load_document_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.txt")


def test_load_document_rejects_invalid_utf8(tmp_path):
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(UnicodeDecodeError):
        load_document(path)


def test_load_documents(tmp_path):
    (tmp_path / "b.txt").write_text("Redis")
    (tmp_path / "a.md").write_text("SQLite")
    (tmp_path / "ignored.csv").write_text("data")

    documents = load_documents(tmp_path)

    assert len(documents) == 2

    assert [doc.filename for doc in documents] == [
        "a.md",
        "b.txt",
    ]


def test_load_documents_rejects_empty_directory(tmp_path):
    with pytest.raises(ValueError, match="No supported"):
        load_documents(tmp_path)


def test_load_documents_rejects_invalid_directory(tmp_path):
    with pytest.raises(NotADirectoryError):
        load_documents(tmp_path / "missing")
