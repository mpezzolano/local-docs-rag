import pytest

from local_docs_rag.ingest import load_documents


def test_loads_supported_files_recursively_and_sorted(tmp_path):
    (tmp_path / "b.md").write_text("# B")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.mdx").write_text("# A")
    (tmp_path / "notes.txt").write_text("plain")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / "empty.md").write_text("   \n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "hidden.md").write_text("should be skipped")

    docs = load_documents(tmp_path)

    assert [d.source for d in docs] == ["b.md", "notes.txt", "sub/a.mdx"]
    assert docs[0].text == "# B"


def test_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")
