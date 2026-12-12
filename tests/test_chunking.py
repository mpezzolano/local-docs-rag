import pytest

from local_docs_rag.chunking import chunk_documents, split_text
from local_docs_rag.ingest import Document


def test_short_text_is_a_single_chunk():
    assert split_text("  hello world  ", size=100, overlap=10) == ["hello world"]


def test_chunks_respect_size_and_cover_all_words():
    words = [f"word{i}" for i in range(300)]
    text = " ".join(words)

    chunks = split_text(text, size=100, overlap=20)

    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    assert set(" ".join(chunks).split()) >= set(words)


def test_consecutive_chunks_overlap():
    text = " ".join(f"w{i}" for i in range(200))
    first, second = split_text(text, size=100, overlap=30)[:2]
    assert first.split()[-1] in second


def test_prefers_paragraph_boundaries():
    text = "a" * 60 + "\n\n" + "b" * 60
    chunks = split_text(text, size=100, overlap=0)
    assert chunks == ["a" * 60, "b" * 60]


def test_text_without_separators_still_terminates():
    chunks = split_text("x" * 1000, size=100, overlap=99)
    assert all(len(c) <= 100 for c in chunks)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size=size, overlap=overlap)


def test_chunk_documents_numbers_chunks_per_source():
    docs = [Document("a.md", "one " * 100), Document("b.md", "two")]
    chunks = chunk_documents(docs, size=100, overlap=10)

    a_chunks = [c for c in chunks if c.source == "a.md"]
    assert [c.index for c in a_chunks] == list(range(len(a_chunks)))
    assert chunks[-1].source == "b.md" and chunks[-1].index == 0
    assert len(chunks[0].content_hash) == 64
