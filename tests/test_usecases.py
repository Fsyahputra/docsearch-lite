"""Tests for SearchService orchestration with test doubles."""

from __future__ import annotations

import pytest

from docsearch_lite.errors import DocSearchError
from docsearch_lite.ids import document_id_for_path
from docsearch_lite.models import (
    IndexSnapshot,
    IngestResult,
)
from docsearch_lite.service import SearchService
from tests.support import (
    FakeIndex,
    FakeLlm,
    FakeStore,
    assert_docsearch_error,
    deny_directory_listing,
    deny_path_read,
    make_chunk,
    make_document,
    make_search_hit,
    make_settings,
    write_bytes_file,
    write_text_file,
)


def _service(settings, *, store=None, index=None, llm=None):
    store = store if store is not None else FakeStore()
    index = index if index is not None else FakeIndex()
    return (
        SearchService(settings=settings, store=store, index=index, llm=llm),
        store,
        index,
    )


def test_initialize_initializes_store_then_fits_full_snapshot(tmp_path) -> None:
    settings = make_settings(tmp_path)
    document = make_document(
        document_id="doc-0", file_name="doc.txt", source_path="doc.txt", text="hello"
    )
    chunk = make_chunk(chunk_id="doc-0:0", text="hello", start_char=0, end_char=5)
    snapshot = IndexSnapshot(
        documents=(document,),
        chunks=(chunk,),
        term_counts={"doc-0:0": {"hello": 1}},
    )
    store = FakeStore(snapshot)
    index = FakeIndex()
    service = SearchService(settings=settings, store=store, index=index)

    service.initialize()

    assert store.calls == ["initialize", "load"]
    assert len(index.fit_calls) == 1
    assert index.fit_calls[0][0] == snapshot.chunks
    assert index.fit_calls[0][1] == snapshot.term_counts


def test_ingest_recursively_reads_supported_files_and_ignores_hidden_and_foreign(
    tmp_path,
) -> None:
    settings = make_settings(tmp_path, chunk_size=1000, chunk_overlap=0)
    root = tmp_path / "corpus"
    a = write_text_file(root / "a.txt", "Alpha beta.")
    upper = write_text_file(root / "UPPER.TXT", "Uppercase extension.")
    write_bytes_file(
        root / "nested" / "b.md",
        b"\xef\xbb\xbfLine one\r\nLine two\r",
    )
    write_text_file(root / "nested" / "c.markdown", "Markdown body.")
    write_text_file(root / "ignored.pdf", "not a supported document")
    write_text_file(root / ".hidden.txt", "hidden file")
    write_text_file(root / ".hidden" / "inside.txt", "hidden directory")
    service, store, index = _service(settings)

    result = service.ingest(str(root))

    assert result == IngestResult(documents=4, chunks=4)
    documents = {
        document.source_path: document for document in store.snapshot.documents
    }
    assert set(documents) == {"a.txt", "UPPER.TXT", "nested/b.md", "nested/c.markdown"}
    assert documents["nested/b.md"].text == "Line one\nLine two\n"
    assert documents["nested/b.md"].file_name == "b.md"
    assert documents["a.txt"].document_id == document_id_for_path(a)
    assert documents["UPPER.TXT"].document_id == document_id_for_path(upper)
    assert documents["nested/c.markdown"].text == "Markdown body."
    assert len(store.upsert_calls) == 1
    assert store.calls.index("upsert") < store.calls.index("load")
    assert len(index.fit_calls) == 1
    assert {chunk.document_id for chunk in index.fit_calls[0][0]} == {
        document.document_id for document in store.snapshot.documents
    }


def test_ingest_skips_symlinked_files_and_directories(tmp_path) -> None:
    settings = make_settings(tmp_path, chunk_size=1000, chunk_overlap=0)
    root = tmp_path / "corpus"
    real = write_text_file(root / "real.txt", "real content")
    symlink = root / "link.txt"
    try:
        symlink.symlink_to(real)
        (root / "linkdir").symlink_to(root, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable on this platform")
    service, store, _ = _service(settings)

    result = service.ingest(str(root))

    assert result.documents == 1
    assert [document.source_path for document in store.snapshot.documents] == [
        "real.txt"
    ]


def test_ingest_same_file_replaces_document_and_rebuilds(tmp_path) -> None:
    settings = make_settings(tmp_path, chunk_size=1000, chunk_overlap=0)
    root = tmp_path / "corpus"
    path = write_text_file(root / "doc.txt", "old content")
    service, store, index = _service(settings)

    first = service.ingest(str(root))
    assert first == IngestResult(documents=1, chunks=1)

    write_text_file(path, "new content")
    second = service.ingest(str(root))

    assert second == IngestResult(documents=1, chunks=1)
    snapshot = store.snapshot
    assert len(snapshot.documents) == 1
    assert snapshot.documents[0].document_id == document_id_for_path(path)
    assert snapshot.documents[0].text == "new content"
    assert [chunk.text for chunk in snapshot.chunks] == ["new content"]
    assert len(index.fit_calls) == 2
    assert {chunk.text for chunk in index.fit_calls[-1][0]} == {"new content"}


def test_ingest_accepts_file_exactly_at_size_limit(tmp_path) -> None:
    settings = make_settings(
        tmp_path, max_file_bytes=5, chunk_size=1000, chunk_overlap=0
    )
    root = tmp_path / "corpus"
    write_text_file(root / "exact.txt", "hello")
    service, _, _ = _service(settings)

    assert service.ingest(str(root)) == IngestResult(documents=1, chunks=1)


def test_ingest_empty_or_unsupported_folder_is_success(tmp_path) -> None:
    settings = make_settings(tmp_path)
    root = tmp_path / "corpus"
    root.mkdir()
    write_text_file(root / "ignored.json", "{}")
    service, _, _ = _service(settings)

    assert service.ingest(str(root)) == IngestResult(documents=0, chunks=0)


@pytest.mark.parametrize(
    ("name", "content", "expected_code"),
    [
        ("empty.txt", b"", "file_empty"),
        ("space.txt", b"  \n\t", "file_empty"),
        ("decode.txt", b"\xff\xfe", "file_decode_error"),
        ("large.txt", b"x" * 20, "file_too_large"),
    ],
)
def test_ingest_fails_fast_without_writing_on_invalid_file(
    tmp_path, name: str, content: bytes, expected_code: str
) -> None:
    settings = make_settings(
        tmp_path, max_file_bytes=10, chunk_size=1000, chunk_overlap=0
    )
    root = tmp_path / "corpus"
    write_text_file(root / "a-valid.txt", "valid")
    write_bytes_file(root / name, content)
    service, store, index = _service(settings)

    with pytest.raises(DocSearchError) as exc_info:
        service.ingest(str(root))

    assert_docsearch_error(exc_info.value, expected_code, 422)
    assert exc_info.value.details.get("path") == name
    assert store.upsert_calls == []
    assert store.snapshot.documents == ()
    assert index.fit_calls == []
    if expected_code == "file_too_large":
        assert exc_info.value.details.get("max_bytes") == 10


def test_ingest_maps_unreadable_file_without_writing(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path)
    root = tmp_path / "corpus"
    path = write_text_file(root / "doc.txt", "content")
    service, store, index = _service(settings)
    deny_path_read(monkeypatch, path)

    with pytest.raises(DocSearchError) as exc_info:
        service.ingest(str(root))

    assert_docsearch_error(exc_info.value, "file_unreadable", 422)
    assert store.upsert_calls == []
    assert index.fit_calls == []


def test_ingest_maps_unreadable_directory_without_writing(
    tmp_path, monkeypatch
) -> None:
    settings = make_settings(tmp_path)
    root = tmp_path / "corpus"
    write_text_file(root / "doc.txt", "content")
    service, store, index = _service(settings)
    deny_directory_listing(monkeypatch, root)

    with pytest.raises(DocSearchError) as exc_info:
        service.ingest(str(root))

    assert_docsearch_error(exc_info.value, "ingest_path_not_readable", 403)
    assert store.upsert_calls == []
    assert index.fit_calls == []


def test_ingest_rebuild_includes_existing_snapshot_after_commit(tmp_path) -> None:
    settings = make_settings(tmp_path, chunk_size=1000, chunk_overlap=0)
    old_document = make_document(
        document_id="old-doc", file_name="old.txt", source_path="old.txt", text="old"
    )
    old_chunk = make_chunk(
        chunk_id="old-doc:0", document_id="old-doc", file_name="old.txt", text="old"
    )
    store = FakeStore(
        IndexSnapshot(
            documents=(old_document,),
            chunks=(old_chunk,),
            term_counts={"old-doc:0": {"old": 1}},
        )
    )
    index = FakeIndex()
    service = SearchService(settings=settings, store=store, index=index)
    root = tmp_path / "corpus"
    write_text_file(root / "new.txt", "new content")

    service.ingest(str(root))

    assert store.calls.index("upsert") < store.calls.index("load")
    assert len(index.fit_calls) == 1
    fitted_chunks = index.fit_calls[0][0]
    assert {chunk.document_id for chunk in fitted_chunks} == {
        "old-doc",
        document_id_for_path(root / "new.txt"),
    }
    assert len(store.snapshot.documents) == 2


@pytest.mark.parametrize(
    ("query", "k", "expected_code", "expected_status"),
    [
        # query is validated before k
        ("", 0, "empty_query", 400),
        ("alpha", 51, "invalid_k", 400),
    ],
)
def test_search_validates_query_then_k(
    tmp_path, query: str, k: int, expected_code: str, expected_status: int
) -> None:
    settings = make_settings(tmp_path)
    index = FakeIndex()
    service, _, _ = _service(settings, index=index)

    with pytest.raises(DocSearchError) as exc_info:
        service.search(query, k)

    assert_docsearch_error(exc_info.value, expected_code, expected_status)
    assert index.search_calls == []


def test_search_accepts_k_bounds_and_returns_index_hits(tmp_path) -> None:
    settings = make_settings(tmp_path)
    chunk = make_chunk(text="alpha", start_char=0, end_char=5)
    hit = make_search_hit(chunk)
    index = FakeIndex([hit])
    service, _, _ = _service(settings, index=index)

    assert service.search("alpha", k=1) == [hit]
    assert service.search("alpha", k=50) == [hit]
    assert index.search_calls == [("alpha", 1), ("alpha", 50)]


@pytest.mark.parametrize(
    ("question", "k", "expected_code"),
    [
        # question is validated before k
        ("!!!", 0, "empty_question"),
        ("alpha", 51, "invalid_k"),
    ],
)
def test_ask_validates_question_then_k(
    tmp_path, question: str, k: int, expected_code: str
) -> None:
    settings = make_settings(tmp_path, llm_enabled=True)
    llm = FakeLlm()
    service, _, _ = _service(settings, llm=llm)

    with pytest.raises(DocSearchError) as exc_info:
        service.ask(question, k)

    assert_docsearch_error(exc_info.value, expected_code, 400)
    assert llm.calls == []
