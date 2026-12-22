"""Concurrent ingest must not publish a stale index."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from docsearch_lite.adapters.sqlite import SQLiteIndexStore
from docsearch_lite.config import Settings
from docsearch_lite.models import IndexSnapshot
from docsearch_lite.service import SearchService
from docsearch_lite.tfidf import Tfidf


class _DelayedSnapshotStore(SQLiteIndexStore):
    """Store whose next snapshot read resolves late, widening the race window."""

    def __init__(self, db_path: str | Path) -> None:
        super().__init__(db_path)
        self._delay = 0.0
        self._guard = threading.Lock()

    def delay_next_read(self, seconds: float) -> None:
        """Make the next ``load_snapshot`` pause after reading the rows."""
        with self._guard:
            self._delay = seconds

    def load_snapshot(self) -> IndexSnapshot:
        with self._guard:
            delay, self._delay = self._delay, 0.0
        snapshot = super().load_snapshot()
        if delay:
            time.sleep(delay)
        return snapshot


def test_concurrent_ingests_leave_the_index_in_sync(tmp_path: Path) -> None:
    settings = Settings(db_path=tmp_path / "index.sqlite")
    store = _DelayedSnapshotStore(settings.db_path)
    service = SearchService(settings=settings, store=store, index=Tfidf())
    service.initialize()

    folders: list[Path] = []
    for name in ("alpha", "beta"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / f"{name}.txt").write_text(
            f"{name} is the only word in this note.\n", encoding="utf-8"
        )
        folders.append(folder)

    # The first ingest reads a snapshot that does not contain the second
    # document yet, and finishes last.
    store.delay_next_read(0.15)
    barrier = threading.Barrier(2)

    def ingest(folder: Path) -> None:
        barrier.wait()
        service.ingest(str(folder))

    threads = [threading.Thread(target=ingest, args=(folder,)) for folder in folders]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert service.health().documents == 2
    assert service.search("alpha")[0].file_name == "alpha.txt"
    assert service.search("beta")[0].file_name == "beta.txt"
