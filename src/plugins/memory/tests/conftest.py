"""Every server a test makes lets go of its vector store when the test ends.

A server holds a chroma client on its store until the framework stops it
(stop_plugin). Tests make servers and drop them, so each one kept the store's
files and its runtime's threads open -- a few hundred per run of this folder,
until a later test in the same process failed with "Too many open files".
"""
from __future__ import annotations

import pytest

from plugins.memory.server import MemoryServer


@pytest.fixture(autouse=True)
def servers_let_go(monkeypatch):
    made = []
    init = MemoryServer.__init__

    def recording(self, *args, **kwargs):
        init(self, *args, **kwargs)
        made.append(self.vector_store)   # the store it built: a test may swap in a stand-in

    monkeypatch.setattr(MemoryServer, "__init__", recording)
    yield
    for store in made:
        store.close()
