"""
Single process-wide cached index loader.

Why this exists: agent.py and failure_inject.py each used to maintain
their own separate `_index` global + lazy build_index() call. Since
build_index() deletes and recreates the Chroma collection on every call
(see ingest.py -- needed to fix duplicate-chunk-on-repeated-ingestion),
having two independent callers meant whichever module lazy-loaded SECOND
would delete the collection the FIRST module was already holding a live
reference to -- breaking any further queries through the first module's
index object with `chromadb.errors.NotFoundError: Collection [...] does
not exist`.

Fix: exactly one place calls build_index(), exactly once per process.
Every other module imports get_index() from here instead of maintaining
its own global.
"""

from src.ingest import build_index

_index = None


def get_index():
    global _index
    if _index is None:
        _index = build_index()
    return _index