"""The sqlite-vec backend of `VectorStore`: the fallback where chromadb does not run.

One sqlite database per store path (``vectors.db``) with two tables per collection: ``vec_<name>`` holds the vectors,
``meta_<name>`` the documents and their metadata.
"""

import json
import logging
import re
import sqlite3
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import VectorBackend, VectorStoreError, chroma_holds
from . import embeddings as _embeddings
from .embeddings import EMBEDDING_DIM

logger = logging.getLogger(__name__)

#: What a collection name may hold: it becomes part of the table names, which SQL cannot take as parameters.
_COLLECTION_NAME = re.compile(r"[A-Za-z0-9_]+")
#: The most neighbours vec0 looks for; asked for more, it raises.
_MAX_RESULTS = 4096

#: The folders whose unread chroma store the log has named: once per process, not once per session's store.
_CHROMA_LEFT_UNREAD: set[Path] = set()


def _checked(collection: str) -> str:
    """``collection`` when it is safe to format into a table name; else VectorStoreError."""
    if not isinstance(collection, str) or not _COLLECTION_NAME.fullmatch(collection):
        raise VectorStoreError(f"sqlite-vec: collection name {collection!r} must be letters, digits and _ only")
    return collection


def _filter_sql(where: Dict[str, Any]) -> tuple[str, List[Any]]:
    """*where* as a condition on a ``meta_`` table's ``metadata`` column, and its parameters.

    ChromaDB's form for equality: ``{key: value}``, or ``{"$and": [...]}`` for several. Any other
    filter raises: left out, a search would answer with entries the caller excluded.
    """
    conditions = where["$and"] if list(where) == ["$and"] else [where]
    pairs = [pair for condition in conditions for pair in condition.items()]
    if not pairs or len(pairs) != len(conditions) or any(
            key.startswith("$") or '"' in key or not isinstance(value, (str, int, float)) for key, value in pairs):
        raise VectorStoreError(
            f"sqlite-vec: no such filter: {where!r} -- it takes {{key: value}} and {{'$and': [...]}} of those")
    return (" AND ".join("json_extract(metadata, ?) = ?" for _ in pairs),
            [param for key, value in pairs for param in (f'$."{key}"', value)])


class SqliteVecBackend(VectorBackend):
    """A sqlite-vec store at one path."""

    name = "sqlite-vec"

    def __init__(self, persist_path: Path) -> None:
        self.persist_path = persist_path
        if persist_path not in _CHROMA_LEFT_UNREAD and (persist_path / "chroma.sqlite3").is_file():
            _CHROMA_LEFT_UNREAD.add(persist_path)
            logger.warning("%s holds entries stored with chromadb; this process runs on sqlite-vec and does not "
                           "read them", persist_path)
        self._conn: Optional[sqlite3.Connection] = None

    def close(self) -> None:
        """Close the connection."""
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    # ===== Operations =====

    def add(
        self,
        collection: str,
        ids: List[str],
        documents: Optional[List[str]],
        embeddings: Optional[List[List[float]]],
        metadatas: Optional[List[Dict[str, Any]]]
    ) -> None:
        """Embed the documents that come without vectors, then upsert them in one transaction."""
        self._ensure_table(collection)
        conn = self._get_conn()
        if documents and not embeddings:
            # Before the first statement: it opens the transaction, and the model runs for seconds.
            embeddings = _embeddings.compute_embeddings(documents)
        columns = (ids, embeddings or [], documents or [None] * len(ids), metadatas or [None] * len(ids))
        if any(len(column) != len(ids) for column in columns):
            raise VectorStoreError("sqlite-vec: {} ids, but {} embeddings, {} documents and {} metadatas".format(
                *(len(column) for column in columns)))

        try:
            for item_id, vector, document, metadata in zip(*columns):
                # vec0 refuses INSERT OR REPLACE on an id it already holds: removed first, a re-add replaces.
                conn.execute(f"DELETE FROM vec_{collection} WHERE item_id = ?", (item_id,))
                conn.execute(
                    f"INSERT INTO vec_{collection}(item_id, embedding) VALUES (?, ?)",
                    (item_id, self._serialize_embedding(vector))
                )
                conn.execute(
                    f"INSERT OR REPLACE INTO meta_{collection}(item_id, document, metadata) VALUES (?, ?, ?)",
                    (item_id, document, json.dumps(metadata) if metadata else None)
                )

            conn.commit()
        except BaseException:
            # sqlite3 leaves the transaction open on an error: the next commit would save the items before this one.
            conn.rollback()
            raise

    def query(
        self,
        collection: str,
        query_text: Optional[str],
        query_embedding: Optional[List[float]],
        n_results: int,
        where: Optional[Dict[str, Any]],
        include: Optional[List[str]]
    ) -> Dict[str, Any]:
        """The nearest entries among those *where* matches; *include* is ChromaDB's alone."""
        self._ensure_table(collection)
        conn = self._get_conn()
        among, among_params = "", []
        if where:
            # In the search, not on its answer: k nearest entries that do not match would leave none that do.
            condition, among_params = _filter_sql(where)
            among = f"AND v.item_id IN (SELECT item_id FROM meta_{collection} WHERE {condition})"

        if query_embedding:
            emb = query_embedding
        elif query_text:
            emb = _embeddings.compute_embedding(query_text)
        else:
            raise VectorStoreError("Either query_text or query_embedding required")
        
        # vec0 takes the number of results as a condition on k, not as a LIMIT.
        rows = conn.execute(f'''
            SELECT v.item_id, v.distance, m.document, m.metadata
            FROM vec_{collection} v
            LEFT JOIN meta_{collection} m ON v.item_id = m.item_id
            WHERE v.embedding MATCH ?
              AND k = ?
              {among}
            ORDER BY v.distance
        ''', (self._serialize_embedding(emb), min(n_results, _MAX_RESULTS), *among_params)).fetchall()
        
        ids = []
        distances = []
        documents = []
        metadatas = []
        
        for row in rows:
            ids.append(row["item_id"])
            distances.append(row["distance"])
            documents.append(row["document"])
            meta_str = row["metadata"]
            metadatas.append(json.loads(meta_str) if meta_str else None)
        
        return {
            "ids": [ids],
            "distances": [distances],
            "documents": [documents],
            "metadatas": [metadatas],
        }

    def delete(
        self,
        collection: str,
        ids: Optional[List[str]],
        where: Optional[Dict[str, Any]]
    ) -> None:
        """Remove *ids*, or what *where* matches, or with both the ids it matches."""
        self._ensure_table(collection)
        conn = self._get_conn()
        if where:
            condition, params = _filter_sql(where)
            matching = {row[0] for row in conn.execute(
                f"SELECT item_id FROM meta_{collection} WHERE {condition}", params)}
            ids = list(matching & set(ids) if ids else matching)
        if not ids:
            return

        # One statement per id: ``IN (?,?,...)`` raises past SQLite's limit of variables (999 on older builds).
        params = [(item_id,) for item_id in ids]
        try:
            conn.executemany(f"DELETE FROM vec_{collection} WHERE item_id = ?", params)
            conn.executemany(f"DELETE FROM meta_{collection} WHERE item_id = ?", params)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    def get_or_create_collection(self, name: str) -> Any:
        """Initialize the collection's tables; there is no handle to return."""
        self._ensure_table(name)
        return None

    def list_ids(self, collection: str) -> List[str]:
        """All ids of the collection, from ``meta_<collection>``."""
        self._ensure_table(collection)
        rows = self._get_conn().execute(
            f"SELECT item_id FROM meta_{collection}"
        ).fetchall()
        return [r[0] for r in rows]

    def list_entries(self, collection: str) -> List[Dict[str, Any]]:
        """All ids with the metadata kept as JSON in ``meta_<collection>``."""
        self._ensure_table(collection)
        rows = self._get_conn().execute(
            f"SELECT item_id, metadata FROM meta_{collection}"
        ).fetchall()
        return [
            {"id": r[0], "metadata": json.loads(r[1]) if r[1] else {}}
            for r in rows
        ]

    def count(self, collection: str) -> int:
        """The number of documents in a collection."""
        self._ensure_table(collection)
        cursor = self._get_conn().execute(
            f"SELECT COUNT(*) FROM vec_{collection}"
        )
        return cursor.fetchone()[0]

    def delete_collection(self, name: str) -> None:
        """Delete an entire collection: its vectors and its metadata, which list_ids reads. One that chromadb stored in
        this folder is out of reach here: that raises, after this backend's own is gone."""
        _checked(name)
        conn = self._get_conn()
        conn.execute(f"DROP TABLE IF EXISTS vec_{name}")
        conn.execute(f"DROP TABLE IF EXISTS meta_{name}")
        conn.commit()
        logger.info(f"Deleted sqlite-vec tables: vec_{name}, meta_{name}")
        if chroma_holds(self.persist_path, name):
            raise VectorStoreError(f"{self.persist_path / 'chroma.sqlite3'} still has the entries stored with chromadb, "
                                   "which does not run here")

    def reset(self) -> None:
        """Reset/clear all data (for testing)."""
        conn = self._get_conn()
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND (name LIKE 'vec_%' OR name LIKE 'meta_%')"
        ).fetchall()
        for (table_name,) in tables:  # names from the file itself, quoted as identifiers all the same
            conn.execute('DROP TABLE IF EXISTS "{}"'.format(table_name.replace('"', '""')))
        conn.commit()
        logger.info("sqlite-vec reset complete")

    # ===== Internals =====

    def _get_conn(self) -> sqlite3.Connection:
        """The connection, opened at its first use with the sqlite-vec extension loaded."""
        if self._conn is None:
            import sqlite_vec
            
            db_path = self.persist_path / "vectors.db"
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            
            self._conn.enable_load_extension(True)
            sqlite_vec.load(self._conn)
            self._conn.enable_load_extension(False)
            
            logger.info(f"sqlite-vec connection initialized at {db_path}")
        
        return self._conn
    
    def _serialize_embedding(self, embedding: List[float]) -> bytes:
        """The vector as vec0 stores it: 32-bit floats, one after the other."""
        return struct.pack(f'{len(embedding)}f', *embedding)
    
    def _ensure_table(self, collection: str) -> None:
        """Create the collection's tables where they are missing. Every method that formats ``collection`` into a
        statement comes here first: this checks the name."""
        _checked(collection)
        conn = self._get_conn()
        
        # cosine, as in the ChromaDB backend: with vec0's own L2 the distances are on another scale, and a caller that
        # turns them into a similarity with a threshold finds nothing.
        conn.execute(f'''
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_{collection} USING vec0(
                item_id TEXT PRIMARY KEY,
                embedding FLOAT[{EMBEDDING_DIM}] distance_metric=cosine
            )
        ''')
        
        conn.execute(f'''
            CREATE TABLE IF NOT EXISTS meta_{collection} (
                item_id TEXT PRIMARY KEY,
                document TEXT,
                metadata TEXT
            )
        ''')
        conn.commit()
