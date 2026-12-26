"""The three searches: glob and grep through ``textsearch``, and the semantic search over the index."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent_system.utils.params import as_bool
from agent_system.utils.vector_store import (
    VectorStoreError,
)

from . import index_pass, textsearch
from .index_driver import IndexDriver
from .search_globs import path_matches, relativize_pattern

logger = logging.getLogger(__name__)


class SearchQueries(IndexDriver):
    """The three searches: glob and grep through ``textsearch``, and the semantic search over the index."""

    async def search_files(self, pattern: str, max_results: int = 50,
                           include_ignored: bool = False,
                           roots: Optional[List[Path]] = None) -> Dict[str, Any]:
        """
        Find files by glob pattern — without touching the index.

        The index is NOT consulted here, and that is the fix: this call used to
        await a full index build, and measured on this repository with the
        coder configuration it had not returned after 150 seconds. The same
        glob answers in 1.6 seconds when nobody indexes first -- and in a
        fifth of a second through ripgrep (see textsearch). What the index
        still serves is semantic search, which needs a corpus.

        Args:
            pattern: Glob pattern (e.g., '*.py', '**/*.test.ts', 'src/**/*.py').
                    Patterns may include path components and are matched
                    relative to each allowed directory.
            max_results: Maximum number of files to return
            include_ignored: Also search what .gitignore and the configured
                    exclude patterns hide. Slower, and the honest answer to
                    "are you sure it is not there?"
            roots: Where to look; None: every allowed directory (a call held
                    to one folder passes it).

        Returns:
            Dict with status, files, total_found, truncated, skipped
        """
        try:
            logger.debug("FILE_OPS: search_files pattern=%r max_results=%s",
                         pattern, max_results)
            # A worker thread, not the event loop: the walk is blocking disk
            # I/O, and with include_ignored it runs for seconds — every other
            # tool call of this server would wait that long.
            return await asyncio.to_thread(
                self._with_ripgrep, textsearch.find_files,
                roots or self.allowed_dirs, pattern,
                max_results=max_results,
                include_ignored=include_ignored,
                **self._search_backend_options(),
            )

        except Exception as e:
            logger.error(f"File search error: {e}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    async def grep_search(
        self,
        query: str,
        is_regex: bool = False,
        include_pattern: Optional[str] = None,
        case_sensitive: bool = False,
        max_results: int = 100,
        context_lines: int = 2,
        include_ignored: bool = False,
        roots: Optional[List[Path]] = None,
    ) -> Dict[str, Any]:
        """
        Search file contents — without touching the index.

        Index-free for the same reason as :meth:`search_files`: the wait for a
        fresh index was the cost, not the search. ripgrep reads the files when
        one is found, the pruning walk when not (see textsearch).

        Args:
            query: Search query (literal or regex)
            is_regex: Treat query as regex pattern
            include_pattern: Only search files matching glob
            case_sensitive: Case-sensitive search
            max_results: Maximum matches to return
            context_lines: Lines of context before/after
            include_ignored: Also search ignored and excluded files
            roots: Where to look; None: every allowed directory

        Returns:
            Dict with status, matches, total_matches, total_files, truncated,
            skipped
        """
        try:
            return await asyncio.to_thread(   # see search_files: not on the loop
                self._with_ripgrep, textsearch.grep,
                roots or self.allowed_dirs, query,
                is_regex=is_regex,
                case_sensitive=case_sensitive,
                include_pattern=include_pattern,
                context_lines=context_lines,
                max_results=max_results,
                include_ignored=include_ignored,
                max_filesize_bytes=self._max_search_filesize_bytes(),
                **self._search_backend_options(),
            )

        except Exception as e:
            logger.error(f"Grep search error: {e}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    async def semantic_search(
        self,
        query: str,
        max_results: int = 10,
        filter_pattern: Optional[str] = None,
        roots: Optional[List[Path]] = None,
    ) -> Dict[str, Any]:
        """
        Semantic/AI-powered search using ChromaDB embeddings.

        Finds files by meaning rather than exact keyword match.
        Example: "authentication logic" will find login/verify functions.

        Args:
            query: Natural language search query
            max_results: Maximum number of results to return
            filter_pattern: Optional glob for the files of the results, read as
                    grep_search reads its include_pattern ('*.py', 'src/**/*.py')
            roots: Only hits inside these folders (a call held to one folder);
                    None: the whole index. Narrows like the filter, fetched deeper.

        Returns:
            Dict with status, results (list of matches with similarity scores)
        """
        try:
            answer = await self._semantic_precheck(query, max_results, filter_pattern, roots)
            if answer is not None:
                return answer

            # Waited for, but only as long as index_wait_seconds and only when
            # the disk changed: asking costs 0.3 s, a pass with a few changed
            # files about 4 s (coder tree, 12.11.2026). What is not caught up
            # by then is said in the answer (index_fresh / index_update).
            stale = await self.freshen()
            if self._vector_store is None:
                # stop() ran while the search waited: there is nothing left to ask.
                return {
                    "status": "error",
                    "error": "Semantic search not available (the search engine was stopped)",
                    "error_type": "VectorStoreNotInitialized",
                }

            # A filter selects from what came back, it does not narrow the
            # search -- so asking for the 2 best and then keeping only the .py
            # among them returns nothing whenever the 2 best are YAML. Seen
            # live on 18.09.2026: max_results 2 plus "*.py" answered count 0,
            # and the agent read that as "this code does not exist". Fetching
            # deeper when a filter is set costs one query and makes the
            # parameter mean what it looks like it means.
            # Held to a folder (roots), the same: the nearest of the whole tree
            # lie elsewhere as a rule.
            deeper = min(max_results * 10, 200)
            fetch = deeper if filter_pattern or roots else max_results
            looked: Dict[str, Tuple[bool, bool]] = {}
            while True:
                results = await self._query_index(query, fetch)
                if not results["ids"] or len(results["ids"]) == 0:
                    return self._mark_partial({
                        "status": "success",
                        "query": query,
                        "results": [],
                        "count": 0,
                        "message": "No files found"
                    }, stale)
                matches, gone, looked_at = await asyncio.to_thread(
                    self._semantic_hits, results, filter_pattern, roots, looked)
                if len(matches) >= max_results or looked_at < fetch or fetch >= deeper:
                    break
                fetch = deeper       # some of the nearest are gone, or lie where this instance may not look
            # Sort by similarity score (highest first), then cut to what was
            # asked for -- the deeper fetch above is for the filter, not for
            # the caller.
            matches.sort(key=lambda x: x["similarity_score"], reverse=True)
            matches = matches[:max_results]

            if not matches:
                return self._mark_partial(
                    self._nothing_matched(query, looked_at, filter_pattern, roots, gone), stale)

            return self._mark_partial({
                "status": "success",
                "query": query,
                "results": matches,
                "count": len(matches),
                "max_results": max_results
            }, stale)

        except VectorStoreError as e:
            logger.error(f"VectorStore semantic search error: {e}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "error_type": "VectorStoreError"
            }
        except Exception as e:
            logger.error(f"Semantic search error: {e}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    async def _semantic_precheck(self, query: str, max_results: int, filter_pattern: Optional[str],
                                 roots: Optional[List[Path]]) -> Optional[Dict[str, Any]]:
        """The answer given before any query: switched off, asked through the builder in this process, no
        store, or an index not ready yet. None: query the index."""
        # Disabled means disabled, said out loud. Carrying on used to walk
        # every allowed root, open a vector store, and query an empty
        # collection — the answer was "No files found", which reads as a
        # verdict about the code rather than about the config. The file_ops
        # server switches semantic search off unless it is configured, so
        # this is the path every default instance takes.
        if not as_bool(self.config.get("enable_semantic_search", True)):
            return {
                "status": "error",
                "error": ("Semantic search is disabled for this instance "
                          "(search.enable_semantic_search). Use grep_search "
                          "or search_files instead."),
                "error_type": "SemanticSearchDisabled",
            }

        owner = self._owner()
        if owner is not None:
            # A reader runs no pass, so on its own it answered from an
            # index it could not know to be stale. Its builder in this
            # process can: the coder's sub-agents search through a reader.
            # Asked for what lies in the reader's own folders, where the
            # builder's are others: the rest is not the reader's to see.
            if not roots and set(map(Path, self.allowed_dirs)) != set(map(Path, owner.allowed_dirs)):
                roots = self.allowed_dirs
            return await owner.semantic_search(query, max_results, filter_pattern, roots=roots)

        await self._opened()

        # Semantic search is the ONLY consumer of the index since glob and
        # grep stopped waiting for it, so this is where `enable_indexing`
        # and `index_on_startup` still take effect — without this call the
        # background indexer would never start at all and the two config
        # keys would be promises that do nothing.
        self._ensure_indexing_started()

        if not self._vector_store:
            return {
                "status": "error",
                "error": "Semantic search not available (VectorStore not initialized)",
                "error_type": "VectorStoreNotInitialized"
            }

        # An index that is not finished yet is a state, not an answer.
        # Waiting for the first build here is what made this tool unusable
        # on a code tree, and returning "no matches" would read as a
        # verdict about the code.
        #
        # NOT `count() > 0`: the first batch of a full build lands after
        # ~30 s, so from then on the store is non-empty while 96 % of the
        # tree is still missing, and every search in those minutes answered
        # confidently out of whatever happened to be walked first. An
        # instance that builds knows better: its bookkeeping names exactly
        # the files whose documents are stored. It answers from those as
        # soon as there are any, and says that the rest is still missing
        # (`index_complete`) -- refusing until the end was the other half
        # of the failure: on the coder tree the end never came. One that
        # only reads has nothing but the count.
        builds = as_bool(self.config.get("enable_indexing", True))
        if builds:
            ready = self._index_built or bool(self.file_mtimes)
        else:
            # count() takes the store's lock, which the indexing thread
            # holds for a whole 2000-document batch -- on the event loop
            # that would stall every other request of this process.
            ready = bool(await asyncio.to_thread(
                self._vector_store.count, self._collection_name))
        if not ready:
            if builds and self._index_error:
                # "Try again in a minute" is a promise only a build that
                # is still on its way keeps.
                detail = (f"Building the semantic index failed: {self._index_error}. "
                          "It is retried every minute, but it will not finish "
                          "while that cause stays. Use grep_search.")
            elif builds and as_bool(self.config.get("index_on_startup", True)):
                detail = (f"The semantic index is being built in the background"
                          f"{self._progress_text()}. "
                          "Use grep_search now and try again in a minute.")
            elif builds:
                # index_on_startup: false means nothing ever starts it.
                # Promising a build that no one will run is worse than
                # naming the setting that switched it off.
                detail = ("No index is being built for this instance "
                          "(search.index_on_startup is false), so semantic "
                          "search stays empty. Use grep_search.")
            else:
                # A reader, not a builder. Saying "it is being built" here
                # would be a promise nothing in this instance keeps: the
                # collection belongs to whichever instance has
                # enable_indexing, and it fills once THAT one is asked.
                detail = (f"This instance only reads the shared index "
                          f"'{self._collection_name}', which another instance "
                          f"builds, and it is still empty. Use grep_search.")
            return {"status": "error", "error": detail,
                    "error_type": "IndexNotReady"}
        return None

    async def _query_index(self, query: str, fetch: int) -> Dict[str, Any]:
        """The *fetch* nearest documents to *query*, the collection reopened once if the handle went stale."""
        # The SAME embedding path the index was built with. Letting the
        # store embed the query would compare vectors from two models --
        # the results still look plausible, they are just reordered.
        store = self._vector_store
        assert store is not None, "semantic_search answers when there is no store"

        def run_query():
            return store.query(
                collection=self._collection_name,
                query_embedding=index_pass.compute_embeddings([query])[0],
                n_results=fetch,
                include=["documents", "metadatas", "distances"],
            )

        try:
            results = await asyncio.to_thread(run_query)
        except Exception as e:
            # A second instance reading the same collection holds its own
            # cached handle to it. When the instance that OWNS the index
            # runs a full rebuild, it drops the collection and creates a
            # new one -- and the reader's handle then points at something
            # that no longer exists. Fetching it again is the whole repair,
            # and it only happens on the pass that rebuilt from scratch.
            logger.info(f"FILE_OPS: query failed ({e}) — reopening "
                        f"'{self._collection_name}' and trying once more")
            await asyncio.to_thread(store.refresh_collection,
                                    self._collection_name)
            results = await asyncio.to_thread(run_query)
        return results

    def _semantic_hits(self, results: Dict[str, Any], filter_pattern: Optional[str],
                       held: Optional[List[Path]], looked: Dict[str, Tuple[bool, bool]],
                       ) -> Tuple[List[Dict[str, Any]], int, int]:
        """The hits the filter and the folders -- *held*, else all this instance may read -- let through, each at
        the first of its places that still exists, with the files of the same content; how many were in files
        that are gone; and how many documents were looked at. Blocking: it asks the disk about every place, once --
        *looked* keeps the answers for the next call of the same search."""
        roots = textsearch.deduplicate_roots(held or self.allowed_dirs)
        patterns = [(root, relativize_pattern(filter_pattern, root)) for root in roots] if filter_pattern else []

        def look(path: str) -> Tuple[bool, bool]:
            """Whether an answer may name *path*, and whether it is a file."""
            if path not in looked:
                may = self._may_name(path, roots)
                looked[path] = (may, may and Path(path).is_file())
            return looked[path]

        def wanted(path: str) -> bool:
            file = Path(path)
            return not filter_pattern or any(
                path_matches(file.relative_to(root).as_posix(), file.name, pattern)
                for root, pattern in patterns if file.is_relative_to(root))

        # Format results - VectorStore returns list-of-lists for batch query interface
        # Extract first batch since we only query once
        raw_ids = results.get("ids", [])
        raw_metadatas = results.get("metadatas", [])
        raw_distances = results.get("distances", [])

        # Handle nested format: [[id1, id2], ...] -> [id1, id2]
        ids = raw_ids[0] if raw_ids and isinstance(raw_ids[0], list) else raw_ids
        metadatas = raw_metadatas[0] if raw_metadatas and isinstance(raw_metadatas[0], list) else raw_metadatas
        distances = raw_distances[0] if raw_distances and isinstance(raw_distances[0], list) else raw_distances

        matches = []
        # Files with the same content as a hit: they have no documents of
        # their own (see _run_index_pass), so a hit names them.
        twins: Dict[str, List[str]] = {}
        aliases, hashes = set(self.file_aliases), dict(self.file_hashes)   # a pass changes both meanwhile
        if aliases:
            by_digest: Dict[str, List[str]] = {}
            for alias in aliases:
                by_digest.setdefault(hashes.get(alias, ""), []).append(str(alias))
            for original, digest in hashes.items():
                if original not in aliases and digest in by_digest:
                    twins[str(original)] = sorted(by_digest[digest])

        gone = 0
        for i in range(len(ids)):
            metadata = (metadatas[i] if i < len(metadatas) else None) or {}
            # The id carries the line ("path#42"); the path itself comes
            # from the metadata, so a filter still matches on the file.
            file_path = metadata.get("file_path") or str(ids[i]).rsplit("#", 1)[0]
            distance = distances[i] if i < len(distances) else 0.0
            # The hit is reported at the first of its places that the
            # filter wants and that still exists: a document can outlive
            # its file by one pass, and a filter may name a copy.
            places = [candidate for candidate in [file_path, *twins.get(file_path, [])] if look(candidate)[0]]
            place = next((candidate for candidate in places if look(candidate)[1] and wanted(candidate)), None)
            if place is None:
                gone += bool(places) and not any(look(candidate)[1] for candidate in places)
                continue
            others = [candidate for candidate in places if candidate != place]

            # Calculate similarity score from distance
            # ChromaDB uses squared L2 distance (0 = identical, larger = less similar)
            # Convert to similarity score: 1 / (1 + distance)
            # This gives range [0, 1] where 1 is perfect match, approaching 0 for very different
            similarity = 1.0 / (1.0 + distance)

            matches.append({
                "file_path": place,
                "filename": Path(place).name,
                # What makes a hit actionable: the line to read and the
                # name of what sits there. Without them the caller gets a
                # file and has to read all of it to find out why it won.
                "line": int(metadata.get("line", 1) or 1),
                "symbol": metadata.get("symbol", ""),
                "similarity_score": round(similarity, 4),
                "distance": round(distance, 4),  # Include raw distance for debugging
                "size_bytes": int(metadata.get("size_bytes", 0)),
                "extension": Path(place).suffix,
                **({"same_content": others[:3], "same_content_count": len(others)}
                   if others else {}),
            })
        return matches, gone, len(ids)

    @staticmethod
    def _nothing_matched(query: str, looked_at: int, filter_pattern: Optional[str], held: Optional[List[Path]],
                         gone: int) -> Dict[str, Any]:
        """The answer when the nearest documents lie outside the filter or the folders."""
        # "Nothing matched the filter" is a different answer from
        # "nothing is close to your question", and an agent that is
        # told the first will not conclude the second.
        gone_note = (f" {gone} of them are in files that are gone; the index "
                     "drops them on its next pass." if gone else "")
        wanted = " and ".join(
            ([f"whose path or name matches '{filter_pattern}'"] if filter_pattern else [])
            + ([f"inside {', '.join(map(str, held))}"] if held else [])
            or ["in a file this tool may read"])
        advice = (" Try the same query without the filter." if filter_pattern
                  else " Use grep_search for this folder." if held else " Use grep_search.")
        return {
            "status": "success",
            "query": query,
            "results": [],
            "count": 0,
            "message": f"The {looked_at} nearest symbols contain none {wanted}.{gone_note}{advice}",
        }
