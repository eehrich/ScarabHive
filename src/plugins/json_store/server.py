"""JSON Store Plugin - validated JSON working documents for LLM agents.

Agents that assemble large JSON documents across multiple steps (merge
sub-agent results, update single fields) fail when they re-type the JSON
through their own token stream: values get shortened, ``\n`` escapes turn
into raw newlines, commas vanish. This plugin moves those operations into
code: the document lives as a **Python data structure** (not text), every
input is parsed (= validated) on the way in, and every read serialises a
guaranteed-valid canonical JSON on the way out.

Exposed as ONE tool (``{{name}}_manage_json``) dispatched via ``operation``
(same pattern as sub_agent_manager) to keep the agent's tool list small:
  - write        create/replace a document
  - read         whole document or a sub-path, canonical JSON
  - merge        deep-merge an object into the document (code, not LLM)
  - set_value    set one value at a path (``a.b[2].c``)
  - delete_keys  delete paths from the document
  - delete_doc   drop a whole document
  - list         what documents exist
  - outline      structure overview without values (token-cheap inspection)

Input tolerance: ``data`` (structured object, preferred) or ``json_text``
(string). ``json_text`` is fence-stripped (``agent_system.utils.json_utils.
strip_markdown_fences``) and, when strict parsing fails, repaired via
``repair_json`` (json-repair library: raw newlines in strings, missing
commas, truncation, ...). Unrecoverable input is rejected with a precise
error so the agent can fix its call. Repairs are reported in the result.

Documents are scoped per agent session by default (``session_scoped:
false`` shares them process-wide; calls without a session id share the
"global" namespace). They live in memory AND — like the todo/memory
plugins — are persisted per namespace to disk
(``data/json_store/<server>/<namespace>/<doc>.json``, incl. the owning
session), so a CLI abort + continue or a server restart does not lose
the working documents. Idle namespaces are evicted from MEMORY after
``namespace_ttl_hours`` (reloaded from disk on next access); files are
removed only by ``file_retention_hours``. Undo history stays volatile."""

from __future__ import annotations

from .ops import JsonOps


class JsonStoreServer(JsonOps):
    """In-memory, validated JSON document store.

    Layers, each on the one before: base.py (configuration, namespaces, files), values.py (JSON
    values and paths), documents.py (buckets, owners, undo, commit), ops.py (the manage_json tool).
    """
