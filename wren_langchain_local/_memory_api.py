"""Direct Python subscope for memory operations.

Exposed as ``toolkit.memory``. Operations raise ``MemoryNotEnabledError``
when memory is disabled — distinct error model from LLM tools, which
silently filter out memory tools when disabled.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from wren_langchain_local.exceptions import MemoryNotEnabledError

if TYPE_CHECKING:
    from wren.memory.store import MemoryStore

    from wren_langchain_local._toolkit import WrenToolkit


class _MemoryAPI:
    """Thin wrapper around ``wren.memory.MemoryStore`` bound to a toolkit."""

    def __init__(self, toolkit: WrenToolkit):
        self._toolkit = toolkit

    def fetch(
        self,
        question: str,
        *,
        limit: int = 5,
        item_type: str | None = None,
        model: str | None = None,
        threshold: int | None = None,
    ) -> dict[str, Any]:
        """Return schema/business context relevant to *question*.

        For small schemas (below threshold) the full plain-text description is
        returned directly.  For large schemas the method uses a three-phase
        retrieval strategy:

        1. **Match models** — embedding search for the most relevant tables.
        2. **Expand via relationships** — walk the manifest's relationship
           graph to pull in any table that is directly joined to a matched
           table (e.g. dimension tables that embedding alone would miss).
        3. **Fetch complete columns** — for every matched table, retrieve
           *all* column records from the index so the LLM sees the full
           table structure, not isolated fragments.

        The *limit* parameter controls the maximum number of **tables**
        (not individual records) returned.
        """
        store = self._store()
        manifest = self._toolkit._mdl_source.load_manifest()

        # --- Small schema: full injection (unchanged) ---
        from wren.memory.schema_indexer import SCHEMA_DESCRIBE_THRESHOLD, describe_schema
        text = describe_schema(manifest)
        effective_threshold = threshold if threshold is not None else SCHEMA_DESCRIBE_THRESHOLD
        if len(text) <= effective_threshold:
            return {"strategy": "full", "schema": text}

        # --- Large schema: model-expand-fetch strategy ---
        from wren.memory.schema_indexer import manifest_hash
        mdl_hash = manifest_hash(manifest)

        # If caller specifies a single model, skip search — just fetch that model.
        if model is not None:
            matched_models = {model}
        else:
            # Phase 1: embedding search for relevant models
            model_results = store._search_schema(
                question, limit=limit, item_type="model", mdl_hash=mdl_hash,
            )
            matched_models = {r["model_name"] for r in model_results if r.get("model_name")}

        if not matched_models:
            return {"strategy": "search", "models": {}, "relationships": []}

        # Phase 2: expand via relationships from manifest
        #
        # Only follow relationships where a *matched* table is on one side,
        # and add the *other* side.  This prevents a high-degree dimension
        # table (e.g. 行政区划代码表 linked to every fact table) from pulling
        # in the entire schema when it happens to be matched by embedding.
        #
        # The total number of tables (matched + expanded) is capped at
        # ``limit`` to keep context size predictable.
        all_rels = manifest.get("relationships", [])
        related_models: set[str] = set()
        matched_rels: list[dict] = []
        for rel in all_rels:
            models_pair = rel.get("models", [])
            if len(models_pair) < 2:
                continue
            left, right = models_pair[0], models_pair[1]
            if left in matched_models and right in matched_models:
                # Both sides already matched — just record the relationship
                matched_rels.append(rel)
            elif left in matched_models:
                matched_rels.append(rel)
                related_models.add(right)
            elif right in matched_models:
                matched_rels.append(rel)
                related_models.add(left)

        # Cap expanded tables so total does not exceed limit
        budget = max(0, limit - len(matched_models))
        if len(related_models) > budget:
            related_models = set(list(related_models)[:budget])
            # Re-filter relationships to only include tables we kept
            kept = matched_models | related_models
            matched_rels = [
                r for r in matched_rels
                if r["models"][0] in kept and r["models"][1] in kept
            ]

        all_models = matched_models | related_models
        # If item_type filter was set to something other than "model",
        # respect it by not expanding (caller wants specific items).
        if item_type is not None and item_type != "model":
            results = store._search_schema(
                question, limit=limit * 3, item_type=item_type,
                model_name=model, mdl_hash=mdl_hash,
            )
            return {"strategy": "search", "results": results}

        # Phase 3: for each model, fetch all its columns from the index
        models_data: dict[str, dict] = {}
        for model_name in all_models:
            col_results = store._search_schema(
                question, limit=200, item_type="column",
                model_name=model_name, mdl_hash=mdl_hash,
            )
            # Also grab the model-level record for the description
            model_record = store._search_schema(
                question, limit=1, item_type="model",
                model_name=model_name, mdl_hash=mdl_hash,
            )
            models_data[model_name] = {
                "model": model_record[0] if model_record else {},
                "columns": col_results,
                "from_relationship": model_name not in matched_models,
            }

        return {
            "strategy": "search_expanded",
            "models": models_data,
            "relationships": matched_rels,
        }

    def recall(
        self,
        question: str,
        *,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Return up to *limit* past NL→SQL pairs similar to *question*."""
        store = self._store()
        return store.recall_queries(query=question, limit=limit)

    def store(
        self,
        nl: str,
        sql: str,
        *,
        tags: list[str] | None = None,
    ) -> None:
        """Persist a confirmed NL→SQL pair for future recall.

        Tags are joined with commas before storage; Core's MemoryStore stores
        them as an opaque string. Tags must therefore not contain commas
        themselves — a tag like ``"revenue, Q1"`` would be silently split into
        two tags on any future consumer that splits on the separator. We
        reject such inputs early with ``ValueError`` rather than corrupt
        the round-trip.
        Empty/None tags map to no tag.
        """
        if tags:
            for tag in tags:
                if "," in tag:
                    raise ValueError(
                        f"tag {tag!r} contains a comma; commas are reserved as the "
                        "separator for the underlying storage format. "
                        "Replace commas with dashes or spaces."
                    )
        store = self._store()
        tag_str = ",".join(tags) if tags else None
        store.store_query(nl_query=nl, sql_query=sql, tags=tag_str)

    def _store(self) -> MemoryStore:
        if not self._toolkit._memory.enabled:
            raise MemoryNotEnabledError(
                "memory is not enabled for this toolkit. "
                "Run `wren memory index` in your project to enable it."
            )
        if self._toolkit._memory_store_cache is None:
            self._toolkit._memory_store_cache = self._toolkit._memory.open()
        return self._toolkit._memory_store_cache
