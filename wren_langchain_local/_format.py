"""Content formatters per tool. Used by tool wrappers to produce the
LLM-facing ``content`` field of the envelope."""

from __future__ import annotations

import json
from typing import Any

import pyarrow as pa

CONTENT_CAP_BYTES = 16 * 1024


def format_query_content(
    table: pa.Table, total_rows: int | None = None
) -> tuple[str, list[str]]:
    """Render query rows as JSON, truncating to fit ``CONTENT_CAP_BYTES``.

    Returns ``(content, warnings)``. The content is a JSON array of row dicts
    plus an optional ``(showing N of M rows)`` footer when truncated.
    """
    rows = table.to_pylist()
    full = json.dumps(rows, default=str, ensure_ascii=False)
    encoded = full.encode("utf-8")
    if len(encoded) <= CONTENT_CAP_BYTES:
        return full, []

    # Binary search-ish for largest prefix that fits.
    keep = len(rows)
    while keep > 0:
        partial = json.dumps(rows[:keep], default=str)
        if len(partial.encode("utf-8")) + 64 <= CONTENT_CAP_BYTES:
            break
        keep -= max(1, keep // 4)

    total = total_rows if total_rows is not None else len(rows)

    # Edge case: even the first row alone exceeds the content cap. Returning
    # `[]` with "showing 0 of N rows" would be misleading — the LLM would
    # think the query returned nothing. Surface a clear error message
    # instead, with concrete guidance on how to recover.
    if keep == 0:
        msg = (
            f"(0 of {total} rows shown — a single row exceeds the "
            f"{CONTENT_CAP_BYTES}-byte content cap. Use SELECT to pick fewer / "
            "narrower columns, or aggregate in SQL.)"
        )
        warning = (
            f"content truncated: row 1 alone exceeds {CONTENT_CAP_BYTES}-byte "
            "cap; no rows shown."
        )
        return msg, [warning]

    shown = rows[:keep]
    body = json.dumps(shown, default=str, ensure_ascii=False)
    footer = f"\n(showing {keep} of {total} rows)"
    warning = f"content truncated: showed {keep} of {total} rows due to size cap"
    return body + footer, [warning]


def format_dry_plan_content(sql: str) -> str:
    """Wrap dialect SQL in a markdown code fence."""
    return f"```sql\n{sql}\n```"


def format_fetch_context_content(result: dict[str, Any]) -> str:
    """Render get_context output as readable text.

    Strategy ``full`` returns the schema text directly.
    Strategy ``search`` returns a flat numbered list (legacy).
    Strategy ``search_expanded`` returns structured per-table context.
    """
    strategy = result.get("strategy")
    if strategy == "full":
        text = result.get("schema", "")
        return _cap_to_bytes(text, suffix="\n\n...[truncated]")

    if strategy == "search_expanded":
        return _format_expanded(result)

    # Legacy flat search fallback
    items = result.get("results", []) or []
    if not items:
        return "_No relevant context items found._"

    lines = []
    for i, item in enumerate(items, start=1):
        item_type = item.get("item_type", "item")
        name = item.get("name", "")
        text = item.get("summary") or item.get("text") or ""
        lines.append(f"{i}. [{item_type}] {name} — {text}")
    return _cap_to_bytes("\n".join(lines), suffix="\n...[truncated]")


def _format_expanded(result: dict[str, Any]) -> str:
    """Format ``search_expanded`` results as structured per-table context.

    Output resembles the ``full`` strategy's ``describe_schema`` format so the
    LLM sees a consistent schema representation regardless of strategy.
    """
    models_data: dict = result.get("models", {})
    rels: list = result.get("relationships", [])

    if not models_data:
        return "_No relevant context items found._"

    lines: list[str] = []

    for model_name, data in models_data.items():
        via_rel = data.get("from_relationship", False)
        tag = " (via relationship)" if via_rel else ""
        model_rec = data.get("model", {})
        desc = model_rec.get("text", "") if model_rec else ""

        lines.append(f"### Model: {model_name}{tag}")
        if desc:
            lines.append(f"  {desc}")
        lines.append("  Columns:")

        columns = data.get("columns", [])
        if columns:
            for col in columns:
                col_text = col.get("text", "")
                name = col.get("item_name", "")
                dtype = col.get("data_type", "")
                expr = col.get("expression", "")
                is_calc = col.get("is_calculated", False)

                parts = [f"    - {name} ({dtype})"]
                if is_calc and expr:
                    parts.append(f" [calculated: {expr}]")
                if col.get("relationship"):
                    parts.append(f" [relationship: {col['relationship']}]")
                # Extract description from text if available
                if col_text:
                    # text format: "Column 'name' (type) in model 'x': description..."
                    desc_sep = col_text.find(": ")
                    if desc_sep != -1:
                        col_desc = col_text[desc_sep + 2:].rstrip(".")
                        if col_desc:
                            parts.append(f" — {col_desc}")
                lines.append("".join(parts))
        else:
            lines.append("    (no columns retrieved)")
        lines.append("")

    if rels:
        for rel in rels:
            name = rel.get("name", "")
            models_pair = rel.get("models", [])
            left = models_pair[0] if len(models_pair) > 0 else "?"
            right = models_pair[1] if len(models_pair) > 1 else "?"
            join_type = rel.get("joinType", "")
            condition = rel.get("condition", "")
            lines.append(f"### Relationship: {name}")
            lines.append(f"  {left} → {right} ({join_type})")
            if condition:
                lines.append(f"  Condition: {condition}")
            lines.append("")

    return _cap_to_bytes("\n".join(lines), suffix="\n\n...[truncated]")


def _cap_to_bytes(text: str, *, suffix: str) -> str:
    """Truncate *text* so its UTF-8 size never exceeds CONTENT_CAP_BYTES.

    Truncation is byte-aware (cuts on a UTF-8 boundary, not a char count) so
    multibyte chars cannot push the encoded size past the cap. The trailing
    *suffix* is reserved before slicing.
    """
    encoded = text.encode("utf-8")
    if len(encoded) <= CONTENT_CAP_BYTES:
        return text
    suffix_bytes = suffix.encode("utf-8")
    budget = max(0, CONTENT_CAP_BYTES - len(suffix_bytes))
    return encoded[:budget].decode("utf-8", errors="ignore") + suffix


def format_recall_content(rows: list[dict[str, Any]]) -> str:
    """Render recalled NL→SQL pairs as a numbered list with code fences."""
    if not rows:
        return "_No similar past queries found._"

    chunks = []
    for i, row in enumerate(rows, start=1):
        nl = row.get("nl_query") or row.get("nl") or ""
        sql = row.get("sql_query") or row.get("sql") or ""
        chunks.append(f'{i}. "{nl}"\n   ```sql\n   {sql}\n   ```')
    return "\n".join(chunks)


def format_store_content(nl: str, sql: str, tags: list[str] | None) -> str:
    """One-liner ``Stored: "<nl>" → <sql preview> (N tags)``."""
    sql_preview = sql.strip().split("\n")[0]
    if len(sql_preview) > 80:
        sql_preview = sql_preview[:77] + "..."
    tag_count = len(tags) if tags else 0
    return f'Stored: "{nl}" → {sql_preview} ({tag_count} tags)'


def format_list_models_content(manifest: dict[str, Any]) -> str:
    """Render manifest models as a compact markdown table.

    Columns: model | cols | description.
    """
    models = manifest.get("models", []) or []
    if not models:
        return "_No models defined in this Wren project._"

    lines = ["| model | cols | description |", "|---|---|---|"]
    for m in models:
        name = m.get("name", "")
        col_count = len(m.get("columns", []) or [])
        desc = (
            (m.get("properties") or {}).get("description") or m.get("description") or ""
        )
        # Trim long descriptions to keep table compact.
        if len(desc) > 80:
            desc = desc[:77] + "..."
        lines.append(f"| {name} | {col_count} | {desc} |")
    return "\n".join(lines)
