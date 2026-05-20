"""Monkey-patches for wren-engine bugs.

Applied once at package import time. Safe to re-call (idempotent).
"""


def patch_mssql_connector():
    """Fix MSSqlConnector._round_decimal_columns signature mismatch.

    wren-engine 0.6.0 bug: base class _handle_pyarrow_unsupported_type calls
    _round_decimal_columns(result_table=..., col_name=...) but the MSSql
    override only accepts (ibis_table, scale=9), causing TypeError.

    Fix: override _handle_pyarrow_unsupported_type in MSSqlConnector to skip
    decimal columns (already handled separately in its query() method) while
    still processing UUID columns.
    """
    from ibis.expr.datatypes.core import UUID
    from ibis.expr.types import Table
    from wren.connector.mssql import MSSqlConnector

    if getattr(MSSqlConnector, "_patched_by_langchain_local", False):
        return

    def _handle_pyarrow_unsupported_type(self, ibis_table: Table, **kwargs) -> Table:
        """Handle UUID columns only; decimal is handled by MSSql's own _round_decimal_columns."""
        result_table = ibis_table
        for name, dtype in ibis_table.schema().items():
            if isinstance(dtype, UUID):
                result_table = self._cast_uuid_columns(
                    result_table=result_table, col_name=name
                )
        return result_table

    MSSqlConnector._handle_pyarrow_unsupported_type = _handle_pyarrow_unsupported_type
    MSSqlConnector._patched_by_langchain_local = True


def patch_extract_by_missing_models():
    """Fix ManifestExtractor.extract_by dropping required fields.

    wren-core-py 0.6.0 bug: when the manifest contains views/relationships,
    extract_by(tables) may return a sub-manifest missing the ``models`` field,
    causing Serde deserialization to fail with "missing field models".

    Fix: wrap WrenEngine._plan so that if extract_by produces a manifest
    without ``models``, we fall back to using the full manifest.
    """
    import base64
    import json

    from wren.engine import WrenEngine

    if getattr(WrenEngine, "_patched_extract_by", False):
        return

    _original_plan = WrenEngine._plan

    def _safe_plan(self, sql, properties=None):
        try:
            return _original_plan(self, sql, properties)
        except Exception as e:
            if "missing field" in str(e):
                # extract_by produced incomplete manifest; retry with full manifest
                from wren.mdl import get_session_context
                from wren.mdl.cte_rewriter import CTERewriter

                processed = None
                if properties:
                    processed = frozenset(properties.items())
                session = get_session_context(
                    self.manifest_str,
                    self.function_path,
                    processed,
                    self.data_source.name,
                )
                rewriter = CTERewriter(
                    self.manifest_str,
                    session,
                    self.data_source,
                    fallback=self._fallback,
                )
                return rewriter.rewrite(sql)
            raise

    WrenEngine._plan = _safe_plan
    WrenEngine._patched_extract_by = True
