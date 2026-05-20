"""Hybrid retrieval for project-specific instructions (instructions.yml).

Global instructions (is_default: true) are always injected.
Conditional instructions (is_default: false) are retrieved via
embedding + BM25 hybrid search on the ``question`` field, fused
with Reciprocal Rank Fusion (RRF).

Index is stored in ``.wren/instructions/`` as a LanceDB table.
Rebuilding is triggered on save (milliseconds for typical instruction counts).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import pyarrow as pa
import yaml
from rank_bm25 import BM25Okapi

from wren.memory.embeddings import get_embedding_function, warm_up

# Simple regex to split Chinese text into individual characters + non-Chinese tokens.
# This ensures BM25 can match Chinese keywords from the question field against
# Chinese characters in the user's natural-language query.
_CJK_RE = re.compile(r"([\u4e00-\u9fff])")


def _tokenize(text: str) -> list[str]:
    """Tokenize text for BM25: split on whitespace, then split CJK chars."""
    tokens: list[str] = []
    for word in text.split():
        if _CJK_RE.search(word):
            tokens.extend(c for c in word if c.strip())
        else:
            tokens.append(word)
    return tokens


class InstructionIndex:
    """Parse instructions.yml, build and query a hybrid index."""

    _TABLE_NAME = "instruction_vectors"

    def __init__(self, project_path: Path, *, auto_index: bool = True):
        self._project_path = project_path
        self._yml_path = project_path / "instructions.yml"
        self._index_dir = project_path / ".wren" / "instructions"
        self._embed_fn = get_embedding_function()
        self._dim = warm_up(self._embed_fn)

        self._globals: list[str] = []
        self._conditionals: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._db: Any = None

        self._load_yml()
        if auto_index:
            self._ensure_index()

    # ── Public API ────────────────────────────────────────────────────────

    def retrieve(self, question: str, top_k: int = 5) -> list[str]:
        """Return global instructions + top-k matched conditional instructions."""
        if not self._conditionals:
            return list(self._globals)

        # Short-circuit: empty question → return globals only
        if not question or not question.strip():
            return list(self._globals)

        # Embedding search
        embedding_ranks = self._embedding_search(question, top_k=top_k * 2)

        # BM25 search
        bm25_ranks = self._bm25_search(question, top_k=top_k * 2)

        # RRF fusion
        fused = self._rrf_merge(embedding_ranks, bm25_ranks, k=60)
        top_indices = fused[:top_k]

        matched = [
            self._conditionals[i]["instruction"]
            for i in top_indices
            if i < len(self._conditionals)
        ]
        return list(self._globals) + matched

    def rebuild(self) -> None:
        """Re-read YAML and rebuild both indexes from scratch."""
        self._load_yml()
        self._build_lance_index()
        self._build_bm25_index()
        # Update hash file so next cold start doesn't rebuild again
        self._index_dir.mkdir(parents=True, exist_ok=True)
        hash_file = self._index_dir / ".yml_hash"
        hash_file.write_text(self._file_hash(), encoding="utf-8")

    # ── YAML loading ──────────────────────────────────────────────────────

    def _load_yml(self) -> None:
        if not self._yml_path.exists():
            self._globals = []
            self._conditionals = []
            return

        with open(self._yml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        self._globals = []
        self._conditionals = []

        instructions = data.get("instructions", [])
        if not isinstance(instructions, list):
            return  # P2: guard against non-list instructions field

        for item in instructions:
            if not isinstance(item, dict):
                continue  # P2: skip non-dict entries
            instruction = item.get("instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                continue  # P3: only accept non-empty string instructions
            if item.get("is_default", False):
                self._globals.append(instruction)
            else:
                question = item.get("question", "")
                if not isinstance(question, str):
                    question = str(question)
                if not question.strip():
                    continue  # P4: skip conditionals without searchable question
                self._conditionals.append({
                    "instruction": instruction,
                    "question": question,
                })

    # ── Index management ──────────────────────────────────────────────────

    def _ensure_index(self) -> None:
        """Build index if missing or if YAML has changed since last build."""
        self._index_dir.mkdir(parents=True, exist_ok=True)
        hash_file = self._index_dir / ".yml_hash"
        current_hash = self._file_hash()

        needs_rebuild = True
        if hash_file.exists():
            stored_hash = hash_file.read_text(encoding="utf-8").strip()
            if stored_hash == current_hash:
                needs_rebuild = False

        if needs_rebuild:
            try:
                self._build_lance_index()
            except Exception:
                # Don't write hash if build failed — force retry next time.
                # Still build BM25 so retrieval degrades gracefully.
                pass
            else:
                hash_file.write_text(current_hash, encoding="utf-8")
        else:
            self._open_lance_db()

        self._build_bm25_index()  # P6: only called once now on all paths

    def _file_hash(self) -> str:
        if not self._yml_path.exists():
            return ""
        content = self._yml_path.read_bytes()
        return hashlib.md5(content).hexdigest()

    def _open_lance_db(self) -> None:
        import lancedb
        self._db = lancedb.connect(str(self._index_dir))

    def _build_lance_index(self) -> None:
        import lancedb
        self._db = lancedb.connect(str(self._index_dir))

        if not self._conditionals:
            try:
                self._db.drop_table(self._TABLE_NAME)
            except Exception:
                pass
            return

        texts = [c["question"] for c in self._conditionals]
        vectors = self._embed_fn.compute_source_embeddings(texts)

        schema = pa.schema([
            pa.field("idx", pa.int32()),
            pa.field("question", pa.utf8()),
            pa.field("instruction", pa.utf8()),
            pa.field("vector", pa.list_(pa.float32(), self._dim)),
        ])

        records = []
        for i, cond in enumerate(self._conditionals):
            records.append({
                "idx": i,
                "question": cond["question"],
                "instruction": cond["instruction"],
                "vector": vectors[i],
            })

        table = pa.table(
            {
                "idx": [r["idx"] for r in records],
                "question": [r["question"] for r in records],
                "instruction": [r["instruction"] for r in records],
                "vector": [r["vector"] for r in records],
            },
            schema=schema,
        )

        try:
            self._db.drop_table(self._TABLE_NAME)
        except Exception:
            pass
        self._db.create_table(self._TABLE_NAME, data=table)

    def _build_bm25_index(self) -> None:
        if not self._conditionals:
            self._bm25 = None
            return
        corpus = [_tokenize(c["question"]) for c in self._conditionals]
        self._bm25 = BM25Okapi(corpus)

    # ── Search ────────────────────────────────────────────────────────────

    def _embedding_search(self, question: str, top_k: int = 10) -> list[int]:
        """Return conditional indices ranked by embedding similarity."""
        if self._db is None:
            return []
        try:
            table = self._db.open_table(self._TABLE_NAME)
        except Exception:
            return []

        query_vec = self._embed_fn.compute_query_embeddings(question)[0]
        results = table.search(query_vec).limit(top_k).to_list()
        return [r["idx"] for r in results]

    def _bm25_search(self, question: str, top_k: int = 10) -> list[int]:
        """Return conditional indices ranked by BM25 score."""
        if self._bm25 is None:
            return []
        tokens = _tokenize(question)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [i for i in ranked[:top_k] if scores[i] > 0]

    @staticmethod
    def _rrf_merge(
        embedding_ranks: list[int],
        bm25_ranks: list[int],
        k: int = 60,
    ) -> list[int]:
        """Reciprocal Rank Fusion of two ranked lists."""
        scores: dict[int, float] = {}
        for rank, idx in enumerate(embedding_ranks):
            scores[idx] = scores.get(idx, 0) + 1 / (k + rank + 1)
        for rank, idx in enumerate(bm25_ranks):
            scores[idx] = scores.get(idx, 0) + 1 / (k + rank + 1)
        return sorted(scores.keys(), key=lambda i: scores[i], reverse=True)
