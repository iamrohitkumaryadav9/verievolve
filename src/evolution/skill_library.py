"""Voyager-style episodic skill library backed strictly by SQLite FTS5 (BM25)."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from typing import Any

from src.core.db import _row_to_skill, upsert_skill
from src.core.schemas import Counterexample, SkillEntry, SkillKind, TrackId, utc_now

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

# Map raw Python operators/keywords in queries to semantic FTS tokens so queries
# like "(remaining - item) / (capacity * 2)" match division/subtraction/slack entries.
_OP_SEMANTICS: tuple[tuple[str, str], ...] = (
    ("//", "floordiv division"),
    ("/", "division divide"),
    ("%", "modulo remainder"),
    ("**", "power exponent"),
    ("-", "subtract slack difference"),
    ("*", "multiply scale"),
    ("+", "add sum"),
    ("==", "equal exact"),
)


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def compute_skill_id(
    *,
    kind: SkillKind,
    track: TrackId,
    signature: str,
) -> str:
    """Compute a deterministic content-hash skill ID for deduplication."""
    raw = f"{kind}|{track}|{_normalize_text(signature)}".encode()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    prefix = "prim" if kind == "verified_primitive" else "pm"
    return f"{prefix}_{digest}"


def sanitize_fts_query(query: str) -> str:
    """Convert arbitrary text or raw Python expressions into a safe FTS5 MATCH string."""
    extras: list[str] = []
    for symbol, semantics in _OP_SEMANTICS:
        if symbol in query:
            extras.extend(semantics.split())
    tokens = _TOKEN_RE.findall(query) + extras
    dedup: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.lower()
        if len(low) >= 2 and low not in seen and low not in {"and", "or", "not", "near"}:
            seen.add(low)
            dedup.append(low)
    if not dedup:
        return ""
    return " OR ".join(f'"{tok}"' for tok in dedup[:20])


def build_postmortem_signature(counterexample: Counterexample) -> str:
    """Normalize a counterexample into a stable deduplication key."""
    if counterexample.track == "sorting_networks":
        inv = counterexample.first_inversion_pair
        return f"sort_inv:{counterexample.violated_invariant}:{inv}"
    return f"pack_inv:{counterexample.violated_invariant}:{counterexample.source}"


class VoyagerSkillLibrary:
    """SQLite FTS5 BM25 episodic library with hybrid success-rate reranking."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def store_verified_primitive(
        self,
        *,
        track: TrackId,
        title: str,
        summary: str,
        code_or_ir: str,
        pattern_tags: list[str],
        source_candidate_id: str,
        z3_proven: bool,
        constraint_rule: str = "",
        signature: str | None = None,
    ) -> SkillEntry:
        """Store a reusable Z3-proven primitive (strictly rejects unproven entries)."""
        if not z3_proven:
            raise ValueError(
                "VoyagerSkillLibrary strictly requires z3_proven=True for verified_primitive."
            )
        dedup_sig = signature or f"{title}|{code_or_ir}"
        skill_id = compute_skill_id(kind="verified_primitive", track=track, signature=dedup_sig)
        existing = self.get_skill(skill_id)
        if existing is not None:
            updated = SkillEntry(
                skill_id=existing.skill_id,
                kind="verified_primitive",
                track=track,
                title=title[:160],
                pattern_tags=sorted(set(existing.pattern_tags + pattern_tags)),
                summary=summary[:2000],
                code_or_ir=code_or_ir[:16384],
                constraint_rule=constraint_rule[:1000] or existing.constraint_rule,
                source_candidate_id=source_candidate_id,
                z3_proven=True,
                usage_count=existing.usage_count,
                hit_success_count=existing.hit_success_count,
                created_at=existing.created_at,
            )
            upsert_skill(self._conn, updated)
            return updated

        entry = SkillEntry(
            skill_id=skill_id,
            kind="verified_primitive",
            track=track,
            title=title[:160],
            pattern_tags=sorted(set(pattern_tags)),
            summary=summary[:2000],
            code_or_ir=code_or_ir[:16384],
            constraint_rule=constraint_rule[:1000],
            source_candidate_id=source_candidate_id,
            z3_proven=True,
            created_at=utc_now(),
        )
        upsert_skill(self._conn, entry)
        return entry

    def store_failure_postmortem(
        self,
        *,
        track: TrackId,
        counterexample: Counterexample,
        title: str,
        summary: str,
        constraint_rule: str,
        pattern_tags: list[str],
        source_candidate_id: str,
    ) -> tuple[SkillEntry, bool]:
        """Store or deduplicate a failure post-mortem; returns `(entry, created_new)`."""
        sig = build_postmortem_signature(counterexample)
        skill_id = compute_skill_id(kind="failure_postmortem", track=track, signature=sig)
        existing = self.get_skill(skill_id)
        if existing is not None:
            merged_tags = sorted(set(existing.pattern_tags + pattern_tags))
            updated = SkillEntry(
                skill_id=existing.skill_id,
                kind="failure_postmortem",
                track=track,
                title=existing.title,
                pattern_tags=merged_tags,
                summary=summary[:2000],
                code_or_ir=existing.code_or_ir or counterexample.witness_repr[:16384],
                constraint_rule=constraint_rule[:1000] or existing.constraint_rule,
                source_candidate_id=source_candidate_id,
                z3_proven=False,
                usage_count=existing.usage_count + 1,
                hit_success_count=existing.hit_success_count,
                created_at=existing.created_at,
            )
            upsert_skill(self._conn, updated)
            return updated, False

        entry = SkillEntry(
            skill_id=skill_id,
            kind="failure_postmortem",
            track=track,
            title=title[:160],
            pattern_tags=sorted(set(pattern_tags)),
            summary=summary[:2000],
            code_or_ir=counterexample.witness_repr[:16384],
            constraint_rule=constraint_rule[:1000],
            source_candidate_id=source_candidate_id,
            z3_proven=False,
            usage_count=1,
            hit_success_count=0,
            created_at=utc_now(),
        )
        upsert_skill(self._conn, entry)
        return entry, True

    def get_skill(self, skill_id: str) -> SkillEntry | None:
        row = self._conn.execute("SELECT * FROM skills WHERE skill_id = ?;", (skill_id,)).fetchone()
        return _row_to_skill(row) if row is not None else None

    def record_skill_outcome(self, skill_id: str, *, succeeded: bool) -> SkillEntry:
        """Increment usage count and (on success) hit_success_count atomically."""
        existing = self.get_skill(skill_id)
        if existing is None:
            raise KeyError(f"Skill '{skill_id}' not found.")
        inc_hit = 1 if succeeded else 0
        self._conn.execute(
            """
            UPDATE skills
            SET usage_count = usage_count + 1,
                hit_success_count = hit_success_count + ?
            WHERE skill_id = ?;
            """,
            (inc_hit, skill_id),
        )
        updated = self.get_skill(skill_id)
        if updated is None:
            raise RuntimeError(f"Skill '{skill_id}' disappeared during update.")
        return updated

    def retrieve(
        self,
        *,
        query: str,
        track: TrackId,
        kind: SkillKind | None = None,
        limit: int = 8,
    ) -> list[SkillEntry]:
        """Retrieve skills via sanitized FTS5 BM25 blended with historical success rate."""
        safe_q = sanitize_fts_query(query)
        if not safe_q:
            return []
        bounded_limit = max(1, min(limit, 50))
        fetch_k = min(bounded_limit * 4, 100)
        params: list[Any]
        if kind is not None:
            sql = """
                SELECT s.*, bm25(skills_fts) AS bm25_score
                FROM skills_fts AS f
                JOIN skills AS s ON s.skill_id = f.skill_id
                WHERE skills_fts MATCH ? AND f.track = ? AND f.kind = ?
                ORDER BY bm25_score ASC, s.created_at DESC
                LIMIT ?;
            """
            params = [safe_q, track, kind, fetch_k]
        else:
            sql = """
                SELECT s.*, bm25(skills_fts) AS bm25_score
                FROM skills_fts AS f
                JOIN skills AS s ON s.skill_id = f.skill_id
                WHERE skills_fts MATCH ? AND f.track = ?
                ORDER BY bm25_score ASC, s.created_at DESC
                LIMIT ?;
            """
            params = [safe_q, track, fetch_k]

        rows = self._conn.execute(sql, params).fetchall()
        if not rows:
            return []

        # SQLite bm25() returns more negative values for stronger matches.
        raw_scores = [float(r["bm25_score"]) for r in rows]
        best_bm25 = min(raw_scores)
        worst_bm25 = max(raw_scores)
        span = max(worst_bm25 - best_bm25, 1e-9)

        scored: list[tuple[float, SkillEntry]] = []
        for row, bm25_val in zip(rows, raw_scores, strict=True):
            entry = _row_to_skill(row)
            # Normalize BM25 to [0, 1] where 1.0 is strongest lexical match.
            norm_bm25 = (worst_bm25 - bm25_val) / span if len(rows) > 1 else 1.0
            # Laplace-smoothed historical success rate in (0, 1).
            success_rate = (entry.hit_success_count + 1.0) / (entry.usage_count + 2.0)
            blended = 0.72 * norm_bm25 + 0.28 * success_rate
            scored.append((blended, entry))

        scored.sort(key=lambda item: (-item[0], item[1].skill_id))
        return [entry for _, entry in scored[:bounded_limit]]

    def count_skills(self, *, track: TrackId | None = None, kind: SkillKind | None = None) -> int:
        clauses: list[str] = []
        params: list[object] = []
        if track is not None:
            clauses.append("track = ?")
            params.append(track)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        row = self._conn.execute(
            f"SELECT COUNT(*) AS cnt FROM skills {where};",  # noqa: S608 - literal predicates
            params,
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def format_prompt_context(
        self,
        *,
        query: str,
        track: TrackId,
        limit: int = 5,
    ) -> str:
        """Render concise retrieved skills & failure rules for mutator LLM prompts."""
        primitives = self.retrieve(
            query=query, track=track, kind="verified_primitive", limit=max(1, limit // 2)
        )
        postmortems = self.retrieve(
            query=query, track=track, kind="failure_postmortem", limit=limit
        )
        lines: list[str] = []
        if primitives:
            lines.append("Verified Primitives:")
            for p in primitives:
                lines.append(f"- {p.title}: {p.summary} [tags={json.dumps(p.pattern_tags)}]")
        if postmortems:
            lines.append("Failure Post-Mortems (avoid repeating):")
            for pm in postmortems:
                lines.append(f"- {pm.title} -> Rule: {pm.constraint_rule}")
        return "\n".join(lines)
