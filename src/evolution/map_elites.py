"""Multi-island SQLite WAL MAP-Elites archive with Pareto frontier and ring migration."""

from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from src.core.db import _row_to_candidate, ensure_run, insert_candidate
from src.core.schemas import Candidate, TrackId, utc_now

NUM_ISLANDS = 3
TRACK_B_WASTE_BUCKET = 0.005
TRACK_B_WASTE_MAX_BUCKET = 120
TRACK_B_AST_BUCKET = 10
TRACK_B_AST_MAX_BUCKET = 30

IslandBiasName = Literal["exploitation", "exploration", "balanced_pareto"]

ISLAND_BIASES: dict[int, IslandBiasName] = {
    0: "exploitation",
    1: "exploration",
    2: "balanced_pareto",
}


class IslandSummary(BaseModel):
    """Per-island archive coverage and best objective metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    island_id: int
    bias: IslandBiasName
    elite_count: int
    total_candidates: int
    proven_count: int
    best_fitness: float | None
    best_behavior: tuple[float, float] | None


class ArchiveSnapshot(BaseModel):
    """Deterministic summary of a full 3-island MAP-Elites run archive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    track: TrackId
    total_candidates: int
    total_elites: int
    total_proven: int
    best_fitness: float | None
    best_behavior: tuple[float, float] | None
    pareto_frontier_size: int
    pareto_points: list[tuple[float, float]]
    islands: list[IslandSummary]


@dataclass(frozen=True)
class ArchiveInsertResult:
    """Outcome of recording a candidate and attempting MAP-Elites cell promotion."""

    candidate_id: str
    cell_x: int
    cell_y: int
    eligible_for_elite: bool
    promoted: bool
    improved_best: bool


def quantize_behavior(track: TrackId, descriptor: tuple[float, float]) -> tuple[int, int]:
    """Map continuous/discrete behavioral descriptors onto deterministic integer grid cells."""
    bx, by = descriptor
    if track == "sorting_networks":
        return (round(bx), round(by))
    # Track B: waste_ratio bucket width 0.005 (0.5%), ast_node_count bucket width 10 nodes.
    waste_bucket = min(TRACK_B_WASTE_MAX_BUCKET, max(0, int(max(0.0, bx) / TRACK_B_WASTE_BUCKET)))
    ast_bucket = min(TRACK_B_AST_MAX_BUCKET, max(0, int(max(0.0, by) // TRACK_B_AST_BUCKET)))
    return (waste_bucket, ast_bucket)


def is_eligible_for_elite(candidate: Candidate) -> bool:
    """Hard soundness gate determining whether a candidate may enter MAP-Elites cells.

    - Track A (`sorting_networks`): requires full Z3 `PROVEN_UNSAT` (`is_formally_proven=True`).
    - Track B (`bin_packing`): requires zero Hypothesis failures (at least 1 test run and all
      passed), no counterexample, and Z3 status not `DISPROVEN_SAT` or `SKIPPED_AST_REJECTED`.
      `is_formally_proven` remains tracked faithfully on the Candidate/SQLite row.
    """
    ver = candidate.verification
    if ver is None:
        return False
    if candidate.track == "sorting_networks":
        return ver.status == "PROVEN_UNSAT" and ver.is_formally_proven
    return (
        ver.status not in {"DISPROVEN_SAT", "SKIPPED_AST_REJECTED"}
        and ver.counterexample is None
        and ver.property_tests_run > 0
        and ver.property_tests_passed == ver.property_tests_run
    )


def island_objective_score(island_id: int, candidate: Candidate) -> float:
    """Return island-specific selection scalar (higher is better)."""
    bx, by = candidate.behavior_descriptor
    if candidate.track == "sorting_networks":
        if island_id == 0:
            # Exploitation: aggressively minimize comparator count.
            return -(bx + 0.15 * by)
        if island_id == 1:
            # Exploration: aggressively compress parallel ASAP depth.
            return -(0.35 * bx + 2.0 * by)
        # Island 2: balanced Pareto trade-off.
        return -(bx + 0.8 * by)
    # Track B: (waste_ratio, ast_size)
    if island_id == 0:
        return -bx
    if island_id == 1:
        # Favor compact, interpretable heuristics with low waste.
        return -(bx + 0.0005 * by)
    return -(bx + 0.00015 * by)


def compute_pareto_frontier(candidates: list[Candidate]) -> list[Candidate]:
    """Compute exact 2D minimization Pareto frontier over behavior_descriptor (x, y)."""
    # Deduplicate exact (x, y) coordinates deterministically by highest fitness then ID.
    best_by_coord: dict[tuple[float, float], Candidate] = {}
    for cand in candidates:
        coord = cand.behavior_descriptor
        prev = best_by_coord.get(coord)
        if (
            prev is None
            or cand.fitness > prev.fitness
            or (cand.fitness == prev.fitness and cand.candidate_id < prev.candidate_id)
        ):
            best_by_coord[coord] = cand

    unique = list(best_by_coord.values())
    frontier: list[Candidate] = []
    for cand in unique:
        cx, cy = cand.behavior_descriptor
        dominated = False
        for other in unique:
            if other.candidate_id == cand.candidate_id:
                continue
            ox, oy = other.behavior_descriptor
            if ox <= cx and oy <= cy and (ox < cx or oy < cy):
                dominated = True
                break
        if not dominated:
            frontier.append(cand)
    frontier.sort(
        key=lambda c: (c.behavior_descriptor[0], c.behavior_descriptor[1], c.candidate_id)
    )
    return frontier


class MultiIslandMapElites:
    """3-island MAP-Elites archive persisted directly in SQLite WAL."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        run_id: str,
        track: TrackId,
        problem_instance: str,
        seed: int,
        config: dict[str, object] | None = None,
    ) -> None:
        self._conn = conn
        self.run_id = run_id
        self.track: TrackId = track
        self.problem_instance = problem_instance
        self.seed = seed
        ensure_run(
            conn,
            run_id=run_id,
            track=track,
            problem_instance=problem_instance,
            config=config or {"seed": seed, "islands": NUM_ISLANDS},
            seed=seed,
        )

    def _current_best_fitness(self, island_id: int | None = None) -> float | None:
        if island_id is None:
            row = self._conn.execute(
                "SELECT MAX(fitness) AS f FROM map_elites_cells WHERE run_id = ?;",
                (self.run_id,),
            ).fetchone()
        else:
            row = self._conn.execute(
                """
                SELECT MAX(fitness) AS f FROM map_elites_cells
                WHERE run_id = ? AND island_id = ?;
                """,
                (self.run_id, island_id),
            ).fetchone()
        if row is None or row["f"] is None:
            return None
        return float(row["f"])

    def record_candidate(self, candidate: Candidate) -> ArchiveInsertResult:
        """Persist candidate to SQLite and promote to MAP-Elites ONLY if verification passes."""
        if candidate.run_id != self.run_id:
            raise ValueError(
                f"Candidate run_id '{candidate.run_id}' does not match archive '{self.run_id}'."
            )
        if candidate.track != self.track:
            raise ValueError(
                f"Candidate track '{candidate.track}' does not match archive '{self.track}'."
            )
        prev_best = self._current_best_fitness(candidate.island_id)
        insert_candidate(self._conn, candidate)
        cell_x, cell_y = quantize_behavior(self.track, candidate.behavior_descriptor)
        eligible = is_eligible_for_elite(candidate)
        if not eligible:
            return ArchiveInsertResult(
                candidate_id=candidate.candidate_id,
                cell_x=cell_x,
                cell_y=cell_y,
                eligible_for_elite=False,
                promoted=False,
                improved_best=False,
            )

        existing = self._conn.execute(
            """
            SELECT fitness, candidate_id FROM map_elites_cells
            WHERE run_id = ? AND island_id = ? AND cell_x = ? AND cell_y = ?;
            """,
            (self.run_id, candidate.island_id, cell_x, cell_y),
        ).fetchone()
        promoted = False
        if (
            existing is None
            or candidate.fitness > float(existing["fitness"])
            or (
                candidate.fitness == float(existing["fitness"])
                and candidate.candidate_id < str(existing["candidate_id"])
            )
        ):
            self._conn.execute(
                """
                INSERT INTO map_elites_cells(
                    run_id, island_id, cell_x, cell_y, candidate_id, fitness, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, island_id, cell_x, cell_y) DO UPDATE SET
                    candidate_id = excluded.candidate_id,
                    fitness = excluded.fitness,
                    updated_at = excluded.updated_at;
                """,
                (
                    self.run_id,
                    candidate.island_id,
                    cell_x,
                    cell_y,
                    candidate.candidate_id,
                    candidate.fitness,
                    utc_now().isoformat(),
                ),
            )
            promoted = True

        improved_best = promoted and (prev_best is None or candidate.fitness > prev_best + 1e-12)
        return ArchiveInsertResult(
            candidate_id=candidate.candidate_id,
            cell_x=cell_x,
            cell_y=cell_y,
            eligible_for_elite=True,
            promoted=promoted,
            improved_best=improved_best,
        )

    def get_island_elites(self, island_id: int) -> list[Candidate]:
        """Return all current elite candidates for an island in deterministic order."""
        rows = self._conn.execute(
            """
            SELECT c.*
            FROM map_elites_cells m
            JOIN candidates c ON c.candidate_id = m.candidate_id
            WHERE m.run_id = ? AND m.island_id = ?
            ORDER BY m.fitness DESC, m.candidate_id ASC;
            """,
            (self.run_id, island_id),
        ).fetchall()
        return [_row_to_candidate(r) for r in rows]

    def get_all_elites(self) -> list[Candidate]:
        """Return all current elite candidates across all 3 islands."""
        rows = self._conn.execute(
            """
            SELECT c.*
            FROM map_elites_cells m
            JOIN candidates c ON c.candidate_id = m.candidate_id
            WHERE m.run_id = ?
            ORDER BY m.island_id ASC, m.fitness DESC, m.candidate_id ASC;
            """,
            (self.run_id,),
        ).fetchall()
        return [_row_to_candidate(r) for r in rows]

    def get_island_coverage(self, island_id: int) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM map_elites_cells WHERE run_id = ? AND island_id = ?;",
            (self.run_id, island_id),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def sample_parent(self, island_id: int, rng: random.Random) -> Candidate:
        """Select a parent deterministically using island-biased tournament selection."""
        elites = self.get_island_elites(island_id)
        if not elites:
            raise RuntimeError(f"Island {island_id} has no verified elites to sample.")
        # Blend random exploration with island-biased tournament pressure.
        if len(elites) == 1 or rng.random() < 0.25:
            return elites[rng.randrange(len(elites))]
        k = min(len(elites), 3 if island_id in {0, 2} else 2)
        pool = rng.sample(elites, k=k)
        pool.sort(key=lambda c: (-island_objective_score(island_id, c), -c.fitness, c.candidate_id))
        return pool[0]

    def migrate_ring(
        self,
        *,
        generation: int,
        top_k: int = 1,
    ) -> list[ArchiveInsertResult]:
        """Perform deterministic ring elitist migration `0 -> 1 -> 2 -> 0`."""
        bounded_k = max(1, min(top_k, 5))
        results: list[ArchiveInsertResult] = []
        # Snapshot donors from all islands BEFORE inserting migrants so rings stay atomic.
        donors_by_island: dict[int, list[Candidate]] = {}
        for src_id in range(NUM_ISLANDS):
            elites = self.get_island_elites(src_id)
            elites.sort(
                key=lambda c: (-island_objective_score(src_id, c), -c.fitness, c.candidate_id)
            )
            donors_by_island[src_id] = elites[:bounded_k]

        for src_id in range(NUM_ISLANDS):
            dst_id = (src_id + 1) % NUM_ISLANDS
            for rank, donor in enumerate(donors_by_island[src_id]):
                migrant_id = (
                    f"{self.run_id}_g{generation:04d}_mig_{src_id}to{dst_id}_{rank}_"
                    f"{donor.diff_sha256[:8]}"
                )
                # Ensure uniqueness if the exact same donor migrates again on later interval.
                exists = self._conn.execute(
                    "SELECT 1 FROM candidates WHERE candidate_id = ?;",
                    (migrant_id,),
                ).fetchone()
                if exists is not None:
                    migrant_id = f"{migrant_id}_r{generation}"
                migrant = Candidate(
                    candidate_id=migrant_id,
                    run_id=self.run_id,
                    track=self.track,
                    problem_instance=self.problem_instance,
                    island_id=dst_id,
                    generation=generation,
                    parent_ids=[donor.candidate_id],
                    operator="island_migration",
                    source_code=donor.source_code,
                    ir_payload=dict(donor.ir_payload),
                    diff_sha256=donor.diff_sha256,
                    seed=self.seed,
                    behavior_descriptor=donor.behavior_descriptor,
                    fitness=donor.fitness,
                    metrics=dict(donor.metrics),
                    verification=donor.verification,
                )
                results.append(self.record_candidate(migrant))
        return results

    def pareto_frontier(self) -> list[Candidate]:
        """Return exact 2D minimization Pareto frontier across all verified elites."""
        return compute_pareto_frontier(self.get_all_elites())

    def snapshot(self) -> ArchiveSnapshot:
        """Build a deterministic summary snapshot across all 3 islands."""
        islands: list[IslandSummary] = []
        for island_id in range(NUM_ISLANDS):
            elites = self.get_island_elites(island_id)
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS total_cands,
                       COALESCE(SUM(is_formally_proven), 0) AS proven_cands
                FROM candidates
                WHERE run_id = ? AND island_id = ?;
                """,
                (self.run_id, island_id),
            ).fetchone()
            best_cand = elites[0] if elites else None
            islands.append(
                IslandSummary(
                    island_id=island_id,
                    bias=ISLAND_BIASES[island_id],
                    elite_count=len(elites),
                    total_candidates=int(row["total_cands"]) if row is not None else 0,
                    proven_count=int(row["proven_cands"]) if row is not None else 0,
                    best_fitness=best_cand.fitness if best_cand is not None else None,
                    best_behavior=(
                        best_cand.behavior_descriptor if best_cand is not None else None
                    ),
                )
            )
        all_elites = self.get_all_elites()
        frontier = compute_pareto_frontier(all_elites)
        best_global: Candidate | None = None
        if all_elites:
            best_global = max(all_elites, key=lambda c: (c.fitness, c.candidate_id))
        return ArchiveSnapshot(
            run_id=self.run_id,
            track=self.track,
            total_candidates=sum(i.total_candidates for i in islands),
            total_elites=len(all_elites),
            total_proven=sum(i.proven_count for i in islands),
            best_fitness=best_global.fitness if best_global is not None else None,
            best_behavior=best_global.behavior_descriptor if best_global is not None else None,
            pareto_frontier_size=len(frontier),
            pareto_points=[c.behavior_descriptor for c in frontier],
            islands=islands,
        )

    def dump_lineage_map(self) -> dict[str, list[str]]:
        """Return candidate_id -> parent_ids mapping for lineage verification."""
        rows = self._conn.execute(
            "SELECT candidate_id, parent_ids_json FROM candidates WHERE run_id = ?;",
            (self.run_id,),
        ).fetchall()
        return {
            str(r["candidate_id"]): [str(p) for p in json.loads(str(r["parent_ids_json"]))]
            for r in rows
        }
