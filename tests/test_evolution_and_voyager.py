"""Phase 3 tests: Multi-island MAP-Elites, hybrid evolution, Z3 repair, and Voyager FTS5."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from src.core.ast_patcher import sha256_text
from src.core.db import init_db
from src.core.schemas import Candidate, Counterexample, VerificationResult
from src.evolution.genetic_ops import (
    CandidateProposal,
    HybridEngine,
    LLMProposalContext,
    PlateauDetector,
    build_sorting_repair_proposals,
)
from src.evolution.map_elites import (
    MultiIslandMapElites,
    compute_pareto_frontier,
    quantize_behavior,
)
from src.evolution.skill_library import VoyagerSkillLibrary
from src.problems.bin_packing import (
    BEST_FIT_SOURCE,
    FIRST_FIT_SOURCE,
    BinPackingProblem,
)
from src.problems.sorting_networks import (
    SortingNetworkProblem,
    build_insertion_network,
    build_odd_even_mergesort_network,
    compute_parallel_depth,
    format_network_source,
    verify_sorting_network_z3,
)


def test_archive_soundness_rejects_disproven_and_tracks_ring_migration(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "me.db")
    try:
        archive = MultiIslandMapElites(
            conn,
            run_id="run_sound",
            track="sorting_networks",
            problem_instance="sort_n6",
            seed=7,
        )
        oe6 = build_odd_even_mergesort_network(6)
        oe6_src = format_network_source(6, oe6)
        ver_ok = verify_sorting_network_z3(candidate_id="ok0", n_wires=6, comparators=oe6)
        good = Candidate(
            candidate_id="cand_ok_i0",
            run_id="run_sound",
            track="sorting_networks",
            problem_instance="sort_n6",
            island_id=0,
            generation=0,
            parent_ids=[],
            operator="seed_baseline",
            source_code=oe6_src,
            ir_payload={"n_wires": 6, "comparators": [[i, j] for i, j in oe6]},
            diff_sha256=sha256_text(oe6_src),
            seed=7,
            behavior_descriptor=(12.0, 6.0),
            fitness=-15.0,
            verification=ver_ok,
        )
        res_ok = archive.record_candidate(good)
        assert res_ok.eligible_for_elite is True
        assert res_ok.promoted is True

        # Disproven mutant must be logged for lineage, NEVER promoted to MAP-Elites cells.
        mut = oe6[:-1]
        mut_src = format_network_source(6, mut)
        ver_bad = verify_sorting_network_z3(candidate_id="bad0", n_wires=6, comparators=mut)
        assert ver_bad.status == "DISPROVEN_SAT"
        bad = Candidate(
            candidate_id="cand_bad_i0",
            run_id="run_sound",
            track="sorting_networks",
            problem_instance="sort_n6",
            island_id=0,
            generation=1,
            parent_ids=["cand_ok_i0"],
            operator="cpu_delete",
            source_code=mut_src,
            ir_payload={"n_wires": 6, "comparators": [[i, j] for i, j in mut]},
            diff_sha256=sha256_text(mut_src),
            seed=7,
            behavior_descriptor=(11.0, 5.0),
            fitness=-13.5,
            verification=ver_bad,
        )
        res_bad = archive.record_candidate(bad)
        assert res_bad.eligible_for_elite is False
        assert res_bad.promoted is False
        assert archive.get_island_coverage(0) == 1

        # Seed islands 1 and 2 with worse Insertion network so ring migration visibly promotes.
        ins6 = build_insertion_network(6)
        ins_src = format_network_source(6, ins6)
        ver_ins = verify_sorting_network_z3(candidate_id="ins6", n_wires=6, comparators=ins6)
        for isl in (1, 2):
            c_ins = Candidate(
                candidate_id=f"cand_ins_i{isl}",
                run_id="run_sound",
                track="sorting_networks",
                problem_instance="sort_n6",
                island_id=isl,
                generation=0,
                parent_ids=[],
                operator="seed_baseline",
                source_code=ins_src,
                ir_payload={"n_wires": 6, "comparators": [[i, j] for i, j in ins6]},
                diff_sha256=sha256_text(ins_src),
                seed=7,
                behavior_descriptor=(15.0, 9.0),
                fitness=-19.5,
                verification=ver_ins,
            )
            archive.record_candidate(c_ins)

        mig = archive.migrate_ring(generation=2, top_k=1)
        assert len(mig) == 3
        # Check island 0 -> 1 migrant lineage edge persisted.
        i1_migs = conn.execute(
            """
            SELECT parent_ids_json, operator FROM candidates
            WHERE run_id = 'run_sound' AND island_id = 1 AND operator = 'island_migration';
            """
        ).fetchall()
        assert len(i1_migs) == 1
        assert json.loads(str(i1_migs[0]["parent_ids_json"])) == ["cand_ok_i0"]
        # Island 1 now holds the migrated (12, 6) elite!
        assert any(c.behavior_descriptor == (12.0, 6.0) for c in archive.get_island_elites(1))

        # Track B quantization buckets are finite integers.
        assert quantize_behavior("bin_packing", (0.041, 23.0)) == (8, 2)
        assert quantize_behavior("sorting_networks", (12.0, 6.0)) == (12, 6)

        # Pareto frontier excludes dominated (15, 9).
        frontier = compute_pareto_frontier(archive.get_all_elites())
        assert [c.behavior_descriptor for c in frontier] == [(12.0, 6.0)]
    finally:
        conn.close()


def test_track_b_unsupported_fragment_tracks_proven_flag_honestly(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "tb_flag.db")
    try:
        archive = MultiIslandMapElites(
            conn,
            run_id="run_tb_flag",
            track="bin_packing",
            problem_instance="pack_cap100_n64",
            seed=1,
        )
        ver_unsup = VerificationResult(
            candidate_id="c_unsup",
            track="bin_packing",
            status="UNSUPPORTED_FRAGMENT",
            is_formally_proven=False,
            z3_version="5.5.0",
            z3_seed=1,
            timeout_ms=5000,
            solver_ms=1.0,
            property_tests_run=30,
            property_tests_passed=30,
            error_code="Z3_UNSUPPORTED_FRAGMENT",
            error_message="uses math.log",
        )
        cand = Candidate(
            candidate_id="c_unsup",
            run_id="run_tb_flag",
            track="bin_packing",
            problem_instance="pack_cap100_n64",
            island_id=0,
            generation=0,
            parent_ids=[],
            operator="seed_baseline",
            source_code=FIRST_FIT_SOURCE,
            diff_sha256=sha256_text(FIRST_FIT_SOURCE),
            seed=1,
            behavior_descriptor=(0.04, 15.0),
            fitness=-0.04,
            verification=ver_unsup,
        )
        ins = archive.record_candidate(cand)
        assert ins.eligible_for_elite is True
        assert ins.promoted is True
        row = conn.execute(
            "SELECT is_formally_proven FROM candidates WHERE candidate_id = 'c_unsup';"
        ).fetchone()
        assert int(row["is_formally_proven"]) == 0
    finally:
        conn.close()


async def test_strict_seed_determinism_across_runs(tmp_path: Path) -> None:
    snaps = []
    lineages = []
    for idx in range(2):
        conn = init_db(tmp_path / f"det_{idx}.db")
        try:
            problem = SortingNetworkProblem(n_wires=6)
            ins = build_insertion_network(6)
            ins_src = format_network_source(6, ins)
            seed_cand = Candidate(
                candidate_id="seed_ins6",
                run_id="det_run",
                track="sorting_networks",
                problem_instance="sort_n6",
                island_id=0,
                generation=0,
                parent_ids=[],
                operator="seed_baseline",
                source_code=ins_src,
                ir_payload={"n_wires": 6, "comparators": [[i, j] for i, j in ins]},
                diff_sha256=sha256_text(ins_src),
                seed=99,
                behavior_descriptor=(float(len(ins)), float(compute_parallel_depth(6, ins))),
                fitness=-(len(ins) + 0.5 * compute_parallel_depth(6, ins)),
            )
            archive = MultiIslandMapElites(
                conn,
                run_id="det_run",
                track="sorting_networks",
                problem_instance="sort_n6",
                seed=99,
            )
            lib = VoyagerSkillLibrary(conn)
            engine = HybridEngine(
                problem=problem,
                archive=archive,
                skill_library=lib,
                seed=99,
                migration_interval=3,
            )
            res = await engine.run(
                generations=4,
                children_per_island=3,
                initial_candidates=[seed_cand],
            )
            snaps.append(res.snapshot.model_dump())
            lineages.append(archive.dump_lineage_map())
        finally:
            conn.close()

    assert snaps[0] == snaps[1]
    assert lineages[0] == lineages[1]


@pytest.mark.parametrize(("n_wires", "seed_size", "seed_depth"), [(6, 15, 9), (8, 28, 13)])
async def test_live_track_a_cpu_evolution_improves_insertion_baseline(
    tmp_path: Path,
    n_wires: int,
    seed_size: int,
    seed_depth: int,
) -> None:
    conn = init_db(tmp_path / f"sort_n{n_wires}.db")
    try:
        problem = SortingNetworkProblem(n_wires=n_wires)
        ins = build_insertion_network(n_wires)
        assert len(ins) == seed_size
        assert compute_parallel_depth(n_wires, ins) == seed_depth
        ins_src = format_network_source(n_wires, ins)
        seed_cand = Candidate(
            candidate_id=f"seed_ins_{n_wires}",
            run_id=f"evo_sort_{n_wires}",
            track="sorting_networks",
            problem_instance=f"sort_n{n_wires}",
            island_id=0,
            generation=0,
            parent_ids=[],
            operator="seed_baseline",
            source_code=ins_src,
            ir_payload={"n_wires": n_wires, "comparators": [[i, j] for i, j in ins]},
            diff_sha256=sha256_text(ins_src),
            seed=42,
            behavior_descriptor=(float(seed_size), float(seed_depth)),
            fitness=-(seed_size + 0.5 * seed_depth),
        )
        archive = MultiIslandMapElites(
            conn,
            run_id=f"evo_sort_{n_wires}",
            track="sorting_networks",
            problem_instance=f"sort_n{n_wires}",
            seed=42,
        )
        lib = VoyagerSkillLibrary(conn)
        engine = HybridEngine(
            problem=problem,
            archive=archive,
            skill_library=lib,
            seed=42,
            plateau_window=4,
            migration_interval=3,
        )
        res = await engine.run(
            generations=12 if n_wires == 6 else 18,
            children_per_island=5,
            enable_z3_repair=True,
            initial_candidates=[seed_cand],
        )
        elites = archive.get_all_elites()
        assert elites
        assert all(e.verification is not None and e.verification.is_formally_proven for e in elites)
        best = max(elites, key=lambda c: (c.fitness, c.candidate_id))
        best_size, best_depth = best.behavior_descriptor
        assert best_size < seed_size or best_depth < seed_depth, (
            f"Expected improvement over ({seed_size}, {seed_depth}), got {(best_size, best_depth)}"
        )
        assert best.fitness > -(seed_size + 0.5 * seed_depth)
        assert res.migrations_count > 0
        print(
            f"\n[Track A N={n_wires}] seed=({seed_size}, {seed_depth}) -> "
            f"best_proven=({int(best_size)}, {int(best_depth)}) | "
            f"elites={res.snapshot.total_elites} | "
            f"repairs_proven={res.repairs_proven}/{res.repairs_attempted}"
        )
    finally:
        conn.close()


def test_z3_guided_repair_heals_mutant_network() -> None:
    oe6 = build_odd_even_mergesort_network(6)
    mut = oe6[:-1]
    mut_src = format_network_source(6, mut)
    ver = verify_sorting_network_z3(candidate_id="mut6", n_wires=6, comparators=mut)
    assert ver.status == "DISPROVEN_SAT"
    assert ver.counterexample is not None
    parent = Candidate(
        candidate_id="mut6",
        run_id="rep_run",
        track="sorting_networks",
        problem_instance="sort_n6",
        island_id=0,
        generation=1,
        parent_ids=[],
        operator="cpu_delete",
        source_code=mut_src,
        ir_payload={"n_wires": 6, "comparators": [[i, j] for i, j in mut]},
        diff_sha256=sha256_text(mut_src),
        seed=42,
        behavior_descriptor=(float(len(mut)), float(compute_parallel_depth(6, mut))),
        fitness=-10.0,
        verification=ver,
    )
    proposals = build_sorting_repair_proposals(parent, ver.counterexample)
    assert proposals
    problem = SortingNetworkProblem(n_wires=6)
    healed = False
    for idx, prop in enumerate(proposals):
        cand = Candidate(
            candidate_id=f"rep_{idx}",
            run_id="rep_run",
            track="sorting_networks",
            problem_instance="sort_n6",
            island_id=0,
            generation=2,
            parent_ids=["mut6"],
            operator=prop.operator,
            source_code=prop.source_code,
            ir_payload=prop.ir_payload,
            diff_sha256=sha256_text(prop.source_code),
            seed=42,
            behavior_descriptor=(0.0, 0.0),
            fitness=-10.0,
        )
        if problem.verify(cand).is_formally_proven:
            healed = True
            break
    assert healed is True


async def test_live_track_b_cpu_evolution_beats_baseline_on_held_out(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "pack_evo.db")
    try:
        train_problem = BinPackingProblem(
            capacity=100.0, num_items=128, eval_seed_offsets=(0, 17, 37)
        )
        eval_problem = BinPackingProblem(capacity=100.0, num_items=128)
        held_out_seeds = [10_042, 10_043, 10_044, 10_045, 10_046]
        ff_wastes: list[float] = []
        bf_wastes: list[float] = []
        ffd_wastes: list[float] = []
        for s in held_out_seeds:
            bl = eval_problem.compute_baselines(seed=s)
            ff_wastes.append(bl["first_fit"].metrics["mean_waste_ratio"])
            bf_wastes.append(bl["best_fit"].metrics["mean_waste_ratio"])
            ffd_wastes.append(bl["first_fit_decreasing"].metrics["mean_waste_ratio"])
        ff_mean = sum(ff_wastes) / len(ff_wastes)
        bf_mean = sum(bf_wastes) / len(bf_wastes)
        ffd_mean = sum(ffd_wastes) / len(ffd_wastes)

        seeds = [
            Candidate(
                candidate_id="seed_ff",
                run_id="evo_pack",
                track="bin_packing",
                problem_instance=train_problem.problem_instance,
                island_id=0,
                generation=0,
                parent_ids=[],
                operator="seed_baseline",
                source_code=FIRST_FIT_SOURCE,
                diff_sha256=sha256_text(FIRST_FIT_SOURCE),
                seed=42,
                behavior_descriptor=(0.04, 15.0),
                fitness=-0.04,
            ),
            Candidate(
                candidate_id="seed_bf",
                run_id="evo_pack",
                track="bin_packing",
                problem_instance=train_problem.problem_instance,
                island_id=1,
                generation=0,
                parent_ids=[],
                operator="seed_baseline",
                source_code=BEST_FIT_SOURCE,
                diff_sha256=sha256_text(BEST_FIT_SOURCE),
                seed=42,
                behavior_descriptor=(0.05, 19.0),
                fitness=-0.05,
            ),
        ]
        archive = MultiIslandMapElites(
            conn,
            run_id="evo_pack",
            track="bin_packing",
            problem_instance=train_problem.problem_instance,
            seed=42,
        )
        lib = VoyagerSkillLibrary(conn)
        engine = HybridEngine(
            problem=train_problem,
            archive=archive,
            skill_library=lib,
            seed=42,
            plateau_window=4,
            migration_interval=3,
            hypothesis_examples=30,
        )
        res = await engine.run(
            generations=12,
            children_per_island=6,
            held_out_seed_offset=10_000,
            initial_candidates=seeds,
        )
        elites = archive.get_all_elites()
        assert elites
        # Evaluate the top training elites strictly on the 5 disjoint held-out suites.
        best_train_elites = sorted(elites, key=lambda c: (-c.fitness, c.candidate_id))[:5]
        best_ho = min(
            sum(
                eval_problem.evaluate(cand, seed=s).metrics["mean_waste_ratio"]
                for s in held_out_seeds
            )
            / len(held_out_seeds)
            for cand in best_train_elites
        )
        best_single = best_train_elites[0]
        best_single_ho = sum(
            eval_problem.evaluate(best_single, seed=s).metrics["mean_waste_ratio"]
            for s in held_out_seeds
        ) / len(held_out_seeds)
        print(
            f"\n[Track B 5-seed held-out] FF={ff_mean:.4f}, BF={bf_mean:.4f}, "
            f"FFD_offline={ffd_mean:.4f} -> top1_ho={best_single_ho:.4f}, "
            f"top5_best_ho={best_ho:.4f} (elites={res.snapshot.total_elites}, "
            f"proven={res.snapshot.total_proven})"
        )
        assert best_ho < max(ff_mean, bf_mean), (
            f"Expected held-out improvement vs FF={ff_mean:.4f}/BF={bf_mean:.4f}, got {best_ho:.4f}"
        )
    finally:
        conn.close()


async def test_plateau_detector_and_llm_hook_invocation(tmp_path: Path) -> None:
    pd = PlateauDetector(window=3)
    assert pd.observe(best_fitness=-10.0, coverage=1) is False
    assert pd.observe(best_fitness=-10.0, coverage=1) is False
    assert pd.observe(best_fitness=-10.0, coverage=1) is False
    assert pd.observe(best_fitness=-10.0, coverage=1) is True
    pd.reset_after_leap()
    assert pd.stagnant_generations == 0

    conn = init_db(tmp_path / "hook.db")
    try:
        problem = SortingNetworkProblem(n_wires=6)
        oe6 = build_odd_even_mergesort_network(6)
        oe6_src = format_network_source(6, oe6)
        seed_cand = Candidate(
            candidate_id="hook_seed",
            run_id="hook_run",
            track="sorting_networks",
            problem_instance="sort_n6",
            island_id=0,
            generation=0,
            parent_ids=[],
            operator="seed_baseline",
            source_code=oe6_src,
            ir_payload={"n_wires": 6, "comparators": [[i, j] for i, j in oe6]},
            diff_sha256=sha256_text(oe6_src),
            seed=5,
            behavior_descriptor=(12.0, 6.0),
            fitness=-15.0,
        )
        captured_contexts: list[LLMProposalContext] = []

        async def test_hook(ctx: LLMProposalContext) -> list[CandidateProposal]:
            captured_contexts.append(ctx)
            return [
                CandidateProposal(
                    source_code=oe6_src,
                    operator="llm_ast_diff",
                    parent_ids=[ctx.parent.candidate_id],
                    rationale="Deterministic hook probe.",
                    ir_payload={"n_wires": 6, "comparators": [[i, j] for i, j in oe6]},
                )
            ]

        archive = MultiIslandMapElites(
            conn,
            run_id="hook_run",
            track="sorting_networks",
            problem_instance="sort_n6",
            seed=5,
        )
        lib = VoyagerSkillLibrary(conn)
        engine = HybridEngine(
            problem=problem,
            archive=archive,
            skill_library=lib,
            seed=5,
            plateau_window=2,
            migration_interval=10,
            llm_hook=test_hook,
        )
        res = await engine.run(
            generations=5,
            children_per_island=0,
            initial_candidates=[seed_cand],
        )
        assert res.llm_hook_calls >= 3
        assert len(captured_contexts) == res.llm_hook_calls
        assert all(ctx.track == "sorting_networks" for ctx in captured_contexts)
    finally:
        conn.close()


def test_voyager_fts5_guards_dedup_operator_queries_and_outcomes(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "voyager.db")
    try:
        lib = VoyagerSkillLibrary(conn)

        with pytest.raises(ValueError, match="z3_proven=True"):
            lib.store_verified_primitive(
                track="bin_packing",
                title="Unproven",
                summary="Must fail",
                code_or_ir="",
                pattern_tags=["bad"],
                source_candidate_id="c0",
                z3_proven=False,
            )

        # Direct SQLite CHECK guard must remain enforced too.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO skills(
                    skill_id, kind, track, title, pattern_tags_json, summary,
                    code_or_ir, constraint_rule, source_candidate_id, z3_proven,
                    usage_count, hit_success_count, created_at
                ) VALUES ('sql_bad', 'verified_primitive', 'bin_packing', 'B', '[]',
                          'S', '', '', 'c0', 0, 0, 0, '2026-12-20T00:00:00+00:00');
                """
            )

        ce = Counterexample(
            track="bin_packing",
            source="z3_smt",
            witness_repr="item=10, remaining=10, capacity=100",
            minimized=False,
            violated_invariant="no_div_by_zero_line_3",
            failure_hypothesis="Division by remaining - item fails on exact fit.",
        )
        pm1, created1 = lib.store_failure_postmortem(
            track="bin_packing",
            counterexample=ce,
            title="Zero division on slack",
            summary="Division by (remaining - item) hits zero when remaining == item.",
            constraint_rule="Guard denominator remaining - item > 0 before dividing.",
            pattern_tags=["division", "slack", "remaining", "capacity"],
            source_candidate_id="c1",
        )
        pm2, created2 = lib.store_failure_postmortem(
            track="bin_packing",
            counterexample=ce,
            title="Duplicate zero division",
            summary="Repeated failure.",
            constraint_rule="Guard denominator remaining - item > 0 before dividing.",
            pattern_tags=["exact_fit"],
            source_candidate_id="c2",
        )
        assert created1 is True
        assert created2 is False
        assert pm1.skill_id == pm2.skill_id
        assert pm2.usage_count == 2
        assert lib.count_skills(track="bin_packing", kind="failure_postmortem") == 1

        # Raw Python expression query must not crash FTS5 and must retrieve the post-mortem.
        hits = lib.retrieve(
            query="(remaining - item) / (capacity * 2)",
            track="bin_packing",
        )
        assert hits
        assert hits[0].skill_id == pm1.skill_id

        # Empty / punctuation-only queries return empty list safely.
        assert lib.retrieve(query='"" : * ( )', track="bin_packing") == []

        # Outcome tracking increments usage_count and hit_success_count.
        updated = lib.record_skill_outcome(pm1.skill_id, succeeded=True)
        assert updated.usage_count == pm2.usage_count + 1
        assert updated.hit_success_count == 1
        updated2 = lib.record_skill_outcome(pm1.skill_id, succeeded=False)
        assert updated2.usage_count == updated.usage_count + 1
        assert updated2.hit_success_count == 1
    finally:
        conn.close()
