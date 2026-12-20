"""Fast deterministic CI smoke test verifying B1-B5 ablations, --resume, plots, and report."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from benchmarks.plot_results import (
    aggregate_summary,
    generate_figures,
    load_records,
    write_paper_report,
)
from benchmarks.run_ablations import ALL_CONFIGS, ALL_TRACKS, run_suite


def _mock_ollama_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content.decode("utf-8"))
    prompt = str(body.get("prompt", ""))
    if "sorting_networks" in prompt:
        resp_obj: dict[str, object] = {
            "rationale": "Mock valid odd-even 6-wire sorting network.",
            "comparators": [
                [0, 1],
                [2, 3],
                [4, 5],
                [0, 2],
                [1, 3],
                [1, 2],
                [0, 4],
                [2, 4],
                [1, 5],
                [3, 5],
                [1, 2],
                [3, 4],
            ],
        }
    else:
        resp_obj = {
            "rationale": "Mock normalized best-fit.",
            "ops": [
                {
                    "op": "replace_node",
                    "target_symbol": "score_bin",
                    "new_code": (
                        "def score_bin(item: float, remaining: float, capacity: float, "
                        "step: int, total_bins: int) -> float:\n"
                        "    return 1.0 - ((remaining - item) / capacity)\n"
                    ),
                }
            ],
        }
    return httpx.Response(
        200,
        json={
            "model": "mock-ci",
            "response": json.dumps(resp_obj),
            "done": True,
            "prompt_eval_count": 64,
            "eval_count": 40,
        },
    )


async def test_ablations_b1_to_b5_resume_plots_and_report(tmp_path: Path) -> None:
    out_dir = tmp_path / "abl"
    transport = httpx.MockTransport(_mock_ollama_handler)

    first = await run_suite(
        output_dir=out_dir,
        model="mock-ci",
        configs=ALL_CONFIGS,
        tracks=ALL_TRACKS,
        seeds=(42,),
        generations=2,
        children_per_island=1,
        k_samples=2,
        max_llm_hook_calls=1,
        hypothesis_examples=15,
        resume=False,
        ollama_transport=transport,
    )
    assert len(first) == 10

    # Re-running with resume=True must add zero duplicate rows.
    second = await run_suite(
        output_dir=out_dir,
        model="mock-ci",
        configs=ALL_CONFIGS,
        tracks=ALL_TRACKS,
        seeds=(42,),
        generations=2,
        children_per_island=1,
        k_samples=2,
        max_llm_hook_calls=1,
        hypothesis_examples=15,
        resume=True,
        ollama_transport=transport,
    )
    assert len(second) == 0

    jsonl_path = out_dir / "ablations_results.jsonl"
    recs = load_records(jsonl_path)
    assert len(recs) == 10
    assert len({(r.config_id, r.track, r.seed) for r in recs}) == 10

    # Verify B3 used 0 LLM calls while B1/B2/B4/B5 stayed strictly serialized.
    for r in recs:
        if r.config_id == "B3":
            assert r.llm_calls == 0
        else:
            assert r.max_ollama_concurrency <= 1

    figs = generate_figures(recs, tmp_path / "figs")
    assert len(figs) == 6
    assert all(fp.is_file() and fp.stat().st_size > 1000 for fp in figs)

    summary = aggregate_summary(recs)
    report_path = tmp_path / "paper_report.md"
    write_paper_report(recs, summary, report_path)
    text = report_path.read_text(encoding="utf-8")
    assert "B1" in text and "B5" in text and "Track A" in text and "Track B" in text
