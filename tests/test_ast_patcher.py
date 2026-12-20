"""Security and correctness tests for the strict allowlist AST gatekeeper & patcher."""

from __future__ import annotations

import pytest
from src.core.ast_patcher import ASTPatchError, apply_ast_diff, validate_ast
from src.core.schemas import ASTPatchOp


@pytest.mark.parametrize(
    "payload",
    [
        "import os\nx = 1\n",
        "from os import system\n",
        "from math import *\n",
        "from math import sqrt as s\n",
        "from . import helper\n",
        "getattr(__builtins__, 'op' + 'en')('secret.txt')\n",
        "x = getattr(1, 'real')\n",
        "setattr(1, 'x', 2)\n",
        "delattr(1, 'x')\n",
        "x = ().__class__.__mro__[1].__subclasses__()\n",
        "def f(a):\n    return a.__dict__\n",
        "def f(a):\n    return a._private\n",
        "def _hidden():\n    return 1\n",
        "breakpoint()\n",
        "globals()\n",
        "locals()\n",
        "vars()\n",
        "dir()\n",
        "type(1)\n",
        "eval('1+1')\n",
        "exec('x=1')\n",
        "open('foo.txt')\n",
        "__import__('os')\n",
        "def f():\n    while True:\n        pass\n",
        "f = lambda x: x + 1\n",
        "class Evil:\n    pass\n",
        "x = f'{1 + 1}'\n",
        "x = (y := 3)\n",
        "x = 9 ** 9 ** 9\n",
        "def f(x):\n    return x ** 100\n",
        "min = 10\n",
        "def f(x):\n    return x.bit_length()\n",
        "def f(x):\n    return 'a'.join(['b'])\n",
        "def f():\n    return (\n",
        "@staticmethod\ndef f():\n    return 1\n",
        "async def f():\n    return 1\n",
        "try:\n    x = 1\nexcept Exception:\n    x = 2\n",
    ],
)
def test_ast_gate_rejects_disallowed_and_bypass_payloads(payload: str) -> None:
    result = validate_ast(payload)
    assert not result.passed, f"Expected AST gate rejection for: {payload!r}"
    assert result.violations


def test_ast_gate_accepts_safe_allowlisted_heuristics() -> None:
    source = (
        "import math\n"
        "from math import sqrt\n\n"
        "def score_bin(item: float, remaining: float, capacity: float, "
        "step: int, total_bins: int) -> float:\n"
        "    slack = remaining - item\n"
        "    ratio = slack / capacity\n"
        "    bonus = sqrt(max(ratio, 0.0)) + math.log(total_bins + 1.0)\n"
        "    if slack == 0.0:\n"
        "        return 10.0\n"
        "    return round(abs(bonus) - min(ratio, 1.0) - float(step) * 0.001, 6)\n"
    )
    result = validate_ast(source)
    assert result.passed, f"Unexpected violations: {result.violations}"
    assert not result.violations
    assert result.node_count > 10


def test_ast_gate_rejects_oversized_source() -> None:
    huge = "x = 1\n" * 10_000
    result = validate_ast(huge)
    assert not result.passed
    assert result.violations[0].rule == "SOURCE_TOO_LARGE"


def test_apply_ast_diff_valid_operations() -> None:
    parent = (
        "def helper(x: float) -> float:\n"
        "    return x * 2.0\n\n"
        "def score_bin(item: float, remaining: float, capacity: float, "
        "step: int, total_bins: int) -> float:\n"
        "    return -(remaining - item)\n"
    )
    patched, diff = apply_ast_diff(
        parent,
        parent_candidate_id="parent_1",
        track="bin_packing",
        rationale="Normalize slack by capacity.",
        ops=[
            ASTPatchOp(
                op="replace_node",
                target_symbol="score_bin",
                new_code=(
                    "def score_bin(item: float, remaining: float, capacity: float, "
                    "step: int, total_bins: int) -> float:\n"
                    "    return 1.0 - ((remaining - item) / capacity)\n"
                ),
            ),
            ASTPatchOp(op="delete_node", target_symbol="helper"),
        ],
    )
    assert diff.ast_gate_passed
    assert not diff.ast_violations
    assert "def helper" not in patched
    assert "/ capacity" in patched
    assert diff.unified_diff.startswith("---")


def test_apply_ast_diff_insert_after_and_replace_snippet() -> None:
    parent = "def score_bin(a: float) -> float:\n    return a\n"
    patched, diff = apply_ast_diff(
        parent,
        parent_candidate_id="p2",
        track="bin_packing",
        ops=[
            ASTPatchOp(
                op="insert_after",
                target_symbol="score_bin",
                new_code="\ndef bonus(a: float) -> float:\n    return a + 1.0\n",
            )
        ],
    )
    assert diff.ast_gate_passed
    assert "def bonus" in patched

    patched2, diff2 = apply_ast_diff(
        patched,
        parent_candidate_id="p3",
        track="bin_packing",
        ops=[
            ASTPatchOp(
                op="replace_snippet",
                target_symbol="score_bin",
                line_start=2,
                line_end=2,
                new_code="    return a * 2.0",
            )
        ],
    )
    assert diff2.ast_gate_passed
    assert "return a * 2.0" in patched2


def test_apply_ast_diff_re_gates_full_patched_module() -> None:
    parent = (
        "def score_bin(item: float, remaining: float, capacity: float, "
        "step: int, total_bins: int) -> float:\n"
        "    return -(remaining - item)\n"
    )
    malicious_op = ASTPatchOp(
        op="replace_node",
        target_symbol="score_bin",
        new_code=(
            "def score_bin(item: float, remaining: float, capacity: float, "
            "step: int, total_bins: int) -> float:\n"
            "    return float(eval('1+1'))\n"
        ),
    )
    _, diff = apply_ast_diff(
        parent,
        parent_candidate_id="parent_safe",
        track="bin_packing",
        ops=[malicious_op],
        raise_on_violation=False,
    )
    assert not diff.ast_gate_passed
    assert any("FORBIDDEN_CALL" in msg for msg in diff.ast_violations)

    with pytest.raises(ASTPatchError, match="rejected by AST gate"):
        apply_ast_diff(
            parent,
            parent_candidate_id="parent_safe",
            track="bin_packing",
            ops=[malicious_op],
            raise_on_violation=True,
        )


def test_apply_ast_diff_rejects_overlap_and_missing_symbol() -> None:
    parent = "def f(x: int) -> int:\n    return x\n"
    with pytest.raises(ASTPatchError, match="not found"):
        apply_ast_diff(
            parent,
            parent_candidate_id="p",
            track="bin_packing",
            ops=[ASTPatchOp(op="delete_node", target_symbol="missing")],
        )

    with pytest.raises(ASTPatchError, match="Overlapping"):
        apply_ast_diff(
            parent,
            parent_candidate_id="p",
            track="bin_packing",
            ops=[
                ASTPatchOp(op="replace_node", target_symbol="f", new_code="def f(x): return 1"),
                ASTPatchOp(
                    op="replace_snippet",
                    target_symbol="f",
                    line_start=2,
                    line_end=2,
                    new_code="    return 2",
                ),
            ],
        )
