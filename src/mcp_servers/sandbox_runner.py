"""Minimal stdlib-only isolated runner executed inside subprocess and Docker sandboxes.

Runs zero third-party imports so `verievolve-sandbox:slim` stays pure `python:3.12-slim`.
Candidate evaluation (`mode='eval_candidate'`) never calls exec() or eval().
`mode='raw_exec'` exists solely for internal Layer 2 containment verification tests
and is never exposed by any public MCP tool.
"""

from __future__ import annotations

import ast
import json
import math
import sys
import time
from typing import Any

MAX_EVAL_STEPS = 256
MAX_RANGE_LEN = 64
EPS = 1e-9
_SAFE_MATH_FUNCS = frozenset(
    {
        "sqrt",
        "log",
        "log2",
        "log10",
        "exp",
        "fabs",
        "floor",
        "ceil",
        "pow",
        "sin",
        "cos",
        "tan",
        "atan",
        "tanh",
        "isfinite",
        "isinf",
        "isnan",
        "copysign",
        "hypot",
    }
)
_SAFE_MATH_ATTRS = _SAFE_MATH_FUNCS | frozenset({"pi", "e", "tau", "inf", "nan"})


def _assign_depth(n_wires: int, comparators: list[tuple[int, int]]) -> int:
    wire_ready = [0] * n_wires
    for i, j in comparators:
        if not (0 <= i < n_wires and 0 <= j < n_wires) or i == j:
            raise ValueError(f"Invalid comparator ({i}, {j}) for {n_wires} wires.")
        a, b = (i, j) if i < j else (j, i)
        layer = max(wire_ready[a], wire_ready[b]) + 1
        wire_ready[a] = layer
        wire_ready[b] = layer
    return max(wire_ready, default=0)


def _eval_sorting_network(source_code: str) -> dict[str, Any]:
    tree = ast.parse(source_code, mode="exec")
    n_wires: int | None = None
    comps: list[tuple[int, int]] | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "get_n_wires":
            for stmt in node.body:
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    val = ast.literal_eval(stmt.value)
                    if isinstance(val, int) and not isinstance(val, bool):
                        n_wires = val
        elif isinstance(node, ast.FunctionDef) and node.name == "get_comparators":
            for stmt in node.body:
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    raw = ast.literal_eval(stmt.value)
                    if isinstance(raw, list):
                        comps = [(int(p[0]), int(p[1])) for p in raw]
    if n_wires is None or comps is None:
        raise ValueError("Missing literal get_n_wires() or get_comparators() returns.")
    depth = _assign_depth(n_wires, comps)
    size = float(len(comps))
    return {
        "succeeded": True,
        "metrics": {"size": size, "depth": float(depth), "n_wires": float(n_wires)},
        "error_code": None,
        "error_message": None,
    }


def _eval_expr(node: ast.expr, env: dict[str, float | int | bool], steps: list[int]) -> Any:
    steps[0] += 1
    if steps[0] > MAX_EVAL_STEPS:
        raise RuntimeError(f"Exceeded step limit ({MAX_EVAL_STEPS}).")
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "math"
        and node.attr in _SAFE_MATH_ATTRS
    ):
        return getattr(math, node.attr)
    if isinstance(node, ast.UnaryOp):
        val = float(_eval_expr(node.operand, env, steps))
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        if isinstance(node.op, ast.Not):
            return not bool(val)
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(bool(_eval_expr(v, env, steps)) for v in node.values)
        if isinstance(node.op, ast.Or):
            return any(bool(_eval_expr(v, env, steps)) for v in node.values)
    if isinstance(node, ast.Compare):
        left = float(_eval_expr(node.left, env, steps))
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = float(_eval_expr(comp, env, steps))
            ok = (
                (isinstance(op, ast.Lt) and left < right)
                or (isinstance(op, ast.LtE) and left <= right)
                or (isinstance(op, ast.Gt) and left > right)
                or (isinstance(op, ast.GtE) and left >= right)
                or (isinstance(op, ast.Eq) and left == right)
                or (isinstance(op, ast.NotEq) and left != right)
            )
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        branch = node.body if bool(_eval_expr(node.test, env, steps)) else node.orelse
        return _eval_expr(branch, env, steps)
    if isinstance(node, ast.BinOp):
        left = float(_eval_expr(node.left, env, steps))
        right = float(_eval_expr(node.right, env, steps))
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.Pow):
            return float(left**right)
    if isinstance(node, ast.Call):
        args = [float(_eval_expr(a, env, steps)) for a in node.args]
        if isinstance(node.func, ast.Name):
            name = node.func.id
            if name == "abs" and len(args) == 1:
                return abs(args[0])
            if name == "min" and args:
                return min(args)
            if name == "max" and args:
                return max(args)
            if name == "float" and len(args) == 1:
                return float(args[0])
            if name == "int" and len(args) == 1:
                return int(args[0])
            if name == "round" and 1 <= len(args) <= 2:
                return float(round(args[0], int(args[1]) if len(args) == 2 else 0))
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "math"
            and node.func.attr in _SAFE_MATH_FUNCS
        ):
            fn = getattr(math, node.func.attr)
            return float(fn(*args))
    raise ValueError(f"Unsupported AST expression in sandbox runner: {type(node).__name__}")


def _eval_block(
    stmts: list[ast.stmt], env: dict[str, float | int | bool], steps: list[int]
) -> tuple[bool, float | None]:
    for stmt in stmts:
        steps[0] += 1
        if steps[0] > MAX_EVAL_STEPS:
            raise RuntimeError(f"Exceeded step limit ({MAX_EVAL_STEPS}).")
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            out = float(_eval_expr(stmt.value, env, steps))
            if not math.isfinite(out):
                raise ValueError(f"Non-finite score: {out}")
            return True, out
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            env[stmt.targets[0].id] = _eval_expr(stmt.value, env, steps)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value:
            env[stmt.target.id] = _eval_expr(stmt.value, env, steps)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            cur = float(env[stmt.target.id])
            rhs = float(_eval_expr(stmt.value, env, steps))
            if isinstance(stmt.op, ast.Add):
                env[stmt.target.id] = cur + rhs
            elif isinstance(stmt.op, ast.Sub):
                env[stmt.target.id] = cur - rhs
            elif isinstance(stmt.op, ast.Mult):
                env[stmt.target.id] = cur * rhs
            elif isinstance(stmt.op, ast.Div):
                env[stmt.target.id] = cur / rhs
            else:
                raise ValueError(f"Unsupported AugAssign: {type(stmt.op).__name__}")
        elif isinstance(stmt, ast.If):
            branch = stmt.body if bool(_eval_expr(stmt.test, env, steps)) else stmt.orelse
            ret, val = _eval_block(branch, env, steps)
            if ret:
                return True, val
        elif (
            isinstance(stmt, ast.For)
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.iter, ast.Call)
            and isinstance(stmt.iter.func, ast.Name)
            and stmt.iter.func.id == "range"
            and 1 <= len(stmt.iter.args) <= 3
        ):
            r_args = [int(_eval_expr(a, env, steps)) for a in stmt.iter.args]
            seq = range(*r_args)
            if len(seq) > MAX_RANGE_LEN:
                raise ValueError(f"Range length {len(seq)} > {MAX_RANGE_LEN}")
            for loop_v in seq:
                env[stmt.target.id] = loop_v
                ret, val = _eval_block(stmt.body, env, steps)
                if ret:
                    return True, val
        else:
            raise ValueError(f"Unsupported statement: {type(stmt).__name__}")
    return False, None


def _eval_bin_packing(
    source_code: str,
    capacity: float,
    workloads: dict[str, list[float]],
) -> dict[str, Any]:
    tree = ast.parse(source_code, mode="exec")
    func_node: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "score_bin":
            func_node = node
            break
    if func_node is None:
        raise ValueError("Missing score_bin function.")
    metrics: dict[str, float] = {}
    wastes: list[float] = []
    bins_list: list[float] = []
    t0 = time.perf_counter()
    for profile, trace in workloads.items():
        bins: list[list[float]] = []
        remaining: list[float] = []
        for item in trace:
            best_idx: int | None = None
            best_score = -math.inf
            total_bins = max(len(bins), 1)
            for idx, rem in enumerate(remaining):
                if item <= rem + EPS:
                    env: dict[str, float | int | bool] = {
                        "item": item,
                        "remaining": rem,
                        "capacity": capacity,
                        "step": idx,
                        "total_bins": total_bins,
                    }
                    steps = [0]
                    ret, val = _eval_block(func_node.body, env, steps)
                    if not ret or val is None:
                        raise ValueError("score_bin did not return a value.")
                    if best_idx is None or val > best_score:
                        best_idx = idx
                        best_score = val
            if best_idx is None:
                bins.append([item])
                remaining.append(max(0.0, capacity - item))
            else:
                bins[best_idx].append(item)
                remaining[best_idx] -= item
        num_bins = len(bins)
        total_cap = max(num_bins * capacity, EPS)
        waste_ratio = max(0.0, total_cap - sum(trace)) / total_cap if num_bins else 0.0
        metrics[f"{profile}_bins"] = float(num_bins)
        metrics[f"{profile}_waste_ratio"] = waste_ratio
        wastes.append(waste_ratio)
        bins_list.append(float(num_bins))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    metrics["mean_waste_ratio"] = sum(wastes) / len(wastes) if wastes else 0.0
    metrics["mean_bins_used"] = sum(bins_list) / len(bins_list) if bins_list else 0.0
    metrics["runtime_ms"] = elapsed_ms
    metrics["ast_size"] = float(sum(1 for _ in ast.walk(tree)))
    return {
        "succeeded": True,
        "metrics": metrics,
        "error_code": None,
        "error_message": None,
    }


def _run_raw_exec(source_code: str) -> dict[str, Any]:
    """Execute raw untrusted payload strictly for isolated Layer 2 containment tests."""
    namespace: dict[str, Any] = {"__name__": "__sandbox_probe__"}
    exec(compile(source_code, "<untrusted_probe>", "exec"), namespace, namespace)  # noqa: S102
    return {
        "succeeded": True,
        "metrics": {},
        "error_code": None,
        "error_message": None,
    }


def main() -> int:
    try:
        raw = sys.stdin.buffer.read(2 * 1024 * 1024)
        payload = json.loads(raw.decode("utf-8"))
        mode = str(payload.get("mode", "eval_candidate"))
        source_code = str(payload["source_code"])

        if mode == "raw_exec":
            result = _run_raw_exec(source_code)
        elif mode == "eval_candidate":
            track = str(payload["track"])
            if track == "sorting_networks":
                result = _eval_sorting_network(source_code)
            elif track == "bin_packing":
                capacity = float(payload.get("capacity", 100.0))
                workloads = {
                    str(k): [float(x) for x in v]
                    for k, v in dict(payload.get("workloads", {})).items()
                }
                result = _eval_bin_packing(source_code, capacity, workloads)
            else:
                raise ValueError(f"Unsupported track: {track}")
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        sys.stdout.write(json.dumps(result) + "\n")
        sys.stdout.flush()
        return 0
    except MemoryError as exc:
        out = {
            "succeeded": False,
            "metrics": {},
            "error_code": "MEMORY_LIMIT",
            "error_message": f"MemoryError: {exc}",
        }
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
        return 137
    except Exception as exc:
        out = {
            "succeeded": False,
            "metrics": {},
            "error_code": "RUNTIME_ERROR",
            "error_message": f"{type(exc).__name__}: {exc}",
        }
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
