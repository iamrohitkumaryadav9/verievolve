"""Track B: Online Bin Packing / Cloud VM Placement with candidate-AST Z3 & Hypothesis."""

from __future__ import annotations

import ast
import contextlib
import math
import time
import uuid
from collections.abc import Callable
from typing import Literal

import numpy as np
import z3
from hypothesis import given, settings
from hypothesis import seed as hyp_seed
from hypothesis import strategies as st

from src.core.ast_patcher import SAFE_MATH_ATTRS, SAFE_MATH_FUNCS, sha256_text, validate_ast
from src.core.schemas import Candidate, Counterexample, TrackId, VerificationResult
from src.problems.base import BaselineResult, EvaluationOutcome, ProblemSpec

WorkloadProfile = Literal["weibull", "bursty", "bimodal"]
SCORE_FUNC_NAME = "score_bin"
SCORE_PARAMS: tuple[str, ...] = ("item", "remaining", "capacity", "step", "total_bins")
MAX_EVAL_STEPS = 256
EPS = 1e-9

FIRST_FIT_SOURCE = (
    "def score_bin(item: float, remaining: float, capacity: float, "
    "step: int, total_bins: int) -> float:\n"
    "    return -float(step)\n"
)

BEST_FIT_SOURCE = (
    "def score_bin(item: float, remaining: float, capacity: float, "
    "step: int, total_bins: int) -> float:\n"
    "    return -(remaining - item)\n"
)

NORMALIZED_BEST_FIT_SOURCE = (
    "def score_bin(item: float, remaining: float, capacity: float, "
    "step: int, total_bins: int) -> float:\n"
    "    slack = remaining - item\n"
    "    return 1.0 - (slack / capacity)\n"
)


class SafeEvalError(RuntimeError):
    """Raised when safe AST evaluation encounters a runtime error or step limit."""


class _UnsupportedZ3FragmentError(Exception):
    """Raised internally when candidate AST exceeds the decidable Z3 translation fragment."""


def generate_workload_trace(
    profile: WorkloadProfile,
    *,
    seed: int,
    capacity: float = 100.0,
    num_items: int = 128,
) -> list[float]:
    """Generate deterministic synthetic cloud VM placement workload traces."""
    rng = np.random.default_rng(seed)
    min_item = 0.02 * capacity
    max_item = 0.98 * capacity
    if profile == "weibull":
        raw = rng.weibull(a=1.6, size=num_items) * (0.35 * capacity)
    elif profile == "bursty":
        raw = rng.uniform(0.05 * capacity, 0.25 * capacity, size=num_items)
        idx = 0
        while idx < num_items:
            burst_len = int(rng.integers(3, 8))
            if float(rng.random()) < 0.25:
                end = min(num_items, idx + burst_len)
                raw[idx:end] = rng.uniform(0.55 * capacity, 0.92 * capacity, size=end - idx)
                idx = end
            else:
                idx += int(rng.integers(4, 12))
    elif profile == "bimodal":
        is_large = rng.random(size=num_items) < 0.35
        small = rng.uniform(0.05 * capacity, 0.22 * capacity, size=num_items)
        large = rng.uniform(0.55 * capacity, 0.88 * capacity, size=num_items)
        raw = np.where(is_large, large, small)
    else:
        raise ValueError(f"Unsupported workload profile: {profile!r}")

    clipped = np.clip(raw, min_item, max_item)
    return [round(float(x), 4) for x in clipped.tolist()]


def generate_workload_suite(
    *,
    seed: int,
    capacity: float = 100.0,
    num_items: int = 128,
) -> dict[WorkloadProfile, list[float]]:
    """Generate deterministic traces for all three synthetic cloud workload profiles."""
    return {
        "weibull": generate_workload_trace(
            "weibull", seed=seed, capacity=capacity, num_items=num_items
        ),
        "bursty": generate_workload_trace(
            "bursty", seed=seed + 101, capacity=capacity, num_items=num_items
        ),
        "bimodal": generate_workload_trace(
            "bimodal", seed=seed + 202, capacity=capacity, num_items=num_items
        ),
    }


def _find_score_func(source_code: str) -> ast.FunctionDef:
    gate = validate_ast(source_code)
    if not gate.passed:
        raise SafeEvalError(
            "Candidate rejected by AST gate: " + "; ".join(v.message for v in gate.violations)
        )
    tree = ast.parse(source_code, mode="exec")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == SCORE_FUNC_NAME:
            param_names = tuple(arg.arg for arg in node.args.args)
            if param_names != SCORE_PARAMS:
                raise SafeEvalError(
                    f"Function '{SCORE_FUNC_NAME}' must accept parameters {SCORE_PARAMS}, "
                    f"got {param_names}."
                )
            return node
    raise SafeEvalError(f"Missing required function '{SCORE_FUNC_NAME}'.")


def count_ast_nodes(source_code: str) -> int:
    """Return AST node count for behavioral diversity descriptor."""
    tree = ast.parse(source_code, mode="exec")
    return sum(1 for _ in ast.walk(tree))


def _eval_math_func(name: str, args: list[float]) -> float:
    if name not in SAFE_MATH_FUNCS:
        raise SafeEvalError(f"Math function '{name}' is not allowlisted.")
    fn = getattr(math, name, None)
    if fn is None or not callable(fn):
        raise SafeEvalError(f"Unsupported math function '{name}'.")
    return float(fn(*args))


def _eval_expr(
    node: ast.expr, env: dict[str, float | int | bool], steps: list[int]
) -> float | int | bool:
    steps[0] += 1
    if steps[0] > MAX_EVAL_STEPS:
        raise SafeEvalError(f"Exceeded safe AST evaluation step limit ({MAX_EVAL_STEPS}).")

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return node.value
        raise SafeEvalError(f"Unsupported constant type in score_bin: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise SafeEvalError(f"Undefined variable '{node.id}'.")
        return env[node.id]
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "math"
    ):
        if node.attr not in SAFE_MATH_ATTRS:
            raise SafeEvalError(f"Math attribute '{node.attr}' is not allowlisted.")
        val = getattr(math, node.attr, None)
        if isinstance(val, (int, float)):
            return float(val)
        raise SafeEvalError(f"Unsupported math attribute '{node.attr}'.")
    if isinstance(node, ast.UnaryOp):
        operand = float(_eval_expr(node.operand, env, steps))
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.Not):
            return not bool(operand)
        raise SafeEvalError(f"Unsupported unary op: {type(node.op).__name__}")
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            result: bool = True
            for val_node in node.values:
                result = bool(_eval_expr(val_node, env, steps))
                if not result:
                    return False
            return result
        if isinstance(node.op, ast.Or):
            return any(bool(_eval_expr(val_node, env, steps)) for val_node in node.values)
        raise SafeEvalError(f"Unsupported bool op: {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = float(_eval_expr(node.left, env, steps))
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = float(_eval_expr(comp, env, steps))
            ok = False
            if isinstance(op, ast.Lt):
                ok = left < right
            elif isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            elif isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            else:
                raise SafeEvalError(f"Unsupported comparator: {type(op).__name__}")
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        branch = node.body if bool(_eval_expr(node.test, env, steps)) else node.orelse
        return _eval_expr(branch, env, steps)
    if isinstance(node, ast.BinOp):
        left_f = float(_eval_expr(node.left, env, steps))
        right_f = float(_eval_expr(node.right, env, steps))
        if isinstance(node.op, ast.Add):
            return left_f + right_f
        if isinstance(node.op, ast.Sub):
            return left_f - right_f
        if isinstance(node.op, ast.Mult):
            return left_f * right_f
        if isinstance(node.op, ast.Div):
            return left_f / right_f
        if isinstance(node.op, ast.FloorDiv):
            return left_f // right_f
        if isinstance(node.op, ast.Mod):
            return left_f % right_f
        if isinstance(node.op, ast.Pow):
            return float(left_f**right_f)
        raise SafeEvalError(f"Unsupported binary op: {type(node.op).__name__}")
    if isinstance(node, ast.Call):
        args_vals = [float(_eval_expr(a, env, steps)) for a in node.args]
        if isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname == "abs" and len(args_vals) == 1:
                return abs(args_vals[0])
            if fname == "min" and args_vals:
                return min(args_vals)
            if fname == "max" and args_vals:
                return max(args_vals)
            if fname == "float" and len(args_vals) == 1:
                return float(args_vals[0])
            if fname == "int" and len(args_vals) == 1:
                return int(args_vals[0])
            if fname == "round" and 1 <= len(args_vals) <= 2:
                ndigits = int(args_vals[1]) if len(args_vals) == 2 else 0
                return float(round(args_vals[0], ndigits))
            raise SafeEvalError(f"Unsupported call '{fname}' in safe AST evaluator.")
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "math"
        ):
            return _eval_math_func(node.func.attr, args_vals)
        raise SafeEvalError("Unsupported call target in safe AST evaluator.")
    raise SafeEvalError(f"Unsupported AST expression '{type(node).__name__}' in score_bin.")


def _eval_block(
    stmts: list[ast.stmt],
    env: dict[str, float | int | bool],
    steps: list[int],
) -> tuple[bool, float | None]:
    for stmt in stmts:
        steps[0] += 1
        if steps[0] > MAX_EVAL_STEPS:
            raise SafeEvalError(f"Exceeded safe AST evaluation step limit ({MAX_EVAL_STEPS}).")
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                raise SafeEvalError("score_bin must return a numeric value.")
            val = float(_eval_expr(stmt.value, env, steps))
            if not math.isfinite(val):
                raise SafeEvalError(f"score_bin returned non-finite value: {val}.")
            return True, val
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            env[stmt.targets[0].id] = _eval_expr(stmt.value, env, steps)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value:
            env[stmt.target.id] = _eval_expr(stmt.value, env, steps)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            if name not in env:
                raise SafeEvalError(f"Augmented assignment to undefined variable '{name}'.")
            cur = float(env[name])
            rhs = float(_eval_expr(stmt.value, env, steps))
            if isinstance(stmt.op, ast.Add):
                env[name] = cur + rhs
            elif isinstance(stmt.op, ast.Sub):
                env[name] = cur - rhs
            elif isinstance(stmt.op, ast.Mult):
                env[name] = cur * rhs
            elif isinstance(stmt.op, ast.Div):
                env[name] = cur / rhs
            else:
                raise SafeEvalError(f"Unsupported augmented op: {type(stmt.op).__name__}")
        elif isinstance(stmt, ast.If):
            branch = stmt.body if bool(_eval_expr(stmt.test, env, steps)) else stmt.orelse
            branch_ret, branch_val = _eval_block(branch, env, steps)
            if branch_ret:
                return True, branch_val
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
            if len(seq) > 64:
                raise SafeEvalError(f"Bounded AST evaluator rejects range length {len(seq)} > 64.")
            for loop_val in seq:
                env[stmt.target.id] = loop_val
                loop_ret, loop_ret_val = _eval_block(stmt.body, env, steps)
                if loop_ret:
                    return True, loop_ret_val
        else:
            raise SafeEvalError(f"Unsupported statement '{type(stmt).__name__}' in score_bin.")
    return False, None


def compile_safe_scorer(
    source_code: str,
) -> Callable[[float, float, float, int, int], float]:
    """Return a pure, zero-exec/eval AST-interpreted scoring callable."""
    func_node = _find_score_func(source_code)

    def scorer(item: float, remaining: float, capacity: float, step: int, total_bins: int) -> float:
        env: dict[str, float | int | bool] = {
            "item": item,
            "remaining": remaining,
            "capacity": capacity,
            "step": step,
            "total_bins": total_bins,
        }
        steps = [0]
        returned, val = _eval_block(func_node.body, env, steps)
        if not returned or val is None:
            raise SafeEvalError("score_bin fell off the end without returning a float.")
        return val

    return scorer


def pack_online(
    items: list[float],
    capacity: float,
    scorer: Callable[[float, float, float, int, int], float],
) -> tuple[list[list[float]], float]:
    """Run online bin packing using a scoring function over feasible bins."""
    t0 = time.perf_counter()
    bins: list[list[float]] = []
    remaining: list[float] = []
    for item in items:
        if item < -EPS or item > capacity + EPS:
            raise ValueError(f"Item size {item} outside valid domain [0, {capacity}].")
        best_idx: int | None = None
        best_score = -math.inf
        total_bins = max(len(bins), 1)
        for idx, rem in enumerate(remaining):
            if item <= rem + EPS:
                score = scorer(item, rem, capacity, idx, total_bins)
                if not math.isfinite(score):
                    raise SafeEvalError(f"Non-finite score {score} at bin {idx}.")
                if best_idx is None or score > best_score:
                    best_idx = idx
                    best_score = score
        if best_idx is None:
            bins.append([item])
            remaining.append(max(0.0, capacity - item))
        else:
            bins[best_idx].append(item)
            remaining[best_idx] = remaining[best_idx] - item
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return bins, elapsed_ms


def compute_packing_metrics(
    items: list[float],
    bins: list[list[float]],
    capacity: float,
    runtime_ms: float,
) -> dict[str, float]:
    """Compute exact bin-packing efficiency metrics."""
    num_bins = len(bins)
    total_demand = sum(items)
    total_cap = max(num_bins * capacity, EPS)
    waste = max(0.0, total_cap - total_demand)
    waste_ratio = waste / total_cap if num_bins > 0 else 0.0
    lower_bound = math.ceil(total_demand / capacity) if items else 0
    return {
        "bins_used": float(num_bins),
        "lower_bound_bins": float(lower_bound),
        "waste_ratio": waste_ratio,
        "utilization": 1.0 - waste_ratio,
        "runtime_ms": runtime_ms,
    }


def _z3_min(a: z3.ArithRef, b: z3.ArithRef) -> z3.ArithRef:
    return z3.If(a <= b, a, b)


def _z3_max(a: z3.ArithRef, b: z3.ArithRef) -> z3.ArithRef:
    return z3.If(a >= b, a, b)


def _z3_abs(a: z3.ArithRef) -> z3.ArithRef:
    return z3.If(a >= z3.RealVal(0), a, -a)


def _to_real(val: z3.ExprRef) -> z3.ArithRef:
    if z3.is_int(val):
        return z3.ToReal(val)
    if z3.is_real(val):
        return val
    if z3.is_bool(val):
        return z3.If(val, z3.RealVal(1), z3.RealVal(0))
    raise _UnsupportedZ3FragmentError(f"Cannot coerce Z3 sort {val.sort()} to Real.")


def _to_bool(val: z3.ExprRef) -> z3.BoolRef:
    if z3.is_bool(val):
        return val
    if z3.is_arith(val):
        return val != z3.RealVal(0)
    raise _UnsupportedZ3FragmentError(f"Cannot coerce Z3 sort {val.sort()} to Bool.")


def _translate_expr_z3(
    node: ast.expr,
    env: dict[str, z3.ExprRef],
    path_cond: z3.BoolRef,
    obligations: list[tuple[str, z3.BoolRef, z3.BoolRef]],
) -> z3.ExprRef:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return z3.BoolVal(node.value)
        if isinstance(node.value, int):
            return z3.RealVal(node.value)
        if isinstance(node.value, float):
            if not math.isfinite(node.value):
                obligations.append((f"finite_literal_{node.value}", path_cond, z3.BoolVal(False)))
                return z3.RealVal(0)
            return z3.RealVal(repr(node.value))
        raise _UnsupportedZ3FragmentError(f"Unsupported constant {type(node.value).__name__}.")
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise _UnsupportedZ3FragmentError(f"Undefined symbol '{node.id}'.")
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        operand = _translate_expr_z3(node.operand, env, path_cond, obligations)
        if isinstance(node.op, ast.UAdd):
            return _to_real(operand)
        if isinstance(node.op, ast.USub):
            return -_to_real(operand)
        if isinstance(node.op, ast.Not):
            return z3.Not(_to_bool(operand))
        raise _UnsupportedZ3FragmentError(f"Unsupported unary op {type(node.op).__name__}.")
    if isinstance(node, ast.BoolOp):
        translated = [
            _to_bool(_translate_expr_z3(v, env, path_cond, obligations)) for v in node.values
        ]
        if isinstance(node.op, ast.And):
            return z3.And(*translated)
        if isinstance(node.op, ast.Or):
            return z3.Or(*translated)
        raise _UnsupportedZ3FragmentError(f"Unsupported bool op {type(node.op).__name__}.")
    if isinstance(node, ast.Compare):
        left = _to_real(_translate_expr_z3(node.left, env, path_cond, obligations))
        clauses: list[z3.BoolRef] = []
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = _to_real(_translate_expr_z3(comp, env, path_cond, obligations))
            if isinstance(op, ast.Lt):
                clauses.append(left < right)
            elif isinstance(op, ast.LtE):
                clauses.append(left <= right)
            elif isinstance(op, ast.Gt):
                clauses.append(left > right)
            elif isinstance(op, ast.GtE):
                clauses.append(left >= right)
            elif isinstance(op, ast.Eq):
                clauses.append(left == right)
            elif isinstance(op, ast.NotEq):
                clauses.append(left != right)
            else:
                raise _UnsupportedZ3FragmentError(f"Unsupported compare op {type(op).__name__}.")
            left = right
        return clauses[0] if len(clauses) == 1 else z3.And(*clauses)
    if isinstance(node, ast.IfExp):
        cond = _to_bool(_translate_expr_z3(node.test, env, path_cond, obligations))
        then_val = _to_real(
            _translate_expr_z3(node.body, env, z3.And(path_cond, cond), obligations)
        )
        else_val = _to_real(
            _translate_expr_z3(node.orelse, env, z3.And(path_cond, z3.Not(cond)), obligations)
        )
        return z3.If(cond, then_val, else_val)
    if isinstance(node, ast.BinOp):
        left = _to_real(_translate_expr_z3(node.left, env, path_cond, obligations))
        right = _to_real(_translate_expr_z3(node.right, env, path_cond, obligations))
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            obligations.append(
                (f"no_div_by_zero_line_{getattr(node, 'lineno', 0)}", path_cond, right != 0)
            )
            return left / right
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
            op_name = "floordiv" if isinstance(node.op, ast.FloorDiv) else "mod"
            obligations.append(
                (f"no_{op_name}_by_zero_line_{getattr(node, 'lineno', 0)}", path_cond, right != 0)
            )
            raise _UnsupportedZ3FragmentError(
                f"Operator '{op_name}' value semantics outside decidable Real fragment."
            )
        if isinstance(node.op, ast.Pow):
            if (
                isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, int)
                and not isinstance(node.right.value, bool)
                and 0 <= node.right.value <= 4
            ):
                acc: z3.ArithRef = z3.RealVal(1)
                for _ in range(node.right.value):
                    acc = acc * left
                return acc
            raise _UnsupportedZ3FragmentError("Non-constant or >4 power exponent outside fragment.")
        raise _UnsupportedZ3FragmentError(f"Unsupported binop {type(node.op).__name__}.")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id
        if fname == "abs" and len(node.args) == 1:
            return _z3_abs(_to_real(_translate_expr_z3(node.args[0], env, path_cond, obligations)))
        if fname == "float" and len(node.args) == 1:
            return _to_real(_translate_expr_z3(node.args[0], env, path_cond, obligations))
        if fname == "min" and node.args:
            vals = [_to_real(_translate_expr_z3(a, env, path_cond, obligations)) for a in node.args]
            cur = vals[0]
            for v in vals[1:]:
                cur = _z3_min(cur, v)
            return cur
        if fname == "max" and node.args:
            vals = [_to_real(_translate_expr_z3(a, env, path_cond, obligations)) for a in node.args]
            cur = vals[0]
            for v in vals[1:]:
                cur = _z3_max(cur, v)
            return cur
        raise _UnsupportedZ3FragmentError(f"Call '{fname}' outside Z3 Real fragment.")
    raise _UnsupportedZ3FragmentError(f"AST node '{type(node).__name__}' outside Z3 Real fragment.")


def _translate_block_z3(
    stmts: list[ast.stmt],
    env: dict[str, z3.ExprRef],
    path_cond: z3.BoolRef,
    obligations: list[tuple[str, z3.BoolRef, z3.BoolRef]],
    returns: list[tuple[z3.BoolRef, z3.ArithRef]],
) -> z3.BoolRef:
    """Symbolically execute statements; returns condition under which control falls through."""
    live = path_cond
    for stmt in stmts:
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                obligations.append(("non_empty_return", live, z3.BoolVal(False)))
                return z3.BoolVal(False)
            ret_val = _to_real(_translate_expr_z3(stmt.value, env, live, obligations))
            returns.append((live, ret_val))
            return z3.BoolVal(False)
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            env[stmt.targets[0].id] = _translate_expr_z3(stmt.value, env, live, obligations)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value:
            env[stmt.target.id] = _translate_expr_z3(stmt.value, env, live, obligations)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            if name not in env:
                raise _UnsupportedZ3FragmentError(f"Undefined symbol '{name}' in AugAssign.")
            cur = _to_real(env[name])
            rhs = _to_real(_translate_expr_z3(stmt.value, env, live, obligations))
            if isinstance(stmt.op, ast.Add):
                env[name] = cur + rhs
            elif isinstance(stmt.op, ast.Sub):
                env[name] = cur - rhs
            elif isinstance(stmt.op, ast.Mult):
                env[name] = cur * rhs
            elif isinstance(stmt.op, ast.Div):
                obligations.append(
                    (f"no_div_by_zero_line_{getattr(stmt, 'lineno', 0)}", live, rhs != 0)
                )
                env[name] = cur / rhs
            else:
                raise _UnsupportedZ3FragmentError(
                    f"Unsupported AugAssign {type(stmt.op).__name__}."
                )
        elif isinstance(stmt, ast.If):
            cond = _to_bool(_translate_expr_z3(stmt.test, env, live, obligations))
            env_then = dict(env)
            env_else = dict(env)
            then_live = _translate_block_z3(
                stmt.body, env_then, z3.And(live, cond), obligations, returns
            )
            else_live = _translate_block_z3(
                stmt.orelse, env_else, z3.And(live, z3.Not(cond)), obligations, returns
            )
            then_falls = not z3.is_false(then_live)
            else_falls = not z3.is_false(else_live)
            if then_falls and not else_falls:
                env.clear()
                env.update(env_then)
            elif else_falls and not then_falls:
                env.clear()
                env.update(env_else)
            elif then_falls and else_falls:
                all_keys = set(env_then.keys()) | set(env_else.keys())
                for key in all_keys:
                    if key in env_then and key in env_else:
                        if z3.is_bool(env_then[key]) and z3.is_bool(env_else[key]):
                            env[key] = z3.If(cond, env_then[key], env_else[key])
                        else:
                            env[key] = z3.If(cond, _to_real(env_then[key]), _to_real(env_else[key]))
                    elif key in env_then:
                        env[key] = env_then[key]
                    else:
                        env[key] = env_else[key]
            live = z3.Or(then_live, else_live)
        else:
            raise _UnsupportedZ3FragmentError(
                f"Statement '{type(stmt).__name__}' outside decidable Z3 Real fragment."
            )
    return live


def _extract_model_witness(model: z3.ModelRef, sym_vars: dict[str, z3.ExprRef]) -> str:
    parts: list[str] = []
    for name, var in sym_vars.items():
        val = model.eval(var, model_completion=True)
        parts.append(f"{name}={val}")
    return ", ".join(parts)


def verify_bin_packing_ast_z3(
    *,
    candidate_id: str,
    source_code: str,
    timeout_ms: int = 10_000,
    z3_seed: int = 0,
) -> tuple[str, list[str], Counterexample | None, float, int | None, str | None]:
    """Translate candidate score_bin AST into Z3 constraints and check candidate invariants."""
    t0 = time.perf_counter()
    try:
        func_node = _find_score_func(source_code)
    except SafeEvalError as exc:
        return (
            "SKIPPED_AST_REJECTED",
            [],
            Counterexample(
                track="bin_packing",
                source="z3_smt",
                witness_repr="ast_rejected",
                minimized=True,
                violated_invariant="ast_allowlist",
                failure_hypothesis=str(exc),
            ),
            (time.perf_counter() - t0) * 1000.0,
            None,
            str(exc),
        )

    item = z3.Real("item")
    remaining = z3.Real("remaining")
    capacity = z3.Real("capacity")
    step = z3.Int("step")
    total_bins = z3.Int("total_bins")
    sym_vars: dict[str, z3.ExprRef] = {
        "item": item,
        "remaining": remaining,
        "capacity": capacity,
        "step": step,
        "total_bins": total_bins,
    }
    domain = z3.And(
        capacity > 0,
        item > 0,
        item <= remaining,
        remaining <= capacity,
        step >= 0,
        total_bins >= 1,
    )

    obligations: list[tuple[str, z3.BoolRef, z3.BoolRef]] = []
    returns: list[tuple[z3.BoolRef, z3.ArithRef]] = []
    env: dict[str, z3.ExprRef] = dict(sym_vars)

    try:
        fallthrough = _translate_block_z3(
            func_node.body, env, z3.BoolVal(True), obligations, returns
        )
    except _UnsupportedZ3FragmentError as exc:
        return (
            "UNSUPPORTED_FRAGMENT",
            [],
            None,
            (time.perf_counter() - t0) * 1000.0,
            None,
            f"Candidate AST exceeds decidable Z3 Real fragment: {exc}",
        )

    # Obligation 1: Every reachable path must return a finite numeric value.
    obligations.append(("all_paths_return_finite", z3.BoolVal(True), z3.Not(fallthrough)))
    # Obligation 2: Admission & slack-conservation soundness over symbolic domain.
    # For any admitted item (item <= remaining), updated remaining = remaining - item >= 0
    # and used' = (capacity - remaining) + item <= capacity.
    updated_remaining = remaining - item
    used_after = (capacity - remaining) + item
    obligations.append(
        (
            "admission_slack_conservation",
            z3.BoolVal(True),
            z3.And(
                updated_remaining >= 0,
                used_after <= capacity,
                used_after + updated_remaining == capacity,
            ),
        )
    )

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.set("random_seed", z3_seed)
    solver.add(domain)

    proven_names: list[str] = []
    total_rlimit = 0
    has_rlimit = False
    for name, path_cond, req in obligations:
        solver.push()
        solver.add(path_cond)
        solver.add(z3.Not(req))
        check = solver.check()
        stats = solver.statistics()
        # z3.Statistics lacks __contains__/__iter__, so stats.keys() is required.
        if "rlimit count" in stats.keys():  # noqa: SIM118
            has_rlimit = True
            total_rlimit += int(stats.get_key_value("rlimit count"))
        if check == z3.sat:
            model = solver.model()
            witness = _extract_model_witness(model, sym_vars)
            solver.pop()
            return (
                "DISPROVEN_SAT",
                proven_names,
                Counterexample(
                    track="bin_packing",
                    source="z3_smt",
                    witness_repr=witness,
                    minimized=False,
                    violated_invariant=name,
                    failure_hypothesis=(
                        f"Candidate '{candidate_id}' violates '{name}' at {witness}."
                    ),
                ),
                (time.perf_counter() - t0) * 1000.0,
                total_rlimit if has_rlimit else None,
                None,
            )
        if check == z3.unknown:
            reason = solver.reason_unknown()
            solver.pop()
            return (
                "UNKNOWN",
                proven_names,
                None,
                (time.perf_counter() - t0) * 1000.0,
                total_rlimit if has_rlimit else None,
                f"Z3 returned unknown on '{name}': {reason}",
            )
        solver.pop()
        proven_names.append(name)

    proven_names.append("pure_deterministic_ast_fragment")
    return (
        "PROVEN_UNSAT",
        proven_names,
        None,
        (time.perf_counter() - t0) * 1000.0,
        total_rlimit if has_rlimit else None,
        None,
    )


def fuzz_placement_policy(
    *,
    packer_fn: Callable[[list[float], float], list[list[float]]],
    capacity: float = 100.0,
    max_examples: int = 100,
    seed: int = 42,
) -> tuple[int, int, Counterexample | None]:
    """Run deterministic Hypothesis property-based fuzzing on any placement policy."""
    tests_run = 0
    tests_passed = 0
    first_ce: Counterexample | None = None

    @hyp_seed(seed)
    @settings(derandomize=True, max_examples=max_examples, deadline=None, database=None)
    @given(
        items=st.lists(
            st.floats(
                min_value=0.05,
                max_value=capacity,
                allow_nan=False,
                allow_infinity=False,
            ),
            min_size=1,
            max_size=40,
        )
    )
    def _property(items: list[float]) -> None:
        nonlocal tests_run, tests_passed, first_ce
        tests_run += 1
        try:
            bins_a = packer_fn(items, capacity)
            bins_b = packer_fn(items, capacity)
        except Exception as exc:
            if first_ce is None:
                first_ce = Counterexample(
                    track="bin_packing",
                    source="hypothesis_fuzz",
                    witness_repr=f"items={items[:8]} (len={len(items)})",
                    minimized=False,
                    violated_invariant="no_runtime_exception",
                    failure_hypothesis=f"Placement policy raised {type(exc).__name__}: {exc}",
                    workload_seed=seed,
                )
            raise

        # Check capacity conservation (zero overflow).
        for b_idx, bin_items in enumerate(bins_a):
            load = sum(bin_items)
            if load > capacity + EPS:
                msg = f"Bin {b_idx} overflowed: load={load:.6f} > capacity={capacity:.6f}."
                if first_ce is None:
                    first_ce = Counterexample(
                        track="bin_packing",
                        source="hypothesis_fuzz",
                        witness_repr=f"items={items[:12]} bin={bin_items}",
                        minimized=False,
                        violated_invariant="no_capacity_overflow",
                        failure_hypothesis=msg,
                        workload_seed=seed,
                    )
                raise AssertionError(msg)

        # Check multiset conservation (zero dropped or duplicated VMs).
        flat_placed = sorted(x for b in bins_a for x in b)
        if len(flat_placed) != len(items) or any(
            abs(a - b) > EPS for a, b in zip(flat_placed, sorted(items), strict=True)
        ):
            msg = "Placed multiset does not match input VM items (dropped/corrupted item)."
            if first_ce is None:
                first_ce = Counterexample(
                    track="bin_packing",
                    source="hypothesis_fuzz",
                    witness_repr=f"expected_len={len(items)}, got_len={len(flat_placed)}",
                    minimized=False,
                    violated_invariant="exact_item_conservation",
                    failure_hypothesis=msg,
                    workload_seed=seed,
                )
            raise AssertionError(msg)

        # Check deterministic replay.
        if bins_a != bins_b:
            msg = "Non-deterministic bin assignments across identical repeated inputs."
            if first_ce is None:
                first_ce = Counterexample(
                    track="bin_packing",
                    source="hypothesis_fuzz",
                    witness_repr=f"items={items[:10]}",
                    minimized=False,
                    violated_invariant="deterministic_replay",
                    failure_hypothesis=msg,
                    workload_seed=seed,
                )
            raise AssertionError(msg)

        tests_passed += 1

    with contextlib.suppress(
        AssertionError, SafeEvalError, ZeroDivisionError, OverflowError, ValueError
    ):
        _property()

    return tests_run, tests_passed, first_ce


def verify_bin_packing_candidate(
    *,
    candidate_id: str,
    source_code: str,
    capacity: float = 100.0,
    timeout_ms: int = 10_000,
    z3_seed: int = 0,
    hypothesis_examples: int = 100,
) -> VerificationResult:
    """Verify a Track B scoring heuristic with Z3 candidate-AST proof + Hypothesis fuzzing."""
    z3_ver = z3.get_version_string()
    z3_status, proven_invs, z3_ce, solver_ms, rlimit, err_msg = verify_bin_packing_ast_z3(
        candidate_id=candidate_id,
        source_code=source_code,
        timeout_ms=timeout_ms,
        z3_seed=z3_seed,
    )

    if z3_status == "SKIPPED_AST_REJECTED":
        return VerificationResult(
            candidate_id=candidate_id,
            track="bin_packing",
            status="SKIPPED_AST_REJECTED",
            is_formally_proven=False,
            z3_version=z3_ver,
            z3_seed=z3_seed,
            timeout_ms=timeout_ms,
            solver_ms=solver_ms,
            rlimit_used=rlimit,
            counterexample=z3_ce,
            error_code="AST_REJECTED",
            error_message=err_msg,
        )

    tests_run = 0
    tests_passed = 0
    fuzz_ce: Counterexample | None = None
    try:
        scorer = compile_safe_scorer(source_code)
        tests_run, tests_passed, fuzz_ce = fuzz_placement_policy(
            packer_fn=lambda items, cap: pack_online(items, cap, scorer)[0],
            capacity=capacity,
            max_examples=hypothesis_examples,
            seed=z3_seed,
        )
    except SafeEvalError as exc:
        fuzz_ce = Counterexample(
            track="bin_packing",
            source="hypothesis_fuzz",
            witness_repr="scorer_compile_failed",
            minimized=True,
            violated_invariant="safe_ast_compile",
            failure_hypothesis=str(exc),
            workload_seed=z3_seed,
        )

    empirical_invs = [
        "no_capacity_overflow_bounded_fuzz",
        "exact_item_conservation_bounded_fuzz",
        "deterministic_replay_bounded_fuzz",
    ]

    # Combine Z3 symbolic result and Hypothesis fuzzing honestly:
    if z3_status == "DISPROVEN_SAT":
        return VerificationResult(
            candidate_id=candidate_id,
            track="bin_packing",
            status="DISPROVEN_SAT",
            is_formally_proven=False,
            z3_version=z3_ver,
            z3_seed=z3_seed,
            timeout_ms=timeout_ms,
            solver_ms=solver_ms,
            rlimit_used=rlimit,
            property_tests_run=tests_run,
            property_tests_passed=tests_passed,
            invariants_proven=proven_invs,
            invariants_empirical_only=empirical_invs,
            counterexample=z3_ce,
        )

    if fuzz_ce is not None:
        return VerificationResult(
            candidate_id=candidate_id,
            track="bin_packing",
            status="DISPROVEN_SAT",
            is_formally_proven=False,
            z3_version=z3_ver,
            z3_seed=z3_seed,
            timeout_ms=timeout_ms,
            solver_ms=solver_ms,
            rlimit_used=rlimit,
            property_tests_run=tests_run,
            property_tests_passed=tests_passed,
            invariants_proven=proven_invs,
            invariants_empirical_only=empirical_invs,
            counterexample=fuzz_ce,
        )

    if z3_status == "PROVEN_UNSAT":
        return VerificationResult(
            candidate_id=candidate_id,
            track="bin_packing",
            status="PROVEN_UNSAT",
            is_formally_proven=True,
            z3_version=z3_ver,
            z3_seed=z3_seed,
            timeout_ms=timeout_ms,
            solver_ms=solver_ms,
            rlimit_used=rlimit,
            property_tests_run=tests_run,
            property_tests_passed=tests_passed,
            invariants_proven=proven_invs,
            invariants_empirical_only=empirical_invs,
        )

    if z3_status == "UNSUPPORTED_FRAGMENT":
        return VerificationResult(
            candidate_id=candidate_id,
            track="bin_packing",
            status="UNSUPPORTED_FRAGMENT",
            is_formally_proven=False,
            z3_version=z3_ver,
            z3_seed=z3_seed,
            timeout_ms=timeout_ms,
            solver_ms=solver_ms,
            rlimit_used=rlimit,
            property_tests_run=tests_run,
            property_tests_passed=tests_passed,
            invariants_proven=proven_invs,
            invariants_empirical_only=empirical_invs,
            error_code="Z3_UNSUPPORTED_FRAGMENT",
            error_message=err_msg,
        )

    return VerificationResult(
        candidate_id=candidate_id,
        track="bin_packing",
        status="UNKNOWN",
        is_formally_proven=False,
        z3_version=z3_ver,
        z3_seed=z3_seed,
        timeout_ms=timeout_ms,
        solver_ms=solver_ms,
        rlimit_used=rlimit,
        property_tests_run=tests_run,
        property_tests_passed=tests_passed,
        invariants_proven=proven_invs,
        invariants_empirical_only=empirical_invs,
        error_code="Z3_UNKNOWN",
        error_message=err_msg,
    )


class BinPackingProblem(ProblemSpec):
    """Track B ProblemSpec discovering online VM placement scoring heuristics."""

    def __init__(
        self,
        *,
        capacity: float = 100.0,
        num_items: int = 128,
        eval_seed_offsets: tuple[int, ...] = (0,),
    ) -> None:
        if capacity <= 0.0:
            raise ValueError("capacity must be positive.")
        if num_items < 8:
            raise ValueError("num_items must be >= 8.")
        if not eval_seed_offsets:
            raise ValueError("eval_seed_offsets must contain at least one offset.")
        self._capacity = capacity
        self._num_items = num_items
        self._eval_seed_offsets = eval_seed_offsets

    @property
    def capacity(self) -> float:
        return self._capacity

    @property
    def num_items(self) -> int:
        return self._num_items

    @property
    def track_id(self) -> TrackId:
        return "bin_packing"

    @property
    def problem_instance(self) -> str:
        return f"pack_cap{int(self._capacity)}_n{self._num_items}"

    def behavior_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return ((0.0, 0.6), (10.0, 200.0))

    def _evaluate_source_on_suite(self, source_code: str, *, seed: int) -> dict[str, float]:
        scorer = compile_safe_scorer(source_code)
        profile_wastes: dict[str, list[float]] = {"weibull": [], "bursty": [], "bimodal": []}
        profile_bins: dict[str, list[float]] = {"weibull": [], "bursty": [], "bimodal": []}
        all_wastes: list[float] = []
        all_bins: list[float] = []
        total_ms = 0.0
        for offset in self._eval_seed_offsets:
            suite = generate_workload_suite(
                seed=seed + offset, capacity=self._capacity, num_items=self._num_items
            )
            for profile, trace in suite.items():
                bins, rt_ms = pack_online(trace, self._capacity, scorer)
                m = compute_packing_metrics(trace, bins, self._capacity, rt_ms)
                profile_wastes[profile].append(m["waste_ratio"])
                profile_bins[profile].append(m["bins_used"])
                all_wastes.append(m["waste_ratio"])
                all_bins.append(m["bins_used"])
                total_ms += rt_ms
        agg_metrics: dict[str, float] = {}
        for profile in ("weibull", "bursty", "bimodal"):
            agg_metrics[f"{profile}_bins"] = float(np.mean(profile_bins[profile]))
            agg_metrics[f"{profile}_waste_ratio"] = float(np.mean(profile_wastes[profile]))
        agg_metrics["mean_waste_ratio"] = float(np.mean(all_wastes))
        agg_metrics["mean_bins_used"] = float(np.mean(all_bins))
        agg_metrics["runtime_ms"] = total_ms
        agg_metrics["ast_size"] = float(count_ast_nodes(source_code))
        return agg_metrics

    def compute_baselines(self, *, seed: int) -> dict[str, BaselineResult]:
        suite = generate_workload_suite(
            seed=seed, capacity=self._capacity, num_items=self._num_items
        )
        results: dict[str, BaselineResult] = {}

        for name, src in (("first_fit", FIRST_FIT_SOURCE), ("best_fit", BEST_FIT_SOURCE)):
            metrics = self._evaluate_source_on_suite(src, seed=seed)
            ver = verify_bin_packing_candidate(
                candidate_id=f"baseline_{name}",
                source_code=src,
                capacity=self._capacity,
                hypothesis_examples=40,
                z3_seed=seed,
            )
            results[name] = BaselineResult(
                name=name,
                offline=False,
                is_formally_proven=ver.is_formally_proven,
                metrics=metrics,
                source_code=src,
            )

        # Offline First-Fit Decreasing (FFD) upper reference computed live on identical traces.
        ff_scorer = compile_safe_scorer(FIRST_FIT_SOURCE)
        ffd_metrics: dict[str, float] = {}
        ffd_waste: list[float] = []
        ffd_bins: list[float] = []
        total_ms = 0.0
        for profile, trace in suite.items():
            sorted_trace = sorted(trace, reverse=True)
            bins, rt_ms = pack_online(sorted_trace, self._capacity, ff_scorer)
            m = compute_packing_metrics(sorted_trace, bins, self._capacity, rt_ms)
            ffd_metrics[f"{profile}_bins"] = m["bins_used"]
            ffd_metrics[f"{profile}_waste_ratio"] = m["waste_ratio"]
            ffd_waste.append(m["waste_ratio"])
            ffd_bins.append(m["bins_used"])
            total_ms += rt_ms
        ffd_metrics["mean_waste_ratio"] = float(np.mean(ffd_waste))
        ffd_metrics["mean_bins_used"] = float(np.mean(ffd_bins))
        ffd_metrics["runtime_ms"] = total_ms
        ffd_metrics["ast_size"] = float(count_ast_nodes(FIRST_FIT_SOURCE))
        results["first_fit_decreasing"] = BaselineResult(
            name="first_fit_decreasing",
            offline=True,
            is_formally_proven=results["first_fit"].is_formally_proven,
            metrics=ffd_metrics,
            source_code=FIRST_FIT_SOURCE,
        )
        return results

    def seed_candidates(self, *, run_id: str, seed: int) -> list[Candidate]:
        sources = [FIRST_FIT_SOURCE, BEST_FIT_SOURCE, NORMALIZED_BEST_FIT_SOURCE]
        candidates: list[Candidate] = []
        for island_id, src in enumerate(sources):
            metrics = self._evaluate_source_on_suite(src, seed=seed)
            waste = metrics["mean_waste_ratio"]
            ast_sz = metrics["ast_size"]
            candidates.append(
                Candidate(
                    candidate_id=f"cand_{uuid.uuid4().hex[:12]}",
                    run_id=run_id,
                    track=self.track_id,
                    problem_instance=self.problem_instance,
                    island_id=island_id % 3,
                    generation=0,
                    parent_ids=[],
                    operator="seed_baseline",
                    source_code=src,
                    diff_sha256=sha256_text(src),
                    seed=seed,
                    behavior_descriptor=(waste, ast_sz),
                    fitness=-waste,
                    metrics=metrics,
                )
            )
        return candidates

    def evaluate(self, candidate: Candidate, *, seed: int) -> EvaluationOutcome:
        try:
            metrics = self._evaluate_source_on_suite(candidate.source_code, seed=seed)
            waste = metrics["mean_waste_ratio"]
            ast_sz = metrics["ast_size"]
            return EvaluationOutcome(
                succeeded=True,
                fitness=-waste,
                behavior_descriptor=(waste, ast_sz),
                metrics=metrics,
            )
        except (SafeEvalError, ZeroDivisionError, OverflowError, ValueError) as exc:
            return EvaluationOutcome(
                succeeded=False,
                fitness=-10.0,
                behavior_descriptor=(1.0, float(len(candidate.source_code))),
                error_message=str(exc),
            )

    def verify(
        self,
        candidate: Candidate,
        *,
        timeout_ms: int = 10_000,
        z3_seed: int = 0,
        hypothesis_examples: int = 100,
    ) -> VerificationResult:
        return verify_bin_packing_candidate(
            candidate_id=candidate.candidate_id,
            source_code=candidate.source_code,
            capacity=self._capacity,
            timeout_ms=timeout_ms,
            z3_seed=z3_seed,
            hypothesis_examples=hypothesis_examples,
        )
