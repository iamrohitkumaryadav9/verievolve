"""Strict allowlist AST Static Gatekeeper and structured AST diff applier."""

from __future__ import annotations

import ast
import difflib
import hashlib
import uuid

from src.core.schemas import ASTDiff, ASTGateResult, ASTGateViolation, ASTPatchOp, TrackId

MAX_SOURCE_BYTES = 32_768
MAX_AST_NODES = 1_500
MAX_AST_DEPTH = 32
MAX_CONST_EXPONENT = 16.0
MAX_POW_CHAIN_DEPTH = 1

SAFE_BUILTINS: frozenset[str] = frozenset(
    {
        "abs",
        "min",
        "max",
        "sum",
        "len",
        "range",
        "enumerate",
        "zip",
        "int",
        "float",
        "bool",
        "sorted",
        "round",
    }
)

FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "breakpoint",
        "eval",
        "exec",
        "open",
        "__import__",
        "compile",
        "input",
        "object",
        "super",
        "classmethod",
        "staticmethod",
        "property",
        "memoryview",
    }
)

SAFE_MATH_FUNCS: frozenset[str] = frozenset(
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

SAFE_MATH_CONSTS: frozenset[str] = frozenset({"pi", "e", "tau", "inf", "nan"})
SAFE_MATH_ATTRS: frozenset[str] = SAFE_MATH_FUNCS | SAFE_MATH_CONSTS

SAFE_NODE_TYPES: tuple[type[ast.AST], ...] = (
    # Module & function structure
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Import,
    ast.ImportFrom,
    ast.alias,
    # Statements
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.If,
    ast.For,
    ast.Break,
    ast.Continue,
    ast.Expr,
    # Expressions
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Name,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.ListComp,
    ast.GeneratorExp,
    ast.comprehension,
    # Contexts & operators
    ast.Load,
    ast.Store,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
)

_ALLOWED_CONSTANT_TYPES = (int, float, bool, str, type(None))


class ASTPatchError(ValueError):
    """Raised when a structured AST patch cannot be cleanly applied or fails validation."""


def sha256_text(text: str) -> str:
    """Return lowercase hexadecimal SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _node_pos(node: ast.AST) -> tuple[int | None, int | None]:
    lineno = getattr(node, "lineno", None)
    col_offset = getattr(node, "col_offset", None)
    return (
        int(lineno) if isinstance(lineno, int) and lineno >= 1 else None,
        int(col_offset) if isinstance(col_offset, int) and col_offset >= 0 else None,
    )


def _add_violation(
    violations: list[ASTGateViolation],
    rule: str,
    message: str,
    node: ast.AST,
) -> None:
    line, col = _node_pos(node)
    violations.append(
        ASTGateViolation(
            rule=rule,
            message=message,
            line=line,
            col=col,
            node_type=type(node).__name__,
        )
    )


def _is_safe_constant_exponent(node: ast.expr) -> bool:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return abs(float(node.value)) <= MAX_CONST_EXPONENT
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return abs(float(node.operand.value)) <= MAX_CONST_EXPONENT
    return False


def _collect_imported_math_aliases(tree: ast.Module) -> set[str]:
    """Track names bound by approved `from math import ...` statements."""
    imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "math":
            for alias in node.names:
                if alias.name in SAFE_MATH_ATTRS and alias.asname is None:
                    imported.add(alias.name)
    return imported


def validate_ast(
    source_code: str,
    *,
    max_source_bytes: int = MAX_SOURCE_BYTES,
    max_nodes: int = MAX_AST_NODES,
    max_depth: int = MAX_AST_DEPTH,
) -> ASTGateResult:
    """Validate untrusted Python source against a strict AST node, import, and call allowlist."""
    digest = sha256_text(source_code)
    violations: list[ASTGateViolation] = []

    encoded_size = len(source_code.encode("utf-8"))
    if encoded_size > max_source_bytes:
        return ASTGateResult(
            passed=False,
            violations=[
                ASTGateViolation(
                    rule="SOURCE_TOO_LARGE",
                    message=f"Source size {encoded_size} bytes exceeds limit {max_source_bytes}.",
                    line=1,
                    col=0,
                    node_type="Module",
                )
            ],
            node_count=0,
            max_depth=0,
            source_sha256=digest,
        )

    try:
        tree = ast.parse(source_code, filename="<candidate>", mode="exec")
    except SyntaxError as exc:
        return ASTGateResult(
            passed=False,
            violations=[
                ASTGateViolation(
                    rule="SYNTAX_ERROR",
                    message=f"Invalid Python syntax: {exc.msg}",
                    line=exc.lineno if exc.lineno and exc.lineno >= 1 else 1,
                    col=exc.offset - 1 if exc.offset and exc.offset >= 1 else 0,
                    node_type="Module",
                )
            ],
            node_count=0,
            max_depth=0,
            source_sha256=digest,
        )

    imported_math_names = _collect_imported_math_aliases(tree)
    node_count = 0
    observed_depth = 0
    stack: list[tuple[ast.AST, int]] = [(tree, 0)]

    while stack:
        node, depth = stack.pop()
        node_count += 1
        if depth > observed_depth:
            observed_depth = depth

        if node_count > max_nodes:
            _add_violation(
                violations,
                "AST_NODE_LIMIT",
                f"AST node count exceeds limit {max_nodes}.",
                node,
            )
            break

        if depth > max_depth:
            _add_violation(
                violations,
                "AST_DEPTH_LIMIT",
                f"AST nesting depth {depth} exceeds limit {max_depth}.",
                node,
            )
            continue

        if not isinstance(node, SAFE_NODE_TYPES):
            _add_violation(
                violations,
                "DISALLOWED_NODE",
                f"AST node type '{type(node).__name__}' is not in the strict allowlist.",
                node,
            )
            continue

        _check_node_semantics(node, imported_math_names, violations)

        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))

    return ASTGateResult(
        passed=len(violations) == 0,
        violations=violations,
        node_count=node_count,
        max_depth=observed_depth,
        source_sha256=digest,
    )


def _check_node_semantics(
    node: ast.AST,
    imported_math_names: set[str],
    violations: list[ASTGateViolation],
) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name != "math" or alias.asname is not None:
                _add_violation(
                    violations,
                    "DISALLOWED_IMPORT",
                    f"Only bare 'import math' is permitted; got '{alias.name}'.",
                    node,
                )
    elif isinstance(node, ast.ImportFrom):
        if node.level != 0 or node.module != "math":
            _add_violation(
                violations,
                "DISALLOWED_IMPORT",
                f"Only 'from math import <safe>' is permitted; got '{node.module}'.",
                node,
            )
        else:
            for alias in node.names:
                if alias.name == "*" or alias.name not in SAFE_MATH_ATTRS or alias.asname:
                    _add_violation(
                        violations,
                        "DISALLOWED_IMPORT",
                        f"Math import symbol '{alias.name}' is not allowlisted or uses an alias.",
                        node,
                    )
    elif isinstance(node, ast.Attribute):
        if node.attr.startswith("_"):
            _add_violation(
                violations,
                "PRIVATE_OR_DUNDER_ATTR",
                f"Attribute '{node.attr}' starting with '_' is strictly forbidden.",
                node,
            )
        elif not (
            isinstance(node.value, ast.Name)
            and node.value.id == "math"
            and node.attr in SAFE_MATH_ATTRS
        ):
            _add_violation(
                violations,
                "DISALLOWED_ATTR",
                f"Attribute access '{node.attr}' is only permitted on allowlisted 'math.*'.",
                node,
            )
    elif isinstance(node, ast.Name):
        if node.id.startswith("__") and node.id.endswith("__"):
            _add_violation(
                violations,
                "DUNDER_NAME",
                f"Dunder identifier '{node.id}' is strictly forbidden.",
                node,
            )
        elif node.id in FORBIDDEN_CALLS and isinstance(node.ctx, ast.Load):
            _add_violation(
                violations,
                "FORBIDDEN_IDENTIFIER",
                f"Identifier '{node.id}' is explicitly forbidden.",
                node,
            )
    elif isinstance(node, ast.FunctionDef):
        if node.name.startswith("_"):
            _add_violation(
                violations,
                "PRIVATE_OR_DUNDER_FUNC",
                f"Function name '{node.name}' starting with '_' is forbidden.",
                node,
            )
        if node.decorator_list:
            _add_violation(
                violations,
                "DISALLOWED_DECORATOR",
                "Function decorators are not permitted.",
                node,
            )
    elif isinstance(node, ast.Call):
        _check_call_target(node, imported_math_names, violations)
    elif isinstance(node, ast.Constant):
        if not isinstance(node.value, _ALLOWED_CONSTANT_TYPES):
            _add_violation(
                violations,
                "DISALLOWED_CONSTANT",
                f"Constant type '{type(node.value).__name__}' is not allowed.",
                node,
            )
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        if not _is_safe_constant_exponent(node.right):
            _add_violation(
                violations,
                "UNBOUNDED_EXPONENT",
                "Power operator '**' requires a numeric literal exponent within [-16, 16].",
                node,
            )
        if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Pow):
            _add_violation(
                violations,
                "NESTED_EXPONENT",
                "Chained power operators are disallowed to prevent CPU/RAM exhaustion.",
                node,
            )
    elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Pow):
        if not _is_safe_constant_exponent(node.value):
            _add_violation(
                violations,
                "UNBOUNDED_EXPONENT",
                "Augmented power '**=' requires a numeric literal exponent within [-16, 16].",
                node,
            )
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in (SAFE_BUILTINS | {"math"}):
                _add_violation(
                    violations,
                    "SHADOWING_SAFE_SYMBOL",
                    f"Rebinding safe builtin or module '{target.id}' is disallowed.",
                    node,
                )


def _check_call_target(
    node: ast.Call,
    imported_math_names: set[str],
    violations: list[ASTGateViolation],
) -> None:
    if node.keywords:
        for kw in node.keywords:
            if kw.arg is None:
                _add_violation(
                    violations,
                    "DISALLOWED_KWARGS_UNPACK",
                    "Dynamic '**kwargs' unpacking in calls is forbidden.",
                    node,
                )
    func = node.func
    if isinstance(func, ast.Name):
        if func.id in FORBIDDEN_CALLS:
            _add_violation(
                violations,
                "FORBIDDEN_CALL",
                f"Call to forbidden builtin '{func.id}' is strictly blocked.",
                node,
            )
        elif func.id not in SAFE_BUILTINS and func.id not in imported_math_names:
            _add_violation(
                violations,
                "DISALLOWED_CALL",
                f"Call target '{func.id}' is not in the safe builtin/math allowlist.",
                node,
            )
    elif isinstance(func, ast.Attribute):
        if func.attr.startswith("_"):
            _add_violation(
                violations,
                "PRIVATE_OR_DUNDER_CALL",
                f"Calling attribute '{func.attr}' starting with '_' is forbidden.",
                node,
            )
        elif not (
            isinstance(func.value, ast.Name)
            and func.value.id == "math"
            and func.attr in SAFE_MATH_FUNCS
        ):
            _add_violation(
                violations,
                "DISALLOWED_METHOD_CALL",
                f"Only 'math.<safe_func>(...)' attribute calls are allowed; got '{func.attr}'.",
                node,
            )
    else:
        _add_violation(
            violations,
            "DYNAMIC_CALL",
            "Dynamic or computed call targets are strictly forbidden.",
            node,
        )


def _find_symbol_span(tree: ast.Module, symbol: str) -> tuple[int, int]:
    """Locate 1-indexed inclusive (start_line, end_line) of a top-level function or assign."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == symbol:
            end_line = node.end_lineno if node.end_lineno is not None else node.lineno
            return (node.lineno, end_line)
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == symbol:
                    end_line = node.end_lineno if node.end_lineno is not None else node.lineno
                    return (node.lineno, end_line)
    raise ASTPatchError(f"Target symbol '{symbol}' not found at module top level.")


def _normalize_replacement_lines(new_code: str) -> list[str]:
    text = new_code.replace("\r\n", "\n")
    if text.endswith("\n"):
        text = text[:-1]
    return [line + "\n" for line in text.split("\n")] if text else []


def apply_ast_diff(
    parent_source: str,
    *,
    parent_candidate_id: str,
    track: TrackId,
    ops: list[ASTPatchOp],
    rationale: str = "",
    diff_id: str | None = None,
    raise_on_violation: bool = False,
) -> tuple[str, ASTDiff]:
    """Apply structured AST edit ops bottom-up, then run full AST gate on complete module."""
    if not ops:
        raise ASTPatchError("At least one ASTPatchOp is required.")

    try:
        parent_tree = ast.parse(parent_source, filename="<parent>", mode="exec")
    except SyntaxError as exc:
        raise ASTPatchError(f"Parent source has invalid Python syntax: {exc.msg}") from exc

    normalized_parent = parent_source.replace("\r\n", "\n")
    if normalized_parent and not normalized_parent.endswith("\n"):
        normalized_parent += "\n"
    parent_lines = normalized_parent.splitlines(keepends=True)

    # Resolve each operation to a 0-indexed slice [start_idx, end_idx) before mutating.
    resolved_edits: list[tuple[int, int, str, list[str]]] = []
    for patch_op in ops:
        if patch_op.op == "replace_snippet":
            if patch_op.line_start is None or patch_op.line_end is None:
                raise ASTPatchError("replace_snippet requires both line_start and line_end.")
            start_idx = patch_op.line_start - 1
            end_idx = patch_op.line_end
            if start_idx < 0 or end_idx > len(parent_lines):
                raise ASTPatchError(
                    f"Line range {patch_op.line_start}..{patch_op.line_end} out of bounds "
                    f"(module has {len(parent_lines)} lines)."
                )
            resolved_edits.append(
                (start_idx, end_idx, patch_op.op, _normalize_replacement_lines(patch_op.new_code))
            )
        else:
            sym_start, sym_end = _find_symbol_span(parent_tree, patch_op.target_symbol)
            if patch_op.op == "replace_node":
                resolved_edits.append(
                    (
                        sym_start - 1,
                        sym_end,
                        patch_op.op,
                        _normalize_replacement_lines(patch_op.new_code),
                    )
                )
            elif patch_op.op == "delete_node":
                resolved_edits.append((sym_start - 1, sym_end, patch_op.op, []))
            elif patch_op.op == "insert_after":
                resolved_edits.append(
                    (
                        sym_end,
                        sym_end,
                        patch_op.op,
                        _normalize_replacement_lines(patch_op.new_code),
                    )
                )

    # Reject overlapping edits cleanly (allow distinct zero-width inserts at different lines).
    sorted_asc = sorted(resolved_edits, key=lambda item: (item[0], item[1]))
    for idx in range(len(sorted_asc) - 1):
        _, end_a, _, _ = sorted_asc[idx]
        start_b, _, _, _ = sorted_asc[idx + 1]
        if start_b < end_a:
            raise ASTPatchError(
                f"Overlapping ASTPatchOp spans detected at line {start_b + 1} (prev end {end_a})."
            )

    patched_lines = list(parent_lines)
    for start_idx, end_idx, _op_kind, new_lines in sorted(
        resolved_edits, key=lambda item: (item[0], item[1]), reverse=True
    ):
        patched_lines[start_idx:end_idx] = new_lines

    patched_source = "".join(patched_lines)
    unified = "".join(
        difflib.unified_diff(
            parent_lines,
            patched_lines,
            fromfile=f"{parent_candidate_id}.py",
            tofile="patched.py",
        )
    )
    if len(unified) > 16_384:
        unified = unified[:16_380] + "\n..."

    # Mandatory re-parse and full allowlist check on the ENTIRE patched module.
    gate_result = validate_ast(patched_source)
    violation_msgs = [f"[{v.rule}] L{v.line or 0}: {v.message}" for v in gate_result.violations]

    ast_diff = ASTDiff(
        diff_id=diff_id or f"diff_{uuid.uuid4().hex[:12]}",
        parent_candidate_id=parent_candidate_id,
        track=track,
        rationale=rationale[:1000],
        unified_diff=unified,
        ops=ops,
        diff_sha256=sha256_text(patched_source),
        ast_gate_passed=gate_result.passed,
        ast_violations=violation_msgs,
    )

    if raise_on_violation and not gate_result.passed:
        raise ASTPatchError("Patched module rejected by AST gate: " + "; ".join(violation_msgs))

    return patched_source, ast_diff
