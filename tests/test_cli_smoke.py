import ast
import builtins
import pathlib
import typing
import pytest
from mbt.run.cli import parse_args, run_single_period
from mbt.data_provider import DataProvider
from mbt.run.report import Report, compute_liquidity_diagnostics


def test_cli_type_hints():
  hints = typing.get_type_hints(run_single_period)
  assert hints["return"] == tuple[list[typing.Any], DataProvider, typing.Any] or "DataProvider" in str(hints["return"])


def test_cli_help(capsys):
  import sys
  orig_argv = sys.argv
  sys.argv = ["cli.py", "-h"]
  with pytest.raises(SystemExit) as exc_info:
    parse_args()
  assert exc_info.value.code == 0
  sys.argv = orig_argv


def test_no_unquoted_forward_refs_for_py312():
  assert typing.get_type_hints(compute_liquidity_diagnostics)["reports"] == list[Report]

  repo_root = pathlib.Path(__file__).resolve().parent.parent
  mbt_root = repo_root / "mbt"
  issues: list[tuple[str, int, str]] = []

  def scan_file(path: pathlib.Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for stmt in tree.body:
      if (
        isinstance(stmt, ast.ImportFrom)
        and stmt.module == "__future__"
        and any(a.name == "annotations" for a in stmt.names)
      ):
        return []

    defined = set(dir(builtins)) | {"__name__", "__file__", "__doc__", "__package__"}
    file_issues: list[tuple[int, str]] = []

    def check_ann(node: ast.AST | None, scope: set[str]) -> None:
      if node is None:
        return
      for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
          if sub.id not in scope:
            file_issues.append((sub.lineno, sub.id))

    def _type_param_names(node: ast.AST) -> set[str]:
      return {
        name for p in getattr(node, "type_params", [])
        if isinstance((name := getattr(p, "name", None)), str)
      }

    def check_func_sig(fn: ast.FunctionDef | ast.AsyncFunctionDef, scope: set[str]) -> None:
      fn_scope = scope | _type_param_names(fn)
      for arg in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
        check_ann(arg.annotation, fn_scope)
      if fn.args.vararg:
        check_ann(fn.args.vararg.annotation, fn_scope)
      if fn.args.kwarg:
        check_ann(fn.args.kwarg.annotation, fn_scope)
      check_ann(fn.returns, fn_scope)

    def bind_targets(targets: list[ast.expr], scope: set[str]) -> None:
      for t in targets:
        if isinstance(t, ast.Name):
          scope.add(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
          bind_targets(t.elts, scope)

    def walk_block(stmts: list[ast.stmt], scope: set[str]) -> None:
      for stmt in stmts:
        if isinstance(stmt, ast.Import):
          for a in stmt.names:
            scope.add(a.asname or a.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom):
          for a in stmt.names:
            if a.name != "*":
              scope.add(a.asname or a.name)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
          check_func_sig(stmt, scope)
          scope.add(stmt.name)
        elif isinstance(stmt, ast.ClassDef):
          class_scope = scope | _type_param_names(stmt)
          walk_block(stmt.body, class_scope)
          scope.add(stmt.name)
        elif isinstance(stmt, ast.AnnAssign):
          check_ann(stmt.annotation, scope)
          if isinstance(stmt.target, ast.Name):
            scope.add(stmt.target.id)
        elif isinstance(stmt, ast.Assign):
          bind_targets(stmt.targets, scope)
        elif isinstance(stmt, ast.TypeAlias):
          scope.add(stmt.name.id)
        elif isinstance(stmt, ast.Try):
          walk_block(stmt.body, scope)
          for h in stmt.handlers:
            walk_block(h.body, scope)
          walk_block(stmt.orelse, scope)
          walk_block(stmt.finalbody, scope)
        elif isinstance(stmt, ast.If):
          is_tc = (
            (isinstance(stmt.test, ast.Name) and stmt.test.id == "TYPE_CHECKING")
            or (isinstance(stmt.test, ast.Attribute) and stmt.test.attr == "TYPE_CHECKING")
          )
          if not is_tc:
            walk_block(stmt.body, scope)
            walk_block(stmt.orelse, scope)

    walk_block(tree.body, defined)
    return file_issues

  for p in sorted(mbt_root.rglob("*.py")):
    for lineno, name in scan_file(p):
      issues.append((str(p.relative_to(repo_root)), lineno, name))

  assert issues == []
