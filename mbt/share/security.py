# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Pure-AST static security auditor for shared strategy files."""

from __future__ import annotations

import ast
import dataclasses
from typing import Any

HIGH_RISK_MODULES = frozenset({
  "subprocess",
  "socket",
  "http",
  "urllib",
  "requests",
  "httpx",
  "aiohttp",
  "ftplib",
  "smtplib",
  "telnetlib",
  "paramiko",
  "ctypes",
  "cffi",
  "shutil",
  "pty",
  "fcntl",
  "multiprocessing",
  "webbrowser",
  "winreg",
  "pickle",
  "marshal",
  "shelve",
  "importlib",
})

MEDIUM_RISK_MODULES = frozenset({
  "os",
  "sys",
  "pathlib",
  "tempfile",
  "glob",
  "sqlite3",
})

HIGH_RISK_BUILTINS = frozenset({
  "eval",
  "exec",
  "compile",
  "__import__",
})

_DUNDER_REFLECTION_ATTRS = frozenset({
  "__builtins__",
  "__globals__",
  "__subclasses__",
  "__class__",
})

_WRITE_METHODS = frozenset({
  "write_text",
  "write_bytes",
  "unlink",
  "rmdir",
})

_HIGH_OS_FUNCS = frozenset({
  "system",
  "popen",
  "remove",
  "unlink",
  "rmdir",
})

_HIGH_SHUTIL_FUNCS = frozenset({
  "rmtree",
  "move",
})

_SEVERITY_ORDER = {
  "HIGH": 0,
  "MEDIUM": 1,
}


@dataclasses.dataclass(frozen=True)
class SecurityFinding:
  """Single static AST security finding detected in a strategy file."""

  severity: str
  line: int
  category: str
  symbol: str
  message: str

  def to_dict(self) -> dict[str, Any]:
    """Serialize finding to a JSON-friendly dictionary."""
    return {
      "severity": self.severity,
      "line": int(self.line),
      "category": self.category,
      "symbol": self.symbol,
      "message": self.message,
    }


def _resolve_dotted_name(node: ast.expr, aliases: dict[str, str]) -> str | None:
  parts: list[str] = []
  cur: ast.expr = node
  while isinstance(cur, ast.Attribute):
    parts.append(cur.attr)
    cur = cur.value
  if isinstance(cur, ast.Name):
    root = aliases.get(cur.id, cur.id)
    parts.append(root)
    return ".".join(reversed(parts))
  return None


def _classify_open_call(node: ast.Call) -> tuple[str, str]:
  mode_node: ast.expr | None = None
  if len(node.args) >= 2:
    mode_node = node.args[1]
  else:
    for kw in node.keywords:
      if kw.arg == "mode":
        mode_node = kw.value
        break

  if mode_node is None:
    return "MEDIUM", "File open() call detected (default read mode)."

  if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
    mode = mode_node.value
    if any(ch in mode for ch in ("w", "a", "x", "+")):
      return "HIGH", f"File open() with write/create mode '{mode}' detected."
    return "MEDIUM", f"File open() with read mode '{mode}' detected."

  return "MEDIUM", "File open() with dynamic mode detected."


def _check_dunder_reflection(node: ast.Call, fn_name: str) -> SecurityFinding | None:
  if fn_name not in ("getattr", "setattr", "delattr"):
    return None
  attr_node: ast.expr | None = node.args[1] if len(node.args) >= 2 else None
  if attr_node is None:
    for kw in node.keywords:
      if kw.arg == "name":
        attr_node = kw.value
        break
  if isinstance(attr_node, ast.Constant) and isinstance(attr_node.value, str):
    if attr_node.value in _DUNDER_REFLECTION_ATTRS:
      return SecurityFinding(
        severity="MEDIUM",
        line=node.lineno,
        category="reflection",
        symbol=f"{fn_name}({attr_node.value!r})",
        message=f"Reflective {fn_name}() access to sensitive attribute '{attr_node.value}'.",
      )
  return None


def audit_source_ast(source: str, filename: str = "<strategy>") -> list[SecurityFinding]:
  """Perform pure-AST static security inspection on strategy Python source.

  Never imports or executes the analyzed code.
  """
  try:
    tree = ast.parse(source, filename=filename)
  except SyntaxError as exc:
    return [
      SecurityFinding(
        severity="HIGH",
        line=int(exc.lineno or 1),
        category="syntax",
        symbol="SyntaxError",
        message=f"Invalid Python syntax: {exc.msg}",
      )
    ]

  aliases: dict[str, str] = {}
  findings: list[SecurityFinding] = []

  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      for alias in node.names:
        local_name = alias.asname or alias.name.split(".")[0]
        aliases[local_name] = alias.name if alias.asname else alias.name.split(".")[0]
        top_mod = alias.name.split(".")[0]
        if top_mod in HIGH_RISK_MODULES:
          findings.append(
            SecurityFinding(
              severity="HIGH",
              line=node.lineno,
              category="import",
              symbol=alias.name,
              message=f"High-risk module import '{alias.name}' (process/network/binary/dynamic execution).",
            )
          )
        elif top_mod in MEDIUM_RISK_MODULES:
          findings.append(
            SecurityFinding(
              severity="MEDIUM",
              line=node.lineno,
              category="import",
              symbol=alias.name,
              message=f"System/filesystem module import '{alias.name}'.",
            )
          )
    elif isinstance(node, ast.ImportFrom) and node.module:
      top_mod = node.module.split(".")[0]
      for alias in node.names:
        if alias.name != "*":
          local_name = alias.asname or alias.name
          aliases[local_name] = f"{node.module}.{alias.name}"
      if top_mod in HIGH_RISK_MODULES:
        findings.append(
          SecurityFinding(
            severity="HIGH",
            line=node.lineno,
            category="import",
            symbol=node.module,
            message=f"High-risk import from '{node.module}'.",
          )
        )
      elif top_mod in MEDIUM_RISK_MODULES:
        findings.append(
          SecurityFinding(
            severity="MEDIUM",
            line=node.lineno,
            category="import",
            symbol=node.module,
            message=f"System/filesystem import from '{node.module}'.",
          )
        )

  for node in ast.walk(tree):
    if not isinstance(node, ast.Call):
      continue

    resolved = _resolve_dotted_name(node.func, aliases)

    if isinstance(node.func, ast.Attribute) and node.func.attr in _WRITE_METHODS:
      sym = resolved or f"*.{node.func.attr}"
      findings.append(
        SecurityFinding(
          severity="HIGH",
          line=node.lineno,
          category="filesystem",
          symbol=sym,
          message=f"Filesystem mutation method '{node.func.attr}()' detected.",
        )
      )
      continue

    if resolved is None:
      continue

    parts = resolved.split(".")
    root = parts[0]
    leaf = parts[-1]

    if resolved in HIGH_RISK_BUILTINS or (len(parts) == 1 and leaf in HIGH_RISK_BUILTINS):
      findings.append(
        SecurityFinding(
          severity="HIGH",
          line=node.lineno,
          category="execution",
          symbol=resolved,
          message=f"Dynamic code execution builtin '{resolved}()' detected.",
        )
      )
      continue

    if resolved == "open":
      sev, msg = _classify_open_call(node)
      findings.append(
        SecurityFinding(
          severity=sev,
          line=node.lineno,
          category="filesystem",
          symbol="open",
          message=msg,
        )
      )
      continue

    if len(parts) == 1:
      refl = _check_dunder_reflection(node, leaf)
      if refl is not None:
        findings.append(refl)
        continue

    if root == "subprocess":
      findings.append(
        SecurityFinding(
          severity="HIGH",
          line=node.lineno,
          category="execution",
          symbol=resolved,
          message=f"Subprocess execution call '{resolved}()' detected.",
        )
      )
    elif root == "ctypes":
      findings.append(
        SecurityFinding(
          severity="HIGH",
          line=node.lineno,
          category="ffi",
          symbol=resolved,
          message=f"Foreign function / memory call '{resolved}()' detected.",
        )
      )
    elif root == "os" and (
      leaf in _HIGH_OS_FUNCS or leaf.startswith("exec") or leaf.startswith("spawn")
    ):
      findings.append(
        SecurityFinding(
          severity="HIGH",
          line=node.lineno,
          category="execution",
          symbol=resolved,
          message=f"Dangerous OS operation '{resolved}()' detected.",
        )
      )
    elif root == "shutil" and (leaf in _HIGH_SHUTIL_FUNCS or leaf.startswith("copy")):
      findings.append(
        SecurityFinding(
          severity="HIGH",
          line=node.lineno,
          category="filesystem",
          symbol=resolved,
          message=f"Filesystem manipulation call '{resolved}()' detected.",
        )
      )
    elif root == "pickle" and leaf in ("load", "loads"):
      findings.append(
        SecurityFinding(
          severity="HIGH",
          line=node.lineno,
          category="deserialization",
          symbol=resolved,
          message=f"Unsafe deserialization call '{resolved}()' detected.",
        )
      )

  deduped: list[SecurityFinding] = []
  seen: set[tuple[str, int, str, str]] = set()
  for f in findings:
    key = (f.severity, f.line, f.category, f.symbol)
    if key not in seen:
      seen.add(key)
      deduped.append(f)

  deduped.sort(key=lambda item: (_SEVERITY_ORDER.get(item.severity, 9), item.line, item.symbol))
  return deduped


def format_security_report(findings: list[SecurityFinding]) -> str:
  """Render a human-readable AST security audit summary."""
  if not findings:
    return "Security Audit (AST): PASS (0 high/medium risk findings)"
  high_cnt = sum(1 for f in findings if f.severity == "HIGH")
  med_cnt = sum(1 for f in findings if f.severity == "MEDIUM")
  lines = [f"Security Audit (AST): {high_cnt} HIGH, {med_cnt} MEDIUM finding(s)"]
  for f in findings:
    lines.append(f"  [{f.severity}] line {f.line}: {f.symbol} — {f.message}")
  return "\n".join(lines)
