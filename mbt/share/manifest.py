# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Manifest schema, filename validation, and CLI reproduction helpers for mbt.share."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import os
import re
import shlex
from typing import Any

MANIFEST_FORMAT = "mbt-strategy-pdf"
MANIFEST_VERSION = 1
MANIFEST_FILENAME = "mbt_share_manifest.json"

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def get_mbt_version() -> str:
  """Return the installed msd-backtest version string if available."""
  try:
    return importlib.metadata.version("msd-backtest")
  except Exception:
    return "0.3.5"


def validate_safe_filename(filename: str) -> str:
  """Validate that an embedded strategy filename is a safe plain ``.py`` basename.

  Raises:
    ValueError: If the filename is empty, contains path separators or traversal,
      control characters, drive letters, does not end with ``.py``, or collides
      with ``MANIFEST_FILENAME``.
  """
  if not isinstance(filename, str) or not filename:
    raise ValueError("Invalid embedded strategy filename: must be a non-empty string.")
  if any(ord(ch) < 32 or ord(ch) == 127 for ch in filename):
    raise ValueError(f"Invalid embedded strategy filename '{filename}': contains control characters.")
  if "/" in filename or "\\" in filename or ".." in filename or ":" in filename:
    raise ValueError(f"Unsafe embedded strategy filename '{filename}': path traversal or separator is not allowed.")
  if os.path.basename(filename) != filename:
    raise ValueError(f"Unsafe embedded strategy filename '{filename}': must be a plain basename.")
  if filename in (".", "..") or filename.startswith("."):
    raise ValueError(f"Unsafe embedded strategy filename '{filename}': hidden or relative names are not allowed.")
  if not filename.lower().endswith(".py"):
    raise ValueError(f"Invalid embedded strategy filename '{filename}': must end with '.py'.")
  if filename == MANIFEST_FILENAME:
    raise ValueError(f"Invalid embedded strategy filename '{filename}': reserved manifest filename.")
  return filename


def _normalize_str_list(val: Any) -> list[str]:
  if not val:
    return []
  if isinstance(val, str):
    return [item.strip() for item in val.split(",") if item.strip()]
  if isinstance(val, (list, tuple)):
    return [str(item).strip() for item in val if str(item).strip()]
  return [str(val)]


@dataclasses.dataclass
class RunParams:
  """Backtest execution parameters captured for exact CLI reproduction."""

  objs: list[str] = dataclasses.field(default_factory=list)
  start: str | None = None
  end: str | None = None
  portfolio: bool = False
  cash: float | None = None
  benchmark: str | None = None
  args: dict[str, Any] = dataclasses.field(default_factory=dict)
  exec_mode: str | None = None
  warmup_bars: int = 0
  holdout: str | None = None
  fin_fields: list[str] = dataclasses.field(default_factory=list)
  fin_only_year: bool = False
  fin_lookback_days: int | None = None

  def to_dict(self) -> dict[str, Any]:
    """Serialize run parameters into a JSON-compatible dictionary."""
    return {
      "objs": list(self.objs),
      "start": self.start,
      "end": self.end,
      "portfolio": bool(self.portfolio),
      "cash": self.cash,
      "benchmark": self.benchmark,
      "args": dict(self.args),
      "exec_mode": self.exec_mode,
      "warmup_bars": int(self.warmup_bars),
      "holdout": self.holdout,
      "fin_fields": list(self.fin_fields),
      "fin_only_year": bool(self.fin_only_year),
      "fin_lookback_days": self.fin_lookback_days,
    }

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> RunParams:
    """Deserialize and validate ``RunParams`` from a dictionary."""
    if not isinstance(data, dict):
      raise ValueError("Invalid run_params in manifest: expected an object.")
    raw_args = data.get("args") or {}
    if not isinstance(raw_args, dict):
      raise ValueError("Invalid run_params.args in manifest: expected an object.")
    raw_cash = data.get("cash")
    cash_val = float(raw_cash) if raw_cash is not None else None
    raw_lookback = data.get("fin_lookback_days")
    lookback_val = int(raw_lookback) if raw_lookback is not None else None
    return cls(
      objs=_normalize_str_list(data.get("objs")),
      start=str(data["start"]) if data.get("start") is not None else None,
      end=str(data["end"]) if data.get("end") is not None else None,
      portfolio=bool(data.get("portfolio", False)),
      cash=cash_val,
      benchmark=str(data["benchmark"]) if data.get("benchmark") is not None else None,
      args={str(k): v for k, v in raw_args.items()},
      exec_mode=str(data["exec_mode"]) if data.get("exec_mode") is not None else None,
      warmup_bars=int(data.get("warmup_bars") or 0),
      holdout=str(data["holdout"]) if data.get("holdout") is not None else None,
      fin_fields=_normalize_str_list(data.get("fin_fields")),
      fin_only_year=bool(data.get("fin_only_year", False)),
      fin_lookback_days=lookback_val,
    )

  @classmethod
  def from_run_request(cls, req: Any) -> RunParams:
    """Extract reproduction parameters from a ``mbt.run.cli.RunRequest`` instance."""
    raw_objs = getattr(req, "raw_objs", None)
    if raw_objs is not None and len(raw_objs) > 0:
      objs = _normalize_str_list(raw_objs)
    else:
      objs = _normalize_str_list(getattr(req, "objs", None))

    kv_kwargs = getattr(req, "kv_kwargs", None)
    args_dict = dict(kv_kwargs) if isinstance(kv_kwargs, dict) else {}

    raw_cash = getattr(req, "cash", None)
    cash_val = float(raw_cash) if raw_cash is not None else None
    raw_lookback = getattr(req, "fin_lookback_days", None)
    lookback_val = int(raw_lookback) if raw_lookback is not None else None

    return cls(
      objs=objs,
      start=str(getattr(req, "start", None)) if getattr(req, "start", None) is not None else None,
      end=str(getattr(req, "end", None)) if getattr(req, "end", None) is not None else None,
      portfolio=bool(getattr(req, "portfolio", False)),
      cash=cash_val,
      benchmark=str(getattr(req, "benchmark", None)) if getattr(req, "benchmark", None) is not None else None,
      args=args_dict,
      exec_mode=str(getattr(req, "exec_mode", None)) if getattr(req, "exec_mode", None) is not None else None,
      warmup_bars=int(getattr(req, "warmup_bars", 0) or 0),
      holdout=str(getattr(req, "holdout", None)) if getattr(req, "holdout", None) is not None else None,
      fin_fields=_normalize_str_list(getattr(req, "fin_fields", None)),
      fin_only_year=bool(getattr(req, "fin_only_year", False)),
      fin_lookback_days=lookback_val,
    )


@dataclasses.dataclass
class ShareManifest:
  """Metadata manifest embedded alongside a strategy source file in a Hybrid PDF."""

  filename: str
  sha256: str
  size_bytes: int
  line_count: int
  title: str
  docstring: str
  author: str
  mode: str
  classes: list[str]
  created_at: str
  mbt_version: str
  format: str = MANIFEST_FORMAT
  version: int = MANIFEST_VERSION
  encrypted: bool = False
  note: str = ""
  run_params: RunParams | None = None

  def to_dict(self) -> dict[str, Any]:
    """Serialize manifest to a JSON-compatible dictionary."""
    return {
      "format": self.format,
      "version": self.version,
      "encrypted": bool(self.encrypted),
      "filename": self.filename,
      "sha256": self.sha256,
      "size_bytes": int(self.size_bytes),
      "line_count": int(self.line_count),
      "title": self.title,
      "docstring": self.docstring,
      "author": self.author,
      "mode": self.mode,
      "classes": list(self.classes),
      "created_at": self.created_at,
      "mbt_version": self.mbt_version,
      "note": self.note,
      "run_params": self.run_params.to_dict() if self.run_params is not None else None,
    }

  def to_json_bytes(self) -> bytes:
    """Serialize manifest as indented UTF-8 JSON bytes."""
    return (json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")

  @classmethod
  def from_json_bytes(cls, raw: bytes) -> ShareManifest:
    """Parse and strictly validate a ``ShareManifest`` from raw JSON bytes.

    Raises:
      ValueError: If bytes are not valid UTF-8/JSON or fail schema validation.
      NotImplementedError: If the manifest indicates an encrypted payload.
    """
    try:
      text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
      raise ValueError(f"Invalid manifest encoding in PDF attachment '{MANIFEST_FILENAME}': {exc}") from exc

    try:
      data = json.loads(text)
    except json.JSONDecodeError as exc:
      raise ValueError(f"Invalid JSON in PDF attachment '{MANIFEST_FILENAME}': {exc}") from exc

    if not isinstance(data, dict):
      raise ValueError(f"Invalid manifest in '{MANIFEST_FILENAME}': expected a JSON object.")

    fmt = data.get("format")
    if fmt != MANIFEST_FORMAT:
      raise ValueError(
        f"Unsupported manifest format '{fmt}' in '{MANIFEST_FILENAME}': expected '{MANIFEST_FORMAT}'."
      )

    ver = data.get("version")
    if isinstance(ver, bool) or not isinstance(ver, int) or ver < 1 or ver > MANIFEST_VERSION:
      raise ValueError(
        f"Unsupported manifest version '{ver}' in '{MANIFEST_FILENAME}': "
        f"supported versions are 1..{MANIFEST_VERSION}."
      )

    if data.get("encrypted"):
      raise NotImplementedError("Encrypted MBT Strategy PDFs are not supported by this version of mbt.")

    filename = validate_safe_filename(str(data.get("filename", "")))

    sha256 = str(data.get("sha256", "")).lower()
    if not _HEX64_RE.match(sha256):
      raise ValueError(f"Invalid sha256 in manifest '{MANIFEST_FILENAME}': expected 64 hex characters.")

    raw_size = data.get("size_bytes")
    raw_lines = data.get("line_count")
    if isinstance(raw_size, bool) or not isinstance(raw_size, int) or raw_size < 0:
      raise ValueError(f"Invalid size_bytes in manifest '{MANIFEST_FILENAME}': expected non-negative integer.")
    if isinstance(raw_lines, bool) or not isinstance(raw_lines, int) or raw_lines < 0:
      raise ValueError(f"Invalid line_count in manifest '{MANIFEST_FILENAME}': expected non-negative integer.")

    raw_classes = data.get("classes") or []
    if not isinstance(raw_classes, list):
      raise ValueError(f"Invalid classes in manifest '{MANIFEST_FILENAME}': expected a list.")

    raw_rp = data.get("run_params")
    run_params = RunParams.from_dict(raw_rp) if raw_rp is not None else None

    return cls(
      format=fmt,
      version=ver,
      encrypted=False,
      filename=filename,
      sha256=sha256,
      size_bytes=raw_size,
      line_count=raw_lines,
      title=str(data.get("title") or filename),
      docstring=str(data.get("docstring") or ""),
      author=str(data.get("author") or ""),
      mode=str(data.get("mode") or "timing"),
      classes=[str(c) for c in raw_classes],
      created_at=str(data.get("created_at") or ""),
      mbt_version=str(data.get("mbt_version") or ""),
      note=str(data.get("note") or ""),
      run_params=run_params,
    )


def _format_cli_arg_value(val: Any) -> str:
  if isinstance(val, bool):
    return "true" if val else "false"
  return str(val)


def _format_cash_arg(cash: float) -> str:
  if float(cash).is_integer():
    return str(int(cash))
  return f"{cash:g}"


def build_reproduce_command(
  filename: str,
  run_params: RunParams | None = None,
  mode: str | None = None,
) -> str:
  """Build a copy-pasteable ``uv run`` command to reproduce or execute a strategy."""
  q_file = shlex.quote(filename)
  if run_params is not None:
    parts = ["uv", "run", "python", "-m", "mbt.run.cli", q_file]
    if run_params.objs:
      parts.append("-s")
      parts.extend(shlex.quote(obj) for obj in run_params.objs)
    if run_params.start:
      parts.extend(["-b", shlex.quote(run_params.start)])
    if run_params.end:
      parts.extend(["-e", shlex.quote(run_params.end)])
    if run_params.portfolio:
      parts.append("-p")
    if run_params.cash is not None:
      parts.extend(["-c", shlex.quote(_format_cash_arg(run_params.cash))])
    if run_params.benchmark:
      parts.extend(["--benchmark", shlex.quote(run_params.benchmark)])
    for k in sorted(run_params.args.keys()):
      kv = f"{k}={_format_cli_arg_value(run_params.args[k])}"
      parts.extend(["-a", shlex.quote(kv)])
    if run_params.exec_mode:
      parts.extend(["--exec-mode", shlex.quote(run_params.exec_mode)])
    if run_params.warmup_bars > 0:
      parts.extend(["--warmup-bars", str(int(run_params.warmup_bars))])
    if run_params.holdout:
      parts.extend(["--holdout", shlex.quote(run_params.holdout)])
    if run_params.fin_fields:
      parts.extend(["--fin-fields", shlex.quote(",".join(run_params.fin_fields))])
    if run_params.fin_only_year:
      parts.append("--fin-only-year")
    if run_params.fin_lookback_days is not None:
      parts.extend(["--fin-lookback-days", str(int(run_params.fin_lookback_days))])
    parts.append("-S")
    return " ".join(parts)

  if mode == "select":
    return f"uv run python -m mbt.select.cli {q_file}"
  if mode == "factor":
    return f"uv run python -m mbt.factor {q_file} -S"
  if mode == "portfolio":
    return f"uv run python -m mbt.run.cli {q_file} -s A_STOCKS_EXCLUDE_ST -p -c 1000000 -S"
  return f"uv run python -m mbt.run.cli {q_file} -S"
