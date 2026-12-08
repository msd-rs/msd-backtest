# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""PDF /EmbeddedFiles packing, inspection, verification, and unpacking I/O."""

from __future__ import annotations

import ast
import dataclasses
import datetime
import hashlib
import os
import tempfile
from pathlib import Path

from pypdf import PdfReader, PdfWriter

from mbt.share.card import inspect_source_ast_only, render_image_as_pdf, render_standalone_card
from mbt.share.manifest import (
  MANIFEST_FILENAME,
  RunParams,
  ShareManifest,
  build_reproduce_command,
  get_mbt_version,
  validate_safe_filename,
)
from mbt.share.security import SecurityFinding, audit_source_ast

_SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


@dataclasses.dataclass
class UnpackResult:
  """Result returned by ``inspect_strategy_pdf`` and ``unpack_strategy_pdf``."""

  manifest: ShareManifest
  source_bytes: bytes
  source_text: str
  findings: list[SecurityFinding]
  reproduce_cmd: str
  output_path: str | None = None


def embed_strategy_into_pdf(
  base_pdf_path: str | Path,
  output_pdf_path: str | Path,
  source_bytes: bytes,
  manifest: ShareManifest,
) -> str:
  """Attach ``manifest.filename`` and ``MANIFEST_FILENAME`` to ``base_pdf_path`` atomically."""
  base_path = Path(base_pdf_path)
  if not base_path.is_file():
    raise FileNotFoundError(f"Base PDF file not found: '{base_path}'")

  out_path = Path(output_pdf_path)
  if out_path.suffix.lower() != ".pdf":
    raise ValueError(f"Output path must have a '.pdf' extension, got '{out_path}'.")

  validate_safe_filename(manifest.filename)

  reader = PdfReader(str(base_path))
  if len(reader.pages) < 1:
    raise ValueError(f"Base PDF '{base_path}' contains 0 pages.")

  writer = PdfWriter()
  for page in reader.pages:
    writer.add_page(page)

  writer.add_attachment(manifest.filename, source_bytes)
  writer.add_attachment(MANIFEST_FILENAME, manifest.to_json_bytes())
  writer.add_metadata({
    "/Title": manifest.title,
    "/Author": manifest.author or "AI Agent",
    "/Subject": f"MSD Strategy Share PDF ({manifest.filename})",
    "/Creator": f"msd-backtest {manifest.mbt_version}",
    "/Keywords": f"msd-backtest,strategy,{manifest.mode},sha256:{manifest.sha256[:16]}",
  })

  out_path.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp_name = tempfile.mkstemp(
    prefix=".mbt_share_",
    suffix=".pdf",
    dir=str(out_path.parent),
  )
  try:
    with os.fdopen(fd, "wb") as f:
      writer.write(f)
    os.replace(tmp_name, out_path)
  except Exception:
    if os.path.exists(tmp_name):
      os.unlink(tmp_name)
    raise

  return str(out_path)


def extract_attachments(pdf_path: str | Path) -> dict[str, bytes]:
  """Read all PDF ``/EmbeddedFiles`` attachments, failing fast on duplicate names."""
  path = Path(pdf_path)
  if not path.is_file():
    raise FileNotFoundError(f"PDF file not found: '{path}'")

  reader = PdfReader(str(path))
  raw_attachments = reader.attachments
  result: dict[str, bytes] = {}
  for name, payloads in raw_attachments.items():
    if not payloads:
      raise ValueError(f"PDF attachment '{name}' in '{path}' has empty payload list.")
    if len(payloads) > 1:
      raise ValueError(
        f"Ambiguous duplicate PDF attachment '{name}' ({len(payloads)} entries) in '{path}'."
      )
    result[name] = payloads[0]
  return result


def pack_strategy_pdf(
  strategy_path: str | Path,
  output_pdf: str | Path,
  *,
  cover_path: str | Path | None = None,
  title: str | None = None,
  note: str | None = None,
  author: str | None = None,
  run_params: RunParams | None = None,
) -> ShareManifest:
  """Pack a ``.py`` strategy file into a single-page Hybrid PDF with embedded source."""
  src_path = Path(strategy_path)
  if not src_path.is_file():
    raise FileNotFoundError(f"Strategy file not found: '{src_path}'")
  if src_path.suffix.lower() != ".py":
    raise ValueError(f"Expected a '.py' strategy file, got '{src_path}'.")

  out_path = Path(output_pdf)
  if out_path.suffix.lower() != ".pdf":
    raise ValueError(f"Output path must end with '.pdf', got '{out_path}'.")

  filename = validate_safe_filename(src_path.name)
  source_bytes = src_path.read_bytes()
  try:
    source_text = source_bytes.decode("utf-8")
  except UnicodeDecodeError as exc:
    raise ValueError(f"Strategy file '{src_path}' must be valid UTF-8: {exc}") from exc

  try:
    ast.parse(source_text, filename=str(src_path))
  except SyntaxError as exc:
    raise ValueError(f"Syntax error in '{src_path}': {exc}") from exc

  sha256 = hashlib.sha256(source_bytes).hexdigest()
  line_count = len(source_text.splitlines())
  info = inspect_source_ast_only(source_text, str(src_path))

  resolved_title = (title or info["title"] or src_path.stem).strip()
  resolved_author = (author or info["author"] or "AI Agent").strip()
  resolved_mode = str(info["mode"])
  reproduce_cmd = build_reproduce_command(filename, run_params=run_params, mode=resolved_mode)

  manifest = ShareManifest(
    filename=filename,
    sha256=sha256,
    size_bytes=len(source_bytes),
    line_count=line_count,
    title=resolved_title,
    docstring=str(info["docstring"]),
    author=resolved_author,
    mode=resolved_mode,
    classes=list(info["classes"]),
    created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    mbt_version=get_mbt_version(),
    note=(note or "").strip(),
    run_params=run_params,
  )

  with tempfile.TemporaryDirectory(prefix="mbt_share_cover_") as tmp_dir:
    tmp_dir_path = Path(tmp_dir)
    if cover_path is not None:
      cov = Path(cover_path)
      if not cov.is_file():
        raise FileNotFoundError(f"Cover file not found: '{cov}'")
      ext = cov.suffix.lower()
      if ext == ".pdf":
        base_pdf = cov
      elif ext in _SUPPORTED_IMAGE_EXTS:
        base_pdf = tmp_dir_path / "cover.pdf"
        render_image_as_pdf(cov, base_pdf)
      else:
        raise ValueError(
          f"Unsupported cover extension '{ext}' for '{cov}'. Expected .pdf, .png, .jpg, or .jpeg."
        )
    else:
      base_pdf = tmp_dir_path / out_path.name
      render_standalone_card(
        base_pdf,
        title=resolved_title,
        docstring=manifest.docstring,
        author=resolved_author,
        filename=filename,
        mode=resolved_mode,
        classes=manifest.classes,
        params=list(info["params"]),
        line_count=line_count,
        size_bytes=len(source_bytes),
        sha256=sha256,
        note=manifest.note,
        reproduce_cmd=reproduce_cmd,
      )

    embed_strategy_into_pdf(base_pdf, out_path, source_bytes, manifest)

  return manifest


def inspect_strategy_pdf(pdf_path: str | Path) -> UnpackResult:
  """Verify embedded manifest and source SHA-256 in a Hybrid PDF without writing to disk."""
  path = Path(pdf_path)
  attachments = extract_attachments(path)

  if MANIFEST_FILENAME not in attachments:
    raise ValueError(
      f"'{path}' is not a valid MBT Strategy PDF: missing embedded manifest '{MANIFEST_FILENAME}'."
    )

  manifest = ShareManifest.from_json_bytes(attachments[MANIFEST_FILENAME])

  if manifest.filename not in attachments:
    raise ValueError(
      f"Corrupted MBT Strategy PDF '{path}': manifest references '{manifest.filename}', "
      "but no matching embedded file was found."
    )

  source_bytes = attachments[manifest.filename]
  actual_sha256 = hashlib.sha256(source_bytes).hexdigest()
  if actual_sha256 != manifest.sha256:
    raise ValueError(
      f"Integrity check failed for '{manifest.filename}' in '{path}': "
      f"expected SHA-256 {manifest.sha256}, got {actual_sha256}."
    )
  if len(source_bytes) != manifest.size_bytes:
    raise ValueError(
      f"Size mismatch for '{manifest.filename}' in '{path}': "
      f"expected {manifest.size_bytes} bytes, got {len(source_bytes)}."
    )

  try:
    source_text = source_bytes.decode("utf-8")
  except UnicodeDecodeError as exc:
    raise ValueError(f"Embedded strategy '{manifest.filename}' is not valid UTF-8: {exc}") from exc

  findings = audit_source_ast(source_text, filename=manifest.filename)
  reproduce_cmd = build_reproduce_command(
    manifest.filename,
    run_params=manifest.run_params,
    mode=manifest.mode,
  )

  return UnpackResult(
    manifest=manifest,
    source_bytes=source_bytes,
    source_text=source_text,
    findings=findings,
    reproduce_cmd=reproduce_cmd,
    output_path=None,
  )


def unpack_strategy_pdf(
  pdf_path: str | Path,
  output_path: str | Path | None = None,
  *,
  force: bool = False,
) -> UnpackResult:
  """Verify and extract the embedded ``.py`` strategy from a Hybrid PDF to disk."""
  result = inspect_strategy_pdf(pdf_path)
  filename = result.manifest.filename

  if output_path is None:
    dest = Path(filename)
  else:
    raw_out = str(output_path)
    out_p = Path(raw_out)
    if raw_out.endswith(("/", "\\")) or out_p.is_dir():
      dest = out_p / filename
    else:
      dest = out_p

  if dest.exists() and not force:
    raise FileExistsError(
      f"Destination file '{dest}' already exists. Pass --force (or force=True) to overwrite."
    )

  dest.parent.mkdir(parents=True, exist_ok=True)
  with open(dest, "wb") as f:
    f.write(result.source_bytes)

  result.output_path = str(dest)
  return result
