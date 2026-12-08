# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Command-line interface for packing, inspecting, and unpacking MBT Strategy PDFs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mbt.share.manifest import ShareManifest, build_reproduce_command
from mbt.share.pdf_io import (
  UnpackResult,
  inspect_strategy_pdf,
  pack_strategy_pdf,
  unpack_strategy_pdf,
)
from mbt.share.security import format_security_report


def _build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="mbt-share",
    description="Pack, inspect, and unpack lossless MBT Strategy Hybrid PDFs.",
  )
  sub = parser.add_subparsers(dest="command", required=True)

  p_pack = sub.add_parser(
    "pack",
    help="Pack a .py strategy file into a single-page Hybrid PDF with embedded source.",
  )
  p_pack.add_argument("strategy", help="Path to the .py strategy file")
  p_pack.add_argument(
    "-o",
    "--output",
    default=None,
    help="Output PDF path (default: <strategy_stem>.pdf in current directory)",
  )
  p_pack.add_argument(
    "--cover",
    default=None,
    help="Optional existing .pdf, .png, or .jpg/.jpeg cover file",
  )
  p_pack.add_argument("--title", default=None, help="Override strategy card title")
  p_pack.add_argument("--note", default=None, help="Optional sharing note displayed on card")
  p_pack.add_argument("--author", default=None, help="Override strategy author name")
  p_pack.add_argument("--json", action="store_true", help="Output result as JSON")

  p_inspect = sub.add_parser(
    "inspect",
    help="Verify an MBT Strategy PDF and print metadata, AST security audit, and reproduce command.",
  )
  p_inspect.add_argument("pdf", help="Path to the MBT Strategy PDF file")
  p_inspect.add_argument("--json", action="store_true", help="Output inspection result as JSON")

  p_unpack = sub.add_parser(
    "unpack",
    help="Verify and extract the embedded .py strategy from an MBT Strategy PDF.",
  )
  p_unpack.add_argument("pdf", help="Path to the MBT Strategy PDF file")
  p_unpack.add_argument(
    "-o",
    "--output",
    default=None,
    help="Destination .py file path or directory (default: embedded filename in cwd)",
  )
  p_unpack.add_argument(
    "-f",
    "--force",
    action="store_true",
    help="Overwrite destination file if it already exists",
  )
  p_unpack.add_argument("--json", action="store_true", help="Output unpack result as JSON")

  return parser


def _format_pack_summary(manifest: ShareManifest, output_pdf: str, reproduce_cmd: str) -> str:
  lines = [
    f"Packed MBT Strategy PDF: {output_pdf}",
    f"  Strategy File : {manifest.filename} ({manifest.line_count} lines, {manifest.size_bytes} bytes)",
    f"  Title / Mode  : {manifest.title} [{manifest.mode}]",
    f"  Author        : {manifest.author}",
    f"  SHA-256       : {manifest.sha256}",
    f"  Reproduce Cmd : {reproduce_cmd}",
  ]
  return "\n".join(lines)


def _unpack_result_to_dict(result: UnpackResult) -> dict[str, Any]:
  return {
    "manifest": result.manifest.to_dict(),
    "verified_sha256": True,
    "output_path": result.output_path,
    "reproduce_cmd": result.reproduce_cmd,
    "security_findings": [f.to_dict() for f in result.findings],
  }


def _format_unpack_summary(result: UnpackResult) -> str:
  m = result.manifest
  lines = [
    f"Title         : {m.title} [{m.mode}]",
    f"Source File   : {m.filename} ({m.line_count} lines, {m.size_bytes} bytes)",
    f"Author        : {m.author}",
    f"Classes       : {', '.join(m.classes) if m.classes else '-'}",
    f"SHA-256       : {m.sha256} (VERIFIED)",
    f"Created At    : {m.created_at} (mbt {m.mbt_version})",
  ]
  if m.note:
    lines.append(f"Note          : {m.note}")
  if result.output_path is not None:
    lines.append(f"Extracted To  : {result.output_path}")
  if m.run_params is not None:
    rp = m.run_params
    lines.append(
      f"Backtest Run  : {rp.start or '-'} ~ {rp.end or '-'} | "
      f"portfolio={rp.portfolio} | objs={len(rp.objs)}"
    )
  lines.append(format_security_report(result.findings))
  lines.append(f"Reproduce Cmd : {result.reproduce_cmd}")
  return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
  """Run the ``mbt-share`` CLI entrypoint."""
  parser = _build_parser()
  args = parser.parse_args(argv)

  try:
    if args.command == "pack":
      out_pdf = args.output or f"{Path(args.strategy).stem}.pdf"
      manifest = pack_strategy_pdf(
        args.strategy,
        out_pdf,
        cover_path=args.cover,
        title=args.title,
        note=args.note,
        author=args.author,
      )
      reproduce_cmd = build_reproduce_command(
        manifest.filename,
        run_params=manifest.run_params,
        mode=manifest.mode,
      )
      if args.json:
        payload = {
          "output_pdf": out_pdf,
          "manifest": manifest.to_dict(),
          "reproduce_cmd": reproduce_cmd,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
      else:
        print(_format_pack_summary(manifest, out_pdf, reproduce_cmd))
      return 0

    if args.command == "inspect":
      result = inspect_strategy_pdf(args.pdf)
      if args.json:
        print(json.dumps(_unpack_result_to_dict(result), ensure_ascii=False, indent=2))
      else:
        print(_format_unpack_summary(result))
      return 0

    if args.command == "unpack":
      result = unpack_strategy_pdf(
        args.pdf,
        output_path=args.output,
        force=bool(args.force),
      )
      if args.json:
        print(json.dumps(_unpack_result_to_dict(result), ensure_ascii=False, indent=2))
      else:
        print(_format_unpack_summary(result))
      return 0
  except (FileNotFoundError, FileExistsError, ValueError, NotImplementedError) as exc:
    print(f"Error: {exc}", file=sys.stderr)
    return 1

  return 0


if __name__ == "__main__":
  sys.exit(main())
