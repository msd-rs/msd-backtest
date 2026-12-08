# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Lossless Hybrid PDF strategy sharing package for msd-backtest."""

from __future__ import annotations

from mbt.share.manifest import (
  MANIFEST_FILENAME,
  MANIFEST_FORMAT,
  MANIFEST_VERSION,
  RunParams,
  ShareManifest,
  build_reproduce_command,
  validate_safe_filename,
)
from mbt.share.pdf_io import (
  UnpackResult,
  embed_strategy_into_pdf,
  extract_attachments,
  inspect_strategy_pdf,
  pack_strategy_pdf,
  unpack_strategy_pdf,
)
from mbt.share.security import (
  SecurityFinding,
  audit_source_ast,
  format_security_report,
)

__all__ = [
  "MANIFEST_FILENAME",
  "MANIFEST_FORMAT",
  "MANIFEST_VERSION",
  "RunParams",
  "SecurityFinding",
  "ShareManifest",
  "UnpackResult",
  "audit_source_ast",
  "build_reproduce_command",
  "embed_strategy_into_pdf",
  "extract_attachments",
  "format_security_report",
  "inspect_strategy_pdf",
  "pack_strategy_pdf",
  "unpack_strategy_pdf",
  "validate_safe_filename",
]
