# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Module entrypoint for ``python -m mbt.share``."""

from __future__ import annotations

import sys

from mbt.share.cli import main

if __name__ == "__main__":
  sys.exit(main())
