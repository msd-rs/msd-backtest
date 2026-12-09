# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Execution mode constants, price/limit resolvers, and mode-specific limit masks."""

from __future__ import annotations

import alpha as al
import numpy as np

EXEC_MODE_NEXT_VWAP = "next_vwap"
EXEC_MODE_NEXT_OPEN = "next_open"
VALID_EXEC_MODES = (EXEC_MODE_NEXT_VWAP, EXEC_MODE_NEXT_OPEN)
DEFAULT_EXEC_MODE = EXEC_MODE_NEXT_VWAP


def validate_exec_mode(exec_mode: str) -> str:
  """Validate execution mode and fail fast on removed or unknown modes.

  Args:
    exec_mode: Execution mode string.

  Returns:
    Validated execution mode string.

  Raises:
    ValueError: If ``exec_mode`` is ``'close'`` (removed) or unsupported.
  """
  if exec_mode == "close":
    raise ValueError(
      "exec_mode='close' has been removed to prevent same-bar lookahead bias; "
      "use 'next_vwap' (default) or 'next_open'."
    )
  if exec_mode not in VALID_EXEC_MODES:
    raise ValueError(
      f"unsupported exec_mode: {exec_mode!r}, expected one of {VALID_EXEC_MODES}"
    )
  return exec_mode


def resolve_deal_prices(data: dict[str, np.ndarray], exec_mode: str) -> np.ndarray:
  """Resolve execution deal prices for the given execution mode without silent fallbacks.

  Args:
    data: Market data mapping containing raw OHLCV/VWAP arrays.
    exec_mode: Execution mode (``'next_vwap'`` or ``'next_open'``).

  Returns:
    Contiguous float64 array of unadjusted deal prices.

  Raises:
    ValueError: If required price columns for ``exec_mode`` are missing.
  """
  validate_exec_mode(exec_mode)
  if exec_mode == EXEC_MODE_NEXT_VWAP:
    if "raw_vwap" in data:
      return np.ascontiguousarray(data["raw_vwap"], dtype=np.float64)
    if "amount" in data and "volume" in data:
      vol = np.asarray(data["volume"], dtype=np.float64)
      amt = np.asarray(data["amount"], dtype=np.float64)
      with np.errstate(divide="ignore", invalid="ignore"):
        raw_vwap = np.where(vol > 0.0, amt / vol, np.nan)
      return np.ascontiguousarray(raw_vwap, dtype=np.float64)
    raise ValueError(
      "exec_mode='next_vwap' requires 'raw_vwap' (or both 'amount' and 'volume') in data; "
      "refusing silent fallback to close price."
    )

  if "raw_open" in data:
    return np.ascontiguousarray(data["raw_open"], dtype=np.float64)
  if "open" in data:
    return np.ascontiguousarray(data["open"], dtype=np.float64)
  raise ValueError(
    "exec_mode='next_open' requires 'raw_open' (or 'open') in data; "
    "refusing silent fallback to close price."
  )


def resolve_limited_array(
  data: dict[str, np.ndarray],
  exec_mode: str,
  check_limit: bool = True,
) -> np.ndarray | None:
  """Resolve mode-specific daily limit mask array (``1`` limit-up, ``-1`` limit-down, ``0`` normal).

  Prefers ``limited_vwap`` for ``next_vwap`` and ``limited_open`` for ``next_open``,
  falling back to generic ``limited`` only if the mode-specific array is absent.

  Args:
    data: Market data mapping.
    exec_mode: Validated execution mode.
    check_limit: When ``False``, returns ``None``.

  Returns:
    Contiguous int32 limit mask array, or ``None`` if disabled or unavailable.
  """
  validate_exec_mode(exec_mode)
  if not check_limit:
    return None
  key = "limited_vwap" if exec_mode == EXEC_MODE_NEXT_VWAP else "limited_open"
  arr = data.get(key)
  if arr is None:
    arr = data.get("limited")
  if arr is None:
    return None
  return np.ascontiguousarray(np.nan_to_num(arr, nan=0.0), dtype=np.int32)


def compute_limit_masks(
  data: dict[str, np.ndarray],
  groups: int,
  limit_ratio: np.ndarray,
) -> None:
  """Compute unadjusted daily limit-up/down masks (``limited``, ``limited_open``, ``limited_vwap``).

  Must be called on unadjusted raw prices (or after ``apply_price_adjustment`` which
  preserves ``raw_open``, ``raw_high``, ``raw_low``, ``raw_close``, and ``raw_vwap``).

  Populates in-place:
    - ``limited``: close-sealed limit (``raw_close == raw_high >= limit_up`` / ``raw_close == raw_low <= limit_down``).
    - ``limited_open``: open auction limit (``raw_open >= limit_up`` / ``raw_open <= limit_down``), used by ``next_open``.
    - ``limited_vwap``: all-day one-word or VWAP-pinned limit (``raw_low >= limit_up`` or ``raw_vwap >= limit_up`` /
      ``raw_high <= limit_down`` or ``raw_vwap <= limit_down``), used by ``next_vwap``.
  """
  raw_close = np.asarray(data.get("raw_close", data["close"]), dtype=np.float64)
  raw_open = np.asarray(data.get("raw_open", data.get("open", raw_close)), dtype=np.float64)
  raw_high = np.asarray(data.get("raw_high", data.get("high", raw_close)), dtype=np.float64)
  raw_low = np.asarray(data.get("raw_low", data.get("low", raw_close)), dtype=np.float64)
  raw_vwap_raw = data.get("raw_vwap")
  raw_vwap = np.asarray(raw_vwap_raw, dtype=np.float64) if raw_vwap_raw is not None else None

  zeros = np.zeros_like(raw_close, dtype=np.float64)
  div = np.asarray(data.get("dividend", zeros), dtype=np.float64)
  trans = np.asarray(data.get("transfer_shares", zeros), dtype=np.float64)
  rs = np.asarray(data.get("right_shares", zeros), dtype=np.float64)
  rp = np.asarray(data.get("right_price", zeros), dtype=np.float64)
  ratio_arr = np.asarray(limit_ratio, dtype=np.float64)

  with al.Context(groups=groups, flags=al.FLAG_SKIP_NAN):
    prev_raw_close = al.REF(raw_close, 1)

  denom = 1.0 + trans + rs
  denom = np.where(denom > 0.0, denom, 1.0)
  ex_ref_price = (prev_raw_close - div + rs * rp) / denom
  limit_up_price = np.round(ex_ref_price * (1.0 + ratio_arr), 2)
  limit_down_price = np.round(ex_ref_price * (1.0 - ratio_arr), 2)
  valid_ref = np.isfinite(prev_raw_close) & (prev_raw_close > 0.0)

  is_close_up = valid_ref & (raw_close == raw_high) & (raw_close >= limit_up_price)
  is_close_down = valid_ref & (raw_close == raw_low) & (raw_close <= limit_down_price)
  data["limited"] = np.where(is_close_up, 1, np.where(is_close_down, -1, 0))

  is_open_up = valid_ref & np.isfinite(raw_open) & (raw_open >= limit_up_price)
  is_open_down = valid_ref & np.isfinite(raw_open) & (raw_open <= limit_down_price)
  data["limited_open"] = np.where(is_open_up, 1, np.where(is_open_down, -1, 0))

  is_one_word_up = valid_ref & np.isfinite(raw_low) & (raw_low >= limit_up_price)
  is_one_word_down = valid_ref & np.isfinite(raw_high) & (raw_high <= limit_down_price)
  if raw_vwap is not None:
    is_vwap_up = valid_ref & np.isfinite(raw_vwap) & (raw_vwap >= limit_up_price)
    is_vwap_down = valid_ref & np.isfinite(raw_vwap) & (raw_vwap <= limit_down_price)
    is_vwap_lim_up = is_one_word_up | is_vwap_up
    is_vwap_lim_down = is_one_word_down | is_vwap_down
  else:
    is_vwap_lim_up = is_one_word_up
    is_vwap_lim_down = is_one_word_down
  data["limited_vwap"] = np.where(is_vwap_lim_up, 1, np.where(is_vwap_lim_down, -1, 0))
