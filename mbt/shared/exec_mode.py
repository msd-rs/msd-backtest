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
_LIMIT_EPS = 1e-4
_T_WORD_VWAP_TOL = 0.005


def _round_half_up_cents(x: np.ndarray) -> np.ndarray:
  """Round positive prices to 2 decimals using A-share half-up rounding."""
  return np.floor(x * 100.0 + 0.5 + 1e-9) / 100.0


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
      deal = np.asarray(data["raw_vwap"], dtype=np.float64)
    elif "amount" in data and "volume" in data:
      vol = np.asarray(data["volume"], dtype=np.float64)
      amt = np.asarray(data["amount"], dtype=np.float64)
      with np.errstate(divide="ignore", invalid="ignore"):
        deal = np.where(vol > 0.0, amt / vol, np.nan)
    else:
      raise ValueError(
        "exec_mode='next_vwap' requires 'raw_vwap' (or both 'amount' and 'volume') in data; "
        "refusing silent fallback to close price."
      )
  elif "raw_open" in data:
    deal = np.asarray(data["raw_open"], dtype=np.float64)
  elif "open" in data:
    deal = np.asarray(data["open"], dtype=np.float64)
  else:
    raise ValueError(
      "exec_mode='next_open' requires 'raw_open' (or 'open') in data; "
      "refusing silent fallback to close price."
    )

  if "volume" in data:
    vol = np.asarray(data["volume"], dtype=np.float64)
    if vol.shape == deal.shape:
      deal = np.where(np.isfinite(vol) & (vol > 0.0), deal, np.nan)
  return np.ascontiguousarray(deal, dtype=np.float64)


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
  *,
  strict_vwap_limit: bool = False,
) -> None:
  """Compute unadjusted daily limit-up/down masks (``limited``, ``limited_open``, ``limited_vwap``).

  Must be called on unadjusted raw prices (or after ``apply_price_adjustment`` which
  preserves ``raw_open``, ``raw_high``, ``raw_low``, ``raw_close``, and ``raw_vwap``).

  Populates in-place:
    - ``limited``: close-sealed limit (``raw_close == raw_high >= limit_up`` / ``raw_close == raw_low <= limit_down``).
    - ``limited_open``: open auction limit (``raw_open >= limit_up`` / ``raw_open <= limit_down``), used by ``next_open``.
    - ``limited_vwap``: all-day one-word, VWAP-pinned, or T-word near-pinned limit
      (``raw_low >= limit_up``, ``raw_vwap >= limit_up``, or close-sealed with
      ``raw_vwap >= limit_up - 0.005``), used by ``next_vwap``. If ``strict_vwap_limit=True``,
      any close-sealed limit bar is also marked in ``limited_vwap``.
  """
  raw_close = np.asarray(data["raw_close"] if "raw_close" in data else data["close"], dtype=np.float64)
  raw_open_src = data["raw_open"] if "raw_open" in data else data.get("open", raw_close)
  raw_open = np.asarray(raw_open_src, dtype=np.float64)
  raw_high_src = data["raw_high"] if "raw_high" in data else data.get("high", raw_close)
  raw_high = np.asarray(raw_high_src, dtype=np.float64)
  raw_low_src = data["raw_low"] if "raw_low" in data else data.get("low", raw_close)
  raw_low = np.asarray(raw_low_src, dtype=np.float64)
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

  div_clean = np.nan_to_num(div, nan=0.0)
  trans_clean = np.nan_to_num(trans, nan=0.0)
  rs_clean = np.nan_to_num(rs, nan=0.0)
  rp_clean = np.nan_to_num(rp, nan=0.0)
  denom = 1.0 + trans_clean + rs_clean
  denom = np.where(denom > 0.0, denom, 1.0)
  ex_ref_price = (prev_raw_close - div_clean + rs_clean * rp_clean) / denom
  has_corp = (div_clean != 0.0) | (trans_clean != 0.0) | (rs_clean != 0.0)
  ex_ref_price = np.where(has_corp & np.isfinite(ex_ref_price) & (ex_ref_price > 0.0), _round_half_up_cents(ex_ref_price), ex_ref_price)

  limit_up_price = _round_half_up_cents(ex_ref_price * (1.0 + ratio_arr))
  limit_down_price = _round_half_up_cents(ex_ref_price * (1.0 - ratio_arr))
  valid_ref = (
    np.isfinite(prev_raw_close)
    & (prev_raw_close > 0.0)
    & np.isfinite(ex_ref_price)
    & (ex_ref_price > 0.0)
    & np.isfinite(ratio_arr)
    & (ratio_arr > 0.0)
  )

  is_close_up = (
    valid_ref
    & np.isfinite(raw_close)
    & np.isfinite(raw_high)
    & (np.abs(raw_close - raw_high) <= _LIMIT_EPS)
    & (raw_close >= limit_up_price - _LIMIT_EPS)
  )
  is_close_down = (
    valid_ref
    & np.isfinite(raw_close)
    & np.isfinite(raw_low)
    & (np.abs(raw_close - raw_low) <= _LIMIT_EPS)
    & (raw_close <= limit_down_price + _LIMIT_EPS)
  )
  data["limited"] = np.where(is_close_up, 1, np.where(is_close_down, -1, 0))

  is_open_up = valid_ref & np.isfinite(raw_open) & (raw_open >= limit_up_price - _LIMIT_EPS)
  is_open_down = valid_ref & np.isfinite(raw_open) & (raw_open <= limit_down_price + _LIMIT_EPS)
  data["limited_open"] = np.where(is_open_up, 1, np.where(is_open_down, -1, 0))

  is_one_word_up = valid_ref & np.isfinite(raw_low) & (raw_low >= limit_up_price - _LIMIT_EPS)
  is_one_word_down = valid_ref & np.isfinite(raw_high) & (raw_high <= limit_down_price + _LIMIT_EPS)
  if raw_vwap is not None:
    vwap_ok = valid_ref & np.isfinite(raw_vwap)
    is_vwap_up = vwap_ok & (raw_vwap >= limit_up_price - _LIMIT_EPS)
    is_vwap_down = vwap_ok & (raw_vwap <= limit_down_price + _LIMIT_EPS)
    is_t_word_up = is_close_up & vwap_ok & (raw_vwap >= limit_up_price - _T_WORD_VWAP_TOL)
    is_t_word_down = is_close_down & vwap_ok & (raw_vwap <= limit_down_price + _T_WORD_VWAP_TOL)
    is_vwap_lim_up = is_one_word_up | is_vwap_up | is_t_word_up
    is_vwap_lim_down = is_one_word_down | is_vwap_down | is_t_word_down
  else:
    is_vwap_lim_up = is_one_word_up
    is_vwap_lim_down = is_one_word_down
  if strict_vwap_limit:
    is_vwap_lim_up = is_vwap_lim_up | is_close_up
    is_vwap_lim_down = is_vwap_lim_down | is_close_down
  data["limited_vwap"] = np.where(is_vwap_lim_up, 1, np.where(is_vwap_lim_down, -1, 0))
  data["limit_up_price"] = np.where(valid_ref, limit_up_price, np.nan)
  data["limit_down_price"] = np.where(valid_ref, limit_down_price, np.nan)


def compute_daily_volatility(
  data: dict[str, np.ndarray],
  groups: int,
  window: int = 20,
) -> np.ndarray:
  """Compute causal rolling daily return standard deviation lagged by 1 bar.

  Uses continuous split-adjusted ``close`` (falling back to ``price``) and
  replaces non-finite or non-positive values with a conservative ``0.02`` fallback.
  """
  close = np.asarray(data.get("close", data["price"]), dtype=np.float64)
  g = max(1, int(groups))
  w = max(2, int(window))
  with al.Context(groups=g, flags=al.FLAG_SKIP_NAN):
    prev_close = al.REF(close, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
      ret = np.where((prev_close > 0.0) & np.isfinite(close), close / prev_close - 1.0, np.nan)
    rolling_std = al.STDDEV(ret, w)
    lagged_std = al.REF(rolling_std, 1)
  return np.where(np.isfinite(lagged_std) & (lagged_std > 0.0), lagged_std, 0.02).astype(np.float64)
