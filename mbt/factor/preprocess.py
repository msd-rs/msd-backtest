# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Cross-sectional factor preprocessing: winsorization, neutralization, and standardization."""

from __future__ import annotations

from typing import Any, Sequence

import alpha as al
import numpy as np

from mbt.select.panel import Panel

VALID_WINSORIZE = ("none", "mad", "sigma", "percentile")
VALID_STANDARDIZE = ("none", "zscore", "rank")
VALID_NEUTRALIZE = ("industry", "mktcap")
VALID_COMBINE = ("none", "equal_zscore", "equal_rank")


def compute_log_mktcap(panel: Panel) -> np.ndarray:
  """Compute ``log(raw_close * total_shares)`` of shape ``(n_objs, bars)``.

  Strictly uses unadjusted ``raw_close`` (never adjusted ``close``) to
  preserve true point-in-time market capitalization semantics.
  """
  if "raw_close" in panel.columns:
    raw_close = np.asarray(panel.column("raw_close"), dtype=np.float64)
  elif "price" in panel.columns:
    raw_close = np.asarray(panel.column("price"), dtype=np.float64)
  else:
    raise ValueError(
      "Cannot compute market cap: Panel missing unadjusted price column ('raw_close' or 'price')."
    )

  if "total_shares" not in panel.columns:
    raise ValueError(
      "Cannot compute market cap: Panel missing 'total_shares' column."
    )
  shares = np.asarray(panel.column("total_shares"), dtype=np.float64)
  with np.errstate(divide="ignore", invalid="ignore"):
    cap = raw_close * shares
    ok = np.isfinite(cap) & (cap > 0.0)
    log_cap = np.where(ok, np.log(np.where(ok, cap, 1.0)), np.nan)
  return log_cap


def winsorize(
  mat: np.ndarray,
  method: str = "none",
  *,
  mad_k: float = 3.0,
  sigma_k: float = 3.0,
  pct_low: float = 0.01,
  pct_high: float = 0.99,
) -> np.ndarray:
  """Cross-sectionally winsorize a ``(n_objs, bars)`` factor matrix per bar.

  Args:
    mat: 2D factor matrix of shape ``(n_objs, bars)``.
    method: One of ``"none"``, ``"mad"``, ``"sigma"``, ``"percentile"``.
    mad_k: MAD multiplier (scaled by 1.4826 for normal consistency).
    sigma_k: Standard deviation multiplier for ``"sigma"``.
    pct_low: Lower quantile in ``(0, 1)`` for ``"percentile"``.
    pct_high: Upper quantile in ``(0, 1)`` for ``"percentile"``.

  Returns:
    New ``float64`` array of shape ``(n_objs, bars)``.
  """
  m = method.strip().lower()
  if m not in VALID_WINSORIZE:
    raise ValueError(f"Invalid winsorize method {method!r}. Supported: {VALID_WINSORIZE}.")

  if m == "percentile" and not (0.0 <= pct_low < pct_high <= 1.0):
    raise ValueError(f"Invalid percentile bounds: pct_low={pct_low}, pct_high={pct_high}")

  if m == "none" or mat.size == 0:
    return np.array(mat, dtype=np.float64, copy=True)

  n_objs, bars = mat.shape
  flat = np.ascontiguousarray(mat, dtype=np.float64).reshape(-1)
  with al.Context(groups=n_objs, flags=al.FLAG_SKIP_NAN, start=0, end=bars):
    if m == "mad":
      out = al.CC_WINSORIZE_MAD(flat, float(mad_k))
    elif m == "sigma":
      out = al.CC_WINSORIZE_SIGMA(flat, float(sigma_k))
    else:
      out = al.CC_WINSORIZE_PCT(flat, float(pct_low), float(pct_high))
  return np.asarray(out, dtype=np.float64).reshape(n_objs, bars)


def _demean_by_industry(mat: np.ndarray, ind_codes: np.ndarray) -> np.ndarray:
  """Subtract cross-sectional industry mean per bar, vectorized across all bars."""
  out = np.full_like(mat, np.nan, dtype=np.float64)
  valid_ind = np.isfinite(ind_codes)
  unique_inds = np.unique(ind_codes[valid_ind])
  for code in unique_inds:
    rows = valid_ind & (ind_codes == code)
    sub = mat[rows, :]
    fin = np.isfinite(sub)
    cnt = np.sum(fin, axis=0)
    sums = np.sum(np.where(fin, sub, 0.0), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
      mean = np.where(cnt > 0, sums / cnt, np.nan)
    out[rows, :] = np.where(fin, sub - mean[None, :], np.nan)
  return out


def _ols_residual_1d(y: np.ndarray, x: np.ndarray, center: bool = True) -> np.ndarray:
  """Vectorized cross-sectional OLS residual of ``y`` on ``x`` across all bars."""
  valid = np.isfinite(y) & np.isfinite(x)
  cnt = np.sum(valid, axis=0)
  y_v = np.where(valid, y, 0.0)
  x_v = np.where(valid, x, 0.0)

  if center:
    with np.errstate(divide="ignore", invalid="ignore"):
      y_mean = np.where(cnt > 0, np.sum(y_v, axis=0) / cnt, np.nan)
      x_mean = np.where(cnt > 0, np.sum(x_v, axis=0) / cnt, np.nan)
    yc = np.where(valid, y - y_mean[None, :], 0.0)
    xc = np.where(valid, x - x_mean[None, :], 0.0)
  else:
    yc = y_v
    xc = x_v

  sxx = np.sum(xc * xc, axis=0)
  sxy = np.sum(xc * yc, axis=0)
  with np.errstate(divide="ignore", invalid="ignore"):
    beta = np.where((cnt >= 2) & (sxx > 1e-12), sxy / sxx, 0.0)

  resid = yc - beta[None, :] * xc
  return np.where(valid, resid, np.nan)


def neutralize(
  mat: np.ndarray,
  *,
  modes: Sequence[str] = (),
  industry_codes: np.ndarray | None = None,
  log_mktcap: np.ndarray | None = None,
) -> np.ndarray:
  """Cross-sectionally neutralize factor exposures against industry and/or log market cap.

  Joint ``("industry", "mktcap")`` neutralization uses the exact Frisch-Waugh-Lovell
  (FWL) projection: both factor and log market cap are demeaned within each industry
  on the common valid mask, followed by cross-sectional OLS residualization.

  Args:
    mat: 2D factor matrix of shape ``(n_objs, bars)``.
    modes: Subset of ``("industry", "mktcap")``.
    industry_codes: 1D numeric industry code array of shape ``(n_objs,)``.
    log_mktcap: 2D log market cap array of shape ``(n_objs, bars)``.

  Returns:
    Neutralized ``float64`` matrix of shape ``(n_objs, bars)``.
  """
  norm_modes = tuple(dict.fromkeys(m.strip().lower() for m in modes if m and m.strip().lower() != "none"))
  for m in norm_modes:
    if m not in VALID_NEUTRALIZE:
      raise ValueError(f"Invalid neutralize mode {m!r}. Supported: {VALID_NEUTRALIZE}.")

  if not norm_modes:
    return np.array(mat, dtype=np.float64, copy=True)

  n_objs, bars = mat.shape
  use_ind = "industry" in norm_modes
  use_cap = "mktcap" in norm_modes

  ind_arr: np.ndarray | None = None
  if use_ind:
    if industry_codes is None:
      raise ValueError(
        "Industry neutralization requested, but no industry_codes were provided."
      )
    ind_arr = np.asarray(industry_codes, dtype=np.float64)
    if ind_arr.shape != (n_objs,):
      raise ValueError(
        f"industry_codes shape mismatch: expected ({n_objs},), got {ind_arr.shape}."
      )

  cap_arr: np.ndarray | None = None
  if use_cap:
    if log_mktcap is None:
      raise ValueError(
        "Market-cap neutralization requested, but log_mktcap was not provided."
      )
    cap_arr = np.asarray(log_mktcap, dtype=np.float64)
    if cap_arr.shape != (n_objs, bars):
      raise ValueError(
        f"log_mktcap shape mismatch: expected ({n_objs}, {bars}), got {cap_arr.shape}."
      )

  if use_ind and not use_cap:
    assert ind_arr is not None
    return _demean_by_industry(np.asarray(mat, dtype=np.float64), ind_arr)

  if use_cap and not use_ind:
    assert cap_arr is not None
    return _ols_residual_1d(np.asarray(mat, dtype=np.float64), cap_arr, center=True)

  # Exact joint OLS via Frisch-Waugh-Lovell on common valid mask
  assert ind_arr is not None and cap_arr is not None
  y = np.asarray(mat, dtype=np.float64)
  valid = np.isfinite(y) & np.isfinite(cap_arr) & np.isfinite(ind_arr)[:, None]
  y_masked = np.where(valid, y, np.nan)
  x_masked = np.where(valid, cap_arr, np.nan)
  y_ind = _demean_by_industry(y_masked, ind_arr)
  x_ind = _demean_by_industry(x_masked, ind_arr)
  return _ols_residual_1d(y_ind, x_ind, center=False)


def standardize(mat: np.ndarray, method: str = "none") -> np.ndarray:
  """Cross-sectionally standardize a ``(n_objs, bars)`` factor matrix per bar.

  Args:
    mat: 2D factor matrix of shape ``(n_objs, bars)``.
    method: One of ``"none"``, ``"zscore"``, ``"rank"``.

  Returns:
    Standardized ``float64`` matrix of shape ``(n_objs, bars)``.
  """
  m = method.strip().lower()
  if m not in VALID_STANDARDIZE:
    raise ValueError(f"Invalid standardize method {method!r}. Supported: {VALID_STANDARDIZE}.")

  if m == "none" or mat.size == 0:
    return np.array(mat, dtype=np.float64, copy=True)

  n_objs, bars = mat.shape
  flat = np.ascontiguousarray(mat, dtype=np.float64).reshape(-1)
  with al.Context(groups=n_objs, flags=al.FLAG_SKIP_NAN, start=0, end=bars):
    if m == "zscore":
      out = al.CC_ZSCORE(flat)
    else:
      out = al.CC_RANK(flat)
  return np.asarray(out, dtype=np.float64).reshape(n_objs, bars)


def preprocess_factor(
  mat: np.ndarray,
  *,
  signal_mask: np.ndarray | None = None,
  winsorize_method: str = "none",
  neutralize_modes: Sequence[str] = (),
  standardize_method: str = "none",
  industry_codes: np.ndarray | None = None,
  log_mktcap: np.ndarray | None = None,
) -> np.ndarray:
  """Apply the complete cross-sectional preprocessing pipeline in deterministic order:

  ``mask -> winsorize -> neutralize -> standardize``.
  """
  arr = np.array(mat, dtype=np.float64, copy=True)
  if signal_mask is not None:
    arr = np.where(signal_mask, arr, np.nan)
  arr = winsorize(arr, method=winsorize_method)
  if neutralize_modes:
    arr = neutralize(
      arr,
      modes=neutralize_modes,
      industry_codes=industry_codes,
      log_mktcap=log_mktcap,
    )
  arr = standardize(arr, method=standardize_method)
  return arr


def combine_factors(
  processed_factors: dict[str, np.ndarray],
  *,
  method: str = "equal_zscore",
  min_ratio: float = 0.5,
  user_winsorize: str = "none",
  user_standardize: str = "none",
  signal_mask: np.ndarray | None = None,
  neutralize_modes: Sequence[str] = (),
  industry_codes: np.ndarray | None = None,
  log_mktcap: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
  """Combine multiple preprocessed factor matrices into a single equal-weight composite factor.

  Args:
    processed_factors: Mapping of ``{factor_name: matrix}`` with shape ``(n_objs, bars)``.
      Matrices should already be direction-aligned and preprocessed with user settings.
    method: Combination strategy, ``"equal_zscore"`` or ``"equal_rank"``.
    min_ratio: Minimum fraction of constituent factors required to be finite at ``(obj, bar)``
      in ``(0, 1]``. Cross-sectional entries below ``ceil(K * min_ratio)`` become ``NaN``.
    user_winsorize: User-configured winsorize method (when ``"none"`` and
      ``method == "equal_zscore"``, applies ``percentile(1%, 99%)`` automatically).
    user_standardize: User-configured standardize method (avoids redundant standardization).
    signal_mask: Optional boolean tradability mask of shape ``(n_objs, bars)``.
    neutralize_modes: Optional post-combination neutralization modes.
    industry_codes: Optional 1D industry code array of shape ``(n_objs,)``.
    log_mktcap: Optional 2D log market cap array of shape ``(n_objs, bars)``.

  Returns:
    Tuple ``(composite_matrix, combine_meta)``.
  """
  m = method.strip().lower()
  if m not in ("equal_zscore", "equal_rank"):
    raise ValueError(
      f"Invalid combine method {method!r}. Expected 'equal_zscore' or 'equal_rank'."
    )
  if len(processed_factors) < 2:
    raise ValueError(
      f"Factor combination ('--combine {m}') requires at least 2 factors, "
      f"got {len(processed_factors)}."
    )
  ratio = float(min_ratio)
  if not np.isfinite(ratio) or ratio <= 0.0 or ratio > 1.0:
    raise ValueError(f"combine_min_ratio must be in (0.0, 1.0], got {min_ratio!r}.")

  u_win = user_winsorize.strip().lower()
  u_std = user_standardize.strip().lower()
  names = list(processed_factors.keys())
  k_cnt = len(names)
  min_k = max(1, int(np.ceil(k_cnt * ratio)))

  normalized: list[np.ndarray] = []
  steps: list[str] = []

  if m == "equal_zscore":
    auto_win = u_win == "none"
    eff_win = "percentile(1%-99%)" if auto_win else u_win
    eff_std = "zscore"
    if auto_win:
      steps.append("winsorize(percentile 1%-99%)")
    elif u_win != "none":
      steps.append(f"user_winsorize({u_win})")
    steps.append("standardize(zscore)")
    for fname in names:
      arr = np.asarray(processed_factors[fname], dtype=np.float64)
      if auto_win:
        arr = winsorize(arr, method="percentile", pct_low=0.01, pct_high=0.99)
      if u_std != "zscore":
        arr = standardize(arr, method="zscore")
      normalized.append(arr)
  else:
    eff_win = u_win
    eff_std = "rank"
    if u_win != "none":
      steps.append(f"user_winsorize({u_win})")
    steps.append("standardize(rank)")
    for fname in names:
      arr = np.asarray(processed_factors[fname], dtype=np.float64)
      if u_std != "rank":
        arr = standardize(arr, method="rank")
      normalized.append(arr)

  stack = np.stack(normalized, axis=0)
  valid_mask = np.isfinite(stack)
  valid_cnt = np.sum(valid_mask, axis=0)
  sums = np.sum(np.where(valid_mask, stack, 0.0), axis=0)
  comp = np.where(valid_cnt >= min_k, sums / np.maximum(valid_cnt, 1), np.nan)
  steps.append(f"nanmean(min_k={min_k}/{k_cnt})")

  if signal_mask is not None:
    comp = np.where(signal_mask, comp, np.nan)

  norm_neut = tuple(
    dict.fromkeys(nm.strip().lower() for nm in neutralize_modes if nm and nm.strip().lower() != "none")
  )
  if norm_neut:
    comp = neutralize(
      comp,
      modes=norm_neut,
      industry_codes=industry_codes,
      log_mktcap=log_mktcap,
    )
    steps.append(f"post_neutralize({','.join(norm_neut)})")

  comp = standardize(comp, method=eff_std)
  steps.append(f"post_standardize({eff_std})")

  finite_total = int(np.sum(np.isfinite(comp)))
  if finite_total == 0:
    covs = {
      fn: round(float(np.mean(np.isfinite(processed_factors[fn]))), 4)
      for fn in names
    }
    raise ValueError(
      f"Composite factor '{m}' produced 0 finite values with min_ratio={ratio} "
      f"(requires >= {min_k}/{k_cnt} finite constituents). Constituent coverages: {covs}."
    )

  comp_mask = np.isfinite(comp)
  avg_contrib = float(np.mean(valid_cnt[comp_mask])) if np.any(comp_mask) else 0.0
  cov_mean = float(np.mean(comp_mask))

  meta: dict[str, Any] = {
    "method": m,
    "name": f"composite_{m}",
    "constituents": names,
    "n_constituents": k_cnt,
    "min_ratio": ratio,
    "min_valid_factors": min_k,
    "effective_winsorize": eff_win,
    "effective_standardize": eff_std,
    "post_neutralize": list(norm_neut),
    "pipeline": " -> ".join(steps),
    "coverage_mean": cov_mean,
    "avg_contributing_factors": avg_contrib,
  }
  return comp, meta
