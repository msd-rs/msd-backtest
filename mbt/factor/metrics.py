# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Vectorized factor evaluation metrics: IC/RankIC, tranche quantile returns, turnover, and breakdowns."""

from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import alpha as al
import numpy as np

from mbt.factor.returns import ForwardReturnSet
from mbt.run.msd import find_date_index

TRADING_DAYS_PER_YEAR = 252.0


@dataclasses.dataclass
class ICSummary:
  """Aggregated IC and RankIC statistics for a single holding period."""

  period: int
  valid_bars: int
  ic_mean: float
  ic_std: float
  icir: float
  ic_positive_ratio: float
  rank_ic_mean: float
  rank_ic_std: float
  rank_icir: float
  ann_rank_icir: float
  rank_ic_positive_ratio: float
  rank_ic_sig_ratio: float
  t_stat: float
  nw_t_stat: float

  def to_dict(self) -> dict[str, Any]:
    return dataclasses.asdict(self)


@dataclasses.dataclass
class QuantileMetrics:
  """Return and risk statistics for a single quantile bucket or spread portfolio."""

  label: str
  mean_period_ret: float
  ann_return: float
  ann_vol: float
  sharpe: float
  max_drawdown: float
  total_return: float
  daily_turnover: float = 0.0

  def to_dict(self) -> dict[str, Any]:
    return dataclasses.asdict(self)


@dataclasses.dataclass
class QuantileAnalysis:
  """Complete quantile stratification and tranche portfolio evaluation for one period."""

  period: int
  n_quantiles: int
  quantiles: list[QuantileMetrics]
  long_short: QuantileMetrics
  long_excess_market: QuantileMetrics
  long_excess_benchmark: QuantileMetrics | None
  monotonicity: float
  quantile_navs: dict[str, np.ndarray]
  long_short_nav: np.ndarray
  long_excess_nav: np.ndarray
  market_nav: np.ndarray
  benchmark_nav: np.ndarray | None
  cost_bps: float = 0.0
  cost_comparison: dict[str, Any] = dataclasses.field(default_factory=dict)

  def to_dict(self, include_series: bool = False) -> dict[str, Any]:
    d: dict[str, Any] = {
      "period": self.period,
      "n_quantiles": self.n_quantiles,
      "monotonicity": self.monotonicity,
      "cost_bps": self.cost_bps,
      "cost_comparison": self.cost_comparison,
      "quantiles": [q.to_dict() for q in self.quantiles],
      "long_short": self.long_short.to_dict(),
      "long_excess_market": self.long_excess_market.to_dict(),
      "long_excess_benchmark": (
        self.long_excess_benchmark.to_dict() if self.long_excess_benchmark is not None else None
      ),
    }
    if include_series:
      d["quantile_navs"] = {k: v.tolist() for k, v in self.quantile_navs.items()}
      d["long_short_nav"] = self.long_short_nav.tolist()
      d["long_excess_nav"] = self.long_excess_nav.tolist()
      d["market_nav"] = self.market_nav.tolist()
      if self.benchmark_nav is not None:
        d["benchmark_nav"] = self.benchmark_nav.tolist()
    return d


@dataclasses.dataclass
class DiscretePortfolioMetrics:
  """Monthly and daily risk-return metrics for a discrete-rebalanced portfolio."""

  label: str
  ann_return: float
  ann_vol: float
  monthly_sharpe: float
  monthly_max_drawdown: float
  monthly_win_rate: float
  total_return: float
  daily_ann_return: float
  daily_sharpe: float
  daily_max_drawdown: float

  def to_dict(self) -> dict[str, Any]:
    return dataclasses.asdict(self)


@dataclasses.dataclass
class DiscreteRebalanceAnalysis:
  """Discrete fixed-period or monthly rebalance evaluation with monthly reporting."""

  rebalance_spec: str
  rebalance_period: int | None
  n_quantiles: int
  cost_bps: float
  n_rebalances: int
  n_months: int
  monthly_turnover: float
  avg_rebalance_turnover: float
  top: DiscretePortfolioMetrics
  excess_market: DiscretePortfolioMetrics
  excess_benchmark: DiscretePortfolioMetrics | None
  monthly_records: list[dict[str, Any]]
  phase_robustness: dict[str, Any] | None
  top_nav: np.ndarray
  market_nav: np.ndarray
  excess_market_nav: np.ndarray
  benchmark_nav: np.ndarray | None

  def to_dict(self, include_series: bool = False) -> dict[str, Any]:
    d: dict[str, Any] = {
      "rebalance_spec": self.rebalance_spec,
      "rebalance_period": self.rebalance_period,
      "n_quantiles": self.n_quantiles,
      "cost_bps": self.cost_bps,
      "n_rebalances": self.n_rebalances,
      "n_months": self.n_months,
      "monthly_turnover": self.monthly_turnover,
      "avg_rebalance_turnover": self.avg_rebalance_turnover,
      "top": self.top.to_dict(),
      "excess_market": self.excess_market.to_dict(),
      "excess_benchmark": (
        self.excess_benchmark.to_dict() if self.excess_benchmark is not None else None
      ),
      "monthly_records": self.monthly_records,
      "phase_robustness": self.phase_robustness,
    }
    if include_series:
      d["top_nav"] = self.top_nav.tolist()
      d["market_nav"] = self.market_nav.tolist()
      d["excess_market_nav"] = self.excess_market_nav.tolist()
      if self.benchmark_nav is not None:
        d["benchmark_nav"] = self.benchmark_nav.tolist()
    return d


def compute_ic_series(
  factor: np.ndarray,
  fwd_ret: np.ndarray,
  *,
  min_obs: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
  """Compute daily cross-sectional Pearson IC and Spearman RankIC series.

  Uses Rust-accelerated ``alpha.CC_IC`` on mutually finite observations per bar
  with average-rank tie breaking.

  Args:
    factor: 2D factor matrix of shape ``(n_objs, bars)``.
    fwd_ret: 2D forward return matrix of shape ``(n_objs, bars)``.
    min_obs: Minimum number of valid paired observations required per bar.

  Returns:
    Tuple ``(ic_series, rank_ic_series)``, each of shape ``(bars,)``.
  """
  ic, rank_ic = al.CC_IC(factor, fwd_ret, min_obs=int(min_obs))
  return np.asarray(ic, dtype=np.float64), np.asarray(rank_ic, dtype=np.float64)


def compute_rank_ic_series(
  factor: np.ndarray,
  fwd_ret: np.ndarray,
  *,
  min_obs: int = 10,
  lag: int = 0,
) -> np.ndarray:
  """Compute daily cross-sectional Spearman RankIC series via ``alpha.CC_SPEARMAN``."""
  ric = al.CC_SPEARMAN(factor, fwd_ret, min_obs=int(min_obs), lag=int(lag))
  return np.asarray(ric, dtype=np.float64)


def _newey_west_t_stat(series: np.ndarray, max_lag: int) -> float:
  """Compute Newey-West HAC t-statistic for the mean of a 1D series."""
  v = series[np.isfinite(series)]
  n = len(v)
  if n < 3:
    return 0.0
  mu = float(np.mean(v))
  dm = v - mu
  gamma0 = float(np.dot(dm, dm) / n)
  lrv = gamma0
  lags = min(max(0, int(max_lag)), n - 2)
  for lag in range(1, lags + 1):
    w = 1.0 - lag / (lags + 1.0)
    gamma_l = float(np.dot(dm[lag:], dm[:-lag]) / n)
    lrv += 2.0 * w * gamma_l
  if lrv <= 1e-18:
    return 0.0
  se = float(np.sqrt(lrv / n))
  return mu / se if se > 0.0 else 0.0


def summarize_ic(
  ic_series: np.ndarray,
  rank_ic_series: np.ndarray,
  period: int = 1,
) -> ICSummary:
  """Compute summary statistics from daily IC and RankIC time series."""
  v_ic = ic_series[np.isfinite(ic_series)]
  v_ric = rank_ic_series[np.isfinite(rank_ic_series)]
  n = len(v_ric)

  if len(v_ic) > 0:
    ic_mean = float(np.mean(v_ic))
    ic_std = float(np.std(v_ic, ddof=1)) if len(v_ic) > 1 else 0.0
    icir = ic_mean / ic_std if ic_std > 1e-12 else 0.0
    ic_pos = float(np.mean(v_ic > 0.0))
  else:
    ic_mean = ic_std = icir = ic_pos = 0.0

  if n > 0:
    ric_mean = float(np.mean(v_ric))
    ric_std = float(np.std(v_ric, ddof=1)) if n > 1 else 0.0
    ricir = ric_mean / ric_std if ric_std > 1e-12 else 0.0
    ann_ricir = ricir * float(np.sqrt(TRADING_DAYS_PER_YEAR))
    ric_pos = float(np.mean(v_ric > 0.0))
    ric_sig = float(np.mean(np.abs(v_ric) > 0.02))
    t_stat = ric_mean / (ric_std / float(np.sqrt(n))) if ric_std > 1e-12 else 0.0
    nw_t = _newey_west_t_stat(v_ric, max_lag=max(0, int(period) - 1))
  else:
    ric_mean = ric_std = ricir = ann_ricir = ric_pos = ric_sig = t_stat = nw_t = 0.0

  return ICSummary(
    period=int(period),
    valid_bars=int(n),
    ic_mean=ic_mean,
    ic_std=ic_std,
    icir=icir,
    ic_positive_ratio=ic_pos,
    rank_ic_mean=ric_mean,
    rank_ic_std=ric_std,
    rank_icir=ricir,
    ann_rank_icir=ann_ricir,
    rank_ic_positive_ratio=ric_pos,
    rank_ic_sig_ratio=ric_sig,
    t_stat=t_stat,
    nw_t_stat=nw_t,
  )


def assign_quantiles(factor: np.ndarray, n_quantiles: int = 5) -> np.ndarray:
  """Assign each valid cross-sectional observation into ``0 .. n_quantiles - 1`` bins."""
  if n_quantiles < 2:
    raise ValueError(f"n_quantiles must be >= 2, got {n_quantiles}")
  n_objs, bars = factor.shape
  flat = np.ascontiguousarray(factor, dtype=np.float64).reshape(-1)
  with al.Context(groups=n_objs, flags=al.FLAG_SKIP_NAN, start=0, end=bars):
    bins = np.asarray(al.BINS(flat, int(n_quantiles)), dtype=np.float64).reshape(n_objs, bars)

  # Exclude bars with fewer than n_quantiles valid observations
  valid_cnt = np.sum(np.isfinite(factor), axis=0)
  bins[:, valid_cnt < n_quantiles] = np.nan
  return bins


def _portfolio_stats_from_daily(
  daily_ret: np.ndarray,
  *,
  label: str,
  mean_period_ret: float,
  daily_turnover: float = 0.0,
) -> tuple[QuantileMetrics, np.ndarray]:
  """Compute annualized return, vol, Sharpe, max drawdown, and NAV from daily returns."""
  valid = np.isfinite(daily_ret)
  clean = np.where(valid, daily_ret, 0.0)
  # Guard against -100% wiping NAV negative
  clean_clipped = np.maximum(clean, -0.9999)
  nav = np.cumprod(1.0 + clean_clipped)
  n_active = int(np.sum(valid))

  if n_active == 0:
    return (
      QuantileMetrics(
        label=label,
        mean_period_ret=mean_period_ret,
        ann_return=0.0,
        ann_vol=0.0,
        sharpe=0.0,
        max_drawdown=0.0,
        total_return=0.0,
        daily_turnover=daily_turnover,
      ),
      nav,
    )

  total_ret = float(nav[-1] - 1.0)
  years = n_active / TRADING_DAYS_PER_YEAR
  ann_ret = float(nav[-1] ** (1.0 / years) - 1.0) if (years > 0.0 and nav[-1] > 0.0) else -1.0

  active_rets = daily_ret[valid]
  daily_vol = float(np.std(active_rets, ddof=1)) if n_active > 1 else 0.0
  ann_vol = daily_vol * float(np.sqrt(TRADING_DAYS_PER_YEAR))
  daily_mean = float(np.mean(active_rets))
  sharpe = (
    (daily_mean / daily_vol) * float(np.sqrt(TRADING_DAYS_PER_YEAR))
    if daily_vol > 1e-12
    else 0.0
  )

  running_max = np.maximum.accumulate(np.concatenate(([1.0], nav)))[1:]
  dd = nav / running_max - 1.0
  max_dd = float(np.min(dd)) if len(dd) > 0 else 0.0

  return (
    QuantileMetrics(
      label=label,
      mean_period_ret=float(mean_period_ret),
      ann_return=ann_ret,
      ann_vol=ann_vol,
      sharpe=sharpe,
      max_drawdown=max_dd,
      total_return=total_ret,
      daily_turnover=float(daily_turnover),
    ),
    nav,
  )


def _spearman_1d(a: np.ndarray, b: np.ndarray) -> float:
  """Spearman rank correlation between two small 1D vectors (e.g. quantile means vs rank)."""
  valid = np.isfinite(a) & np.isfinite(b)
  if int(np.sum(valid)) < 2:
    return 0.0
  av = a[valid]
  bv = b[valid]

  def _avg_ranks(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=np.float64)
    sorted_vals = arr[order]
    i = 0
    n = len(arr)
    while i < n:
      j = i + 1
      while j < n and sorted_vals[j] == sorted_vals[i]:
        j += 1
      avg_r = 0.5 * (i + j - 1)
      ranks[order[i:j]] = avg_r
      i = j
    return ranks

  ra = _avg_ranks(av)
  rb = _avg_ranks(bv)
  ra -= np.mean(ra)
  rb -= np.mean(rb)
  den = float(np.sqrt(np.dot(ra, ra) * np.dot(rb, rb)))
  if den <= 1e-12:
    return 0.0
  return float(np.dot(ra, rb) / den)


def compute_quantile_analyses(
  factor: np.ndarray,
  fwd_set: ForwardReturnSet,
  periods: Sequence[int],
  *,
  n_quantiles: int = 5,
  cost_bps: float = 0.0,
  benchmark_daily_ret: np.ndarray | None = None,
  bins: np.ndarray | None = None,
) -> dict[int, QuantileAnalysis]:
  """Evaluate stratified quantile performance across multiple holding periods in one pass.

  Simulates ``p`` overlapping equal-weight tranches via ``alpha.TRANCHE_RETURNS``
  alongside ``alpha.BUCKET_MEANS`` and ``alpha.BUCKET_TURNOVER`` so all periods
  and quantile buckets are aggregated simultaneously in Rust.
  """
  if n_quantiles < 2:
    raise ValueError(f"n_quantiles must be >= 2, got {n_quantiles}")
  p_list = [int(p) for p in periods]
  if not p_list:
    return {}

  n_objs, bars = factor.shape
  bins_arr = assign_quantiles(factor, n_quantiles=n_quantiles) if bins is None else bins

  buy_mask = fwd_set.buy_mask
  entry_mode = fwd_set.entry
  if entry_mode in ("next_vwap", "next_open", "open_close"):
    entry_ok_at_s = np.zeros((n_objs, bars), dtype=bool)
    if bars > 1:
      entry_ok_at_s[:, :-1] = buy_mask[:, 1:]
  else:
    entry_ok_at_s = buy_mask

  tranche_all = al.TRANCHE_RETURNS(
    bins_arr,
    fwd_set.step_first,
    fwd_set.step_cont,
    p_list,
    n_quantiles,
    entry_lag=fwd_set.entry_lag,
    entry_mask=entry_ok_at_s,
    exit_mask=fwd_set.sell_mask,
  )

  has_bench = benchmark_daily_ret is not None and len(benchmark_daily_ret) == bars
  b_ret: np.ndarray | None = None
  bench_nav_cached: np.ndarray | None = None
  if has_bench:
    b_ret = np.asarray(benchmark_daily_ret, dtype=np.float64)
    _, bench_nav_cached = _portfolio_stats_from_daily(
      b_ret, label="Benchmark", mean_period_ret=0.0
    )

  q_ranks = np.arange(1, n_quantiles + 1, dtype=np.float64)
  results: dict[int, QuantileAnalysis] = {}

  for pi, period in enumerate(p_list):
    fwd_ret = fwd_set.forward_returns[period]
    mkt_daily = tranche_all[pi, n_quantiles]
    _, market_nav = _portfolio_stats_from_daily(
      mkt_daily, label="Market", mean_period_ret=0.0
    )

    b_means = al.BUCKET_MEANS(bins_arr, fwd_ret, n_quantiles)
    period_turns = al.BUCKET_TURNOVER(
      bins_arr, n_quantiles, lag=period, entry_mask=entry_ok_at_s
    )

    q_daily_rets: list[np.ndarray] = []
    q_mean_fwd: list[float] = []
    q_turnovers: list[float] = []
    q_metrics: list[QuantileMetrics] = []
    q_navs: dict[str, np.ndarray] = {}

    for q in range(n_quantiles):
      label = f"Q{q + 1}"
      row_mean = b_means[q]
      fin_q = np.isfinite(row_mean)
      mean_fwd = float(np.mean(row_mean[fin_q])) if np.any(fin_q) else 0.0
      q_mean_fwd.append(mean_fwd)

      daily_turn = float(period_turns[q]) / float(period)
      q_turnovers.append(daily_turn)

      daily_r = tranche_all[pi, q]
      if cost_bps > 0.0:
        drag = 2.0 * daily_turn * float(cost_bps) * 1e-4
        daily_r = np.where(np.isfinite(daily_r), daily_r - drag, np.nan)
      else:
        daily_r = np.array(daily_r, dtype=np.float64, copy=True)
      q_daily_rets.append(daily_r)

      qm, qnav = _portfolio_stats_from_daily(
        daily_r,
        label=label,
        mean_period_ret=mean_fwd,
        daily_turnover=daily_turn,
      )
      q_metrics.append(qm)
      q_navs[label] = qnav

    top_daily = q_daily_rets[-1]
    bot_daily = q_daily_rets[0]

    ls_daily = np.where(
      np.isfinite(top_daily) & np.isfinite(bot_daily),
      top_daily - bot_daily,
      np.nan,
    )
    ls_metrics, ls_nav = _portfolio_stats_from_daily(
      ls_daily,
      label=f"Q{n_quantiles}-Q1",
      mean_period_ret=q_mean_fwd[-1] - q_mean_fwd[0],
      daily_turnover=q_turnovers[-1] + q_turnovers[0],
    )

    row_mkt_mean = b_means[n_quantiles]
    fin_m = np.isfinite(row_mkt_mean)
    mkt_mean_fwd = float(np.mean(row_mkt_mean[fin_m])) if np.any(fin_m) else 0.0

    lex_daily = np.where(
      np.isfinite(top_daily) & np.isfinite(mkt_daily),
      top_daily - mkt_daily,
      np.nan,
    )
    lex_metrics, lex_nav = _portfolio_stats_from_daily(
      lex_daily,
      label=f"Q{n_quantiles}-Mkt",
      mean_period_ret=q_mean_fwd[-1] - mkt_mean_fwd,
      daily_turnover=q_turnovers[-1],
    )

    lb_metrics: QuantileMetrics | None = None
    bench_nav: np.ndarray | None = None
    if b_ret is not None and bench_nav_cached is not None:
      bench_nav = np.array(bench_nav_cached, dtype=np.float64, copy=True)
      lb_daily = np.where(
        np.isfinite(top_daily) & np.isfinite(b_ret),
        top_daily - b_ret,
        np.nan,
      )
      lb_metrics, _ = _portfolio_stats_from_daily(
        lb_daily,
        label=f"Q{n_quantiles}-Bench",
        mean_period_ret=0.0,
        daily_turnover=q_turnovers[-1],
      )

    mono = _spearman_1d(q_ranks, np.asarray(q_mean_fwd, dtype=np.float64))

    # Gross (0 bps) vs Net (cost_bps or 15 bps default reference) side-by-side comparison
    gross_top_raw = np.array(tranche_all[pi, n_quantiles - 1], dtype=np.float64, copy=True)
    gross_bot_raw = np.array(tranche_all[pi, 0], dtype=np.float64, copy=True)
    gross_ls_raw = np.where(
      np.isfinite(gross_top_raw) & np.isfinite(gross_bot_raw),
      gross_top_raw - gross_bot_raw,
      np.nan,
    )
    gross_top_m, _ = _portfolio_stats_from_daily(
      gross_top_raw, label="GrossTop", mean_period_ret=q_mean_fwd[-1], daily_turnover=q_turnovers[-1]
    )
    gross_ls_m, _ = _portfolio_stats_from_daily(
      gross_ls_raw,
      label="GrossLS",
      mean_period_ret=q_mean_fwd[-1] - q_mean_fwd[0],
      daily_turnover=q_turnovers[-1] + q_turnovers[0],
    )
    ref_bps = float(cost_bps) if cost_bps > 0.0 else 15.0
    if cost_bps > 0.0:
      net_top_m = q_metrics[-1]
      net_ls_m = ls_metrics
    else:
      drag_top = 2.0 * q_turnovers[-1] * ref_bps * 1e-4
      drag_bot = 2.0 * q_turnovers[0] * ref_bps * 1e-4
      net_top_raw = np.where(np.isfinite(gross_top_raw), gross_top_raw - drag_top, np.nan)
      net_bot_raw = np.where(np.isfinite(gross_bot_raw), gross_bot_raw - drag_bot, np.nan)
      net_ls_raw = np.where(
        np.isfinite(net_top_raw) & np.isfinite(net_bot_raw),
        net_top_raw - net_bot_raw,
        np.nan,
      )
      net_top_m, _ = _portfolio_stats_from_daily(
        net_top_raw, label="NetTop", mean_period_ret=q_mean_fwd[-1], daily_turnover=q_turnovers[-1]
      )
      net_ls_m, _ = _portfolio_stats_from_daily(
        net_ls_raw,
        label="NetLS",
        mean_period_ret=q_mean_fwd[-1] - q_mean_fwd[0],
        daily_turnover=q_turnovers[-1] + q_turnovers[0],
      )
    cost_cmp = {
      "ref_cost_bps": ref_bps,
      "is_custom_cost": bool(cost_bps > 0.0),
      "gross_top_ann_return": gross_top_m.ann_return,
      "net_top_ann_return": net_top_m.ann_return,
      "gross_top_sharpe": gross_top_m.sharpe,
      "net_top_sharpe": net_top_m.sharpe,
      "gross_ls_ann_return": gross_ls_m.ann_return,
      "net_ls_ann_return": net_ls_m.ann_return,
      "gross_ls_sharpe": gross_ls_m.sharpe,
      "net_ls_sharpe": net_ls_m.sharpe,
    }

    results[period] = QuantileAnalysis(
      period=period,
      n_quantiles=int(n_quantiles),
      quantiles=q_metrics,
      long_short=ls_metrics,
      long_excess_market=lex_metrics,
      long_excess_benchmark=lb_metrics,
      monotonicity=mono,
      quantile_navs=q_navs,
      long_short_nav=ls_nav,
      long_excess_nav=lex_nav,
      market_nav=market_nav,
      benchmark_nav=bench_nav,
      cost_bps=float(cost_bps),
      cost_comparison=cost_cmp,
    )

  return results


def compute_quantile_analysis(
  factor: np.ndarray,
  fwd_set: ForwardReturnSet,
  period: int,
  *,
  n_quantiles: int = 5,
  cost_bps: float = 0.0,
  benchmark_daily_ret: np.ndarray | None = None,
  bins: np.ndarray | None = None,
) -> QuantileAnalysis:
  """Evaluate stratified quantile performance using non-inflating tranche portfolios.

  For holding period ``p``, simulates ``p`` overlapping equal-weight tranches
  where ``1/p`` of capital is rebalanced daily into the latest quantile bins and
  held for ``p`` trading days. This eliminates overlapping-return compounding
  inflation while removing rebalance-day start-date bias.

  Args:
    factor: Preprocessed & direction-aligned factor matrix ``(n_objs, bars)``.
    fwd_set: Precomputed :class:`ForwardReturnSet`.
    period: Holding period present in ``fwd_set.forward_returns``.
    n_quantiles: Number of quantile groups (e.g. 5 or 10).
    cost_bps: One-way transaction cost (commission + slippage + half-tax) in bps.
    benchmark_daily_ret: Optional 1D benchmark daily return array of shape ``(bars,)``.
    bins: Optional precomputed quantile bin matrix from :func:`assign_quantiles`.

  Returns:
    :class:`QuantileAnalysis` with per-quantile metrics, Long-Short, Long-Excess,
    monotonicity, and NAV time series.
  """
  p = int(period)
  return compute_quantile_analyses(
    factor,
    fwd_set,
    (p,),
    n_quantiles=n_quantiles,
    cost_bps=cost_bps,
    benchmark_daily_ret=benchmark_daily_ret,
    bins=bins,
  )[p]


def compute_turnover_and_autocorr(
  factor: np.ndarray,
  *,
  n_quantiles: int = 5,
  lags: Sequence[int] = (1, 5, 10, 20),
  min_obs: int = 10,
  bins: np.ndarray | None = None,
) -> dict[str, Any]:
  """Compute top/bottom quantile daily turnover, rank autocorrelation, and half-life."""
  bars = factor.shape[1]
  bins_arr = assign_quantiles(factor, n_quantiles=n_quantiles) if bins is None else bins
  turns_1d = al.BUCKET_TURNOVER(bins_arr, n_quantiles, lag=1)
  top_turn_1d = float(turns_1d[n_quantiles - 1])
  bot_turn_1d = float(turns_1d[0])

  autocorr: dict[int, float] = {}
  for lag in lags:
    lag_i = int(lag)
    if lag_i <= 0 or bars <= lag_i:
      continue
    ric = compute_rank_ic_series(factor, factor, min_obs=min_obs, lag=lag_i)
    v = ric[np.isfinite(ric)]
    autocorr[lag_i] = float(np.mean(v)) if len(v) > 0 else float("nan")

  half_life: float | None = None
  rho1 = autocorr.get(1)
  if rho1 is not None and np.isfinite(rho1) and 0.0 < rho1 < 0.999999:
    half_life = float(-np.log(2.0) / np.log(rho1))

  return {
    "top_daily_turnover": top_turn_1d,
    "bottom_daily_turnover": bot_turn_1d,
    "autocorrelation": autocorr,
    "half_life_days": half_life,
  }


def compute_annual_breakdown(
  dates: np.ndarray,
  ic_series: np.ndarray,
  rank_ic_series: np.ndarray,
  long_excess_nav: np.ndarray,
  period: int = 1,
) -> list[dict[str, Any]]:
  """Compute per-calendar-year IC/RankIC and Top-Market excess return breakdown."""
  n = len(dates)
  if n == 0:
    return []

  years = [str(d)[:4] for d in dates]
  unique_years = sorted(set(years))
  rows: list[dict[str, Any]] = []

  for yr in unique_years:
    idx = np.array([i for i, y in enumerate(years) if y == yr], dtype=np.int64)
    if len(idx) == 0:
      continue
    ic_sum = summarize_ic(ic_series[idx], rank_ic_series[idx], period=period)
    # Year excess return from cumulative NAV
    i0, i1 = int(idx[0]), int(idx[-1])
    base_nav = float(long_excess_nav[i0 - 1]) if i0 > 0 else 1.0
    end_nav = float(long_excess_nav[i1])
    yr_excess = (end_nav / base_nav - 1.0) if base_nav > 0.0 else 0.0

    rows.append({
      "year": yr,
      "bars": len(idx),
      "valid_ic_bars": ic_sum.valid_bars,
      "ic_mean": ic_sum.ic_mean,
      "rank_ic_mean": ic_sum.rank_ic_mean,
      "rank_icir": ic_sum.rank_icir,
      "rank_ic_positive_ratio": ic_sum.rank_ic_positive_ratio,
      "top_excess_return": yr_excess,
    })
  return rows


def _resolve_holdout_index(dates: np.ndarray, holdout: str | int) -> int:
  """Resolve a holdout date (YYYY-MM-DD) or trailing duration ('60d', '1y') to a bar index."""
  n = len(dates)
  if n < 4:
    raise ValueError(f"Insufficient bars ({n}) for holdout split '{holdout}'.")

  h_str = str(holdout).strip()
  try:
    if h_str.lower().endswith("d"):
      days = int(h_str[:-1])
      split_idx = n - days
    elif h_str.lower().endswith("y"):
      days = int(round(float(h_str[:-1]) * 250))
      split_idx = n - days
    else:
      split_idx = find_date_index(dates, h_str)
  except Exception as e:
    raise ValueError(
      f"Invalid --holdout value '{holdout}'. Expected a date string (YYYY-MM-DD), "
      "bar count (e.g. '60d'), or year duration (e.g. '1y')."
    ) from e

  if split_idx <= 1 or split_idx >= n - 1:
    start_s = str(dates[0])[:10]
    end_s = str(dates[-1])[:10]
    raise ValueError(
      f"Holdout '{holdout}' resolves to split_index={split_idx}, which leaves an empty "
      f"in-sample or out-of-sample segment within [{start_s}, {end_s}] ({n} bars)."
    )
  return int(split_idx)


def compute_holdout_breakdown(
  dates: np.ndarray,
  factor: np.ndarray,
  fwd_set: ForwardReturnSet,
  primary_period: int,
  holdout: str,
  *,
  n_quantiles: int = 5,
  cost_bps: float = 0.0,
  min_obs: int = 10,
) -> dict[str, Any]:
  """Compare In-Sample (IS) vs Out-of-Sample (OOS) factor performance at ``holdout``."""
  split_idx = _resolve_holdout_index(dates, holdout)
  split_date = str(dates[split_idx])[:10]

  def _eval_slice(sl: slice) -> dict[str, Any]:
    f_sub = factor[:, sl]
    r_sub = fwd_set.forward_returns[primary_period][:, sl]
    ic_s, ric_s = compute_ic_series(f_sub, r_sub, min_obs=min_obs)
    ic_stat = summarize_ic(ic_s, ric_s, period=primary_period)

    sub_fwd_set = ForwardReturnSet(
      periods=(primary_period,),
      entry=fwd_set.entry,
      forward_returns={primary_period: r_sub},
      signal_mask=fwd_set.signal_mask[:, sl],
      buy_mask=fwd_set.buy_mask[:, sl],
      step_first=fwd_set.step_first[:, sl],
      step_cont=fwd_set.step_cont[:, sl],
      entry_lag=fwd_set.entry_lag,
      suspended_ratio=fwd_set.suspended_ratio,
      limit_filtered_ratio=fwd_set.limit_filtered_ratio,
    )
    qa = compute_quantile_analysis(
      f_sub,
      sub_fwd_set,
      primary_period,
      n_quantiles=n_quantiles,
      cost_bps=cost_bps,
    )
    sub_dates = dates[sl]
    return {
      "start": str(sub_dates[0])[:10] if len(sub_dates) > 0 else "",
      "end": str(sub_dates[-1])[:10] if len(sub_dates) > 0 else "",
      "bars": int(len(sub_dates)),
      "rank_ic_mean": ic_stat.rank_ic_mean,
      "rank_icir": ic_stat.rank_icir,
      "ic_mean": ic_stat.ic_mean,
      "top_ann_excess": qa.long_excess_market.ann_return,
      "ls_ann_return": qa.long_short.ann_return,
      "monotonicity": qa.monotonicity,
    }

  is_stats = _eval_slice(slice(0, split_idx))
  oos_stats = _eval_slice(slice(split_idx, len(dates)))

  retention: float | None = None
  if abs(is_stats["rank_ic_mean"]) > 1e-6:
    retention = float(oos_stats["rank_ic_mean"] / is_stats["rank_ic_mean"])

  return {
    "holdout_arg": holdout,
    "split_date": split_date,
    "split_index": int(split_idx),
    "period": int(primary_period),
    "in_sample": is_stats,
    "out_of_sample": oos_stats,
    "rank_ic_retention": retention,
  }


def compute_industry_breakdown(
  factor: np.ndarray,
  fwd_ret: np.ndarray,
  industry_names: Sequence[str | None],
  *,
  min_industry_obs: int = 3,
  period: int = 1,
) -> list[dict[str, Any]]:
  """Compute average RankIC and coverage per industry."""
  groups: dict[str, list[int]] = {}
  for idx, ind in enumerate(industry_names):
    if ind:
      groups.setdefault(ind, []).append(idx)

  rows: list[dict[str, Any]] = []
  for ind_name, row_indices in sorted(groups.items()):
    if len(row_indices) < min_industry_obs:
      continue
    idx_arr = np.asarray(row_indices, dtype=np.int64)
    f_sub = factor[idx_arr, :]
    r_sub = fwd_ret[idx_arr, :]
    ic_s, ric_s = compute_ic_series(f_sub, r_sub, min_obs=min_industry_obs)
    summary = summarize_ic(ic_s, ric_s, period=period)
    valid_cnt = np.sum(np.isfinite(f_sub) & np.isfinite(r_sub), axis=0)
    rows.append({
      "industry": ind_name,
      "n_stocks": len(row_indices),
      "avg_valid_stocks": float(np.mean(valid_cnt)),
      "valid_bars": summary.valid_bars,
      "rank_ic_mean": summary.rank_ic_mean,
      "rank_icir": summary.rank_icir,
      "ic_mean": summary.ic_mean,
    })

  rows.sort(key=lambda r: r["rank_ic_mean"], reverse=True)
  return rows


def compute_factor_correlation_matrix(
  factors: dict[str, np.ndarray],
  *,
  min_obs: int = 10,
) -> dict[str, dict[str, float]]:
  """Compute pairwise average cross-sectional Spearman rank correlation matrix."""
  names = list(factors.keys())
  if not names:
    return {}
  corr_arr = al.CC_SPEARMAN_MATRIX([factors[n] for n in names], min_obs=int(min_obs))
  return {
    ni: {nj: float(corr_arr[i, j]) for j, nj in enumerate(names)}
    for i, ni in enumerate(names)
  }


def parse_discrete_rebalance(spec: int | str | None) -> int | str | None:
  """Parse ``discrete_rebalance`` specification into positive int bars, ``"month"``, or ``None``.

  Raises:
    ValueError: On non-positive integers, booleans, or unrecognized strings.
  """
  if spec is None:
    return None
  if isinstance(spec, bool):
    raise ValueError(f"Invalid discrete_rebalance value {spec!r}: expected positive int or 'month'.")
  if isinstance(spec, (int, np.integer)):
    val = int(spec)
    if val <= 0:
      raise ValueError(f"discrete_rebalance must be >= 1, got {val}.")
    return val
  if isinstance(spec, str):
    s = spec.strip().lower()
    if s in ("", "none"):
      return None
    if s in ("month", "monthly"):
      return "month"
    if s.isdigit():
      val = int(s)
      if val <= 0:
        raise ValueError(f"discrete_rebalance must be >= 1, got {val}.")
      return val
    raise ValueError(
      f"Invalid discrete_rebalance {spec!r}. Expected a positive integer (e.g. '20') or 'month'."
    )
  raise ValueError(
    f"Invalid discrete_rebalance type {type(spec).__name__}: expected int, str, or None."
  )


def _build_rebalance_bars(
  dates: np.ndarray,
  mode: int | str,
  *,
  offset: int = 0,
) -> np.ndarray:
  """Return sorted signal bar indices where portfolio rebalancing is triggered."""
  bars = len(dates)
  if bars == 0:
    return np.empty(0, dtype=np.int64)
  if mode == "month":
    ym = [str(d)[:7] for d in dates]
    sig_bars = [0]
    for i in range(bars - 1):
      if ym[i] != ym[i + 1]:
        sig_bars.append(i)
    return np.array(sorted(set(sig_bars)), dtype=np.int64)
  step = int(mode)
  off = int(offset) % step
  return np.arange(off, bars, step, dtype=np.int64)


def _discrete_metrics_from_returns(
  monthly_rets: np.ndarray,
  daily_rets: np.ndarray,
  *,
  label: str,
) -> DiscretePortfolioMetrics:
  """Compute monthly-compounded and daily reference risk-return metrics."""
  daily_qm, _ = _portfolio_stats_from_daily(daily_rets, label=label, mean_period_ret=0.0)
  m_valid = monthly_rets[np.isfinite(monthly_rets)]
  n_m = len(m_valid)
  if n_m == 0:
    return DiscretePortfolioMetrics(
      label=label,
      ann_return=0.0,
      ann_vol=0.0,
      monthly_sharpe=0.0,
      monthly_max_drawdown=0.0,
      monthly_win_rate=0.0,
      total_return=0.0,
      daily_ann_return=daily_qm.ann_return,
      daily_sharpe=daily_qm.sharpe,
      daily_max_drawdown=daily_qm.max_drawdown,
    )

  m_clipped = np.maximum(m_valid, -0.9999)
  m_nav = np.cumprod(1.0 + m_clipped)
  total_ret = float(m_nav[-1] - 1.0)
  years = n_m / 12.0
  ann_ret = float(m_nav[-1] ** (1.0 / years) - 1.0) if (years > 0.0 and m_nav[-1] > 0.0) else -1.0

  m_std = float(np.std(m_valid, ddof=1)) if n_m > 1 else 0.0
  ann_vol = m_std * float(np.sqrt(12.0))
  m_mean = float(np.mean(m_valid))
  sr_month = (m_mean / m_std) * float(np.sqrt(12.0)) if m_std > 1e-12 else 0.0

  running_max = np.maximum.accumulate(np.concatenate(([1.0], m_nav)))[1:]
  dd = m_nav / running_max - 1.0
  max_dd_month = float(np.min(dd)) if len(dd) > 0 else 0.0
  win_rate = float(np.mean(m_valid > 0.0))

  return DiscretePortfolioMetrics(
    label=label,
    ann_return=ann_ret,
    ann_vol=ann_vol,
    monthly_sharpe=sr_month,
    monthly_max_drawdown=max_dd_month,
    monthly_win_rate=win_rate,
    total_return=total_ret,
    daily_ann_return=daily_qm.ann_return,
    daily_sharpe=daily_qm.sharpe,
    daily_max_drawdown=daily_qm.max_drawdown,
  )


def _simulate_discrete_path(
  dates: np.ndarray,
  bins_arr: np.ndarray,
  fwd_set: ForwardReturnSet,
  rebal_signal_bars: np.ndarray,
  *,
  n_quantiles: int,
  cost_bps: float,
  benchmark_daily_ret: np.ndarray | None,
) -> dict[str, Any]:
  """Simulate a single discrete buy-and-hold path with exact rebalance turnover & cost."""
  n_objs, bars = bins_arr.shape
  buy_mask = fwd_set.buy_mask
  if fwd_set.entry in ("next_vwap", "next_open", "open_close"):
    entry_ok_at_s = np.zeros((n_objs, bars), dtype=bool)
    if bars > 1:
      entry_ok_at_s[:, :-1] = buy_mask[:, 1:]
  else:
    entry_ok_at_s = buy_mask

  entry_lag = int(fwd_set.entry_lag)
  valid_signals = [int(s) for s in rebal_signal_bars if 0 <= int(s) + entry_lag < bars]

  top_daily = np.full(bars, np.nan, dtype=np.float64)
  mkt_daily = np.full(bars, np.nan, dtype=np.float64)
  rebal_turn_bar = np.zeros(bars, dtype=np.float64)
  rebal_turnovers: list[float] = []

  w_prev_top: np.ndarray | None = None
  w_prev_mkt: np.ndarray | None = None

  for k, s_k in enumerate(valid_signals):
    d_start = s_k + entry_lag
    d_end = (valid_signals[k + 1] + entry_lag - 1) if k + 1 < len(valid_signals) else (bars - 1)
    if d_start > d_end:
      continue

    top_mask = (bins_arr[:, s_k] == float(n_quantiles - 1)) & entry_ok_at_s[:, s_k]
    top_cnt = int(np.sum(top_mask))
    w_target_top = (
      np.where(top_mask, 1.0 / float(top_cnt), 0.0) if top_cnt > 0 else None
    )

    mkt_mask = np.isfinite(bins_arr[:, s_k]) & entry_ok_at_s[:, s_k]
    mkt_cnt = int(np.sum(mkt_mask))
    w_target_mkt = (
      np.where(mkt_mask, 1.0 / float(mkt_cnt), 0.0) if mkt_cnt > 0 else None
    )

    turn_top = 0.0
    if k >= 1:
      if w_prev_top is not None and w_target_top is not None:
        turn_top = 0.5 * float(np.sum(np.abs(w_target_top - w_prev_top)))
      elif w_prev_top is not None and w_target_top is None:
        turn_top = 0.5
      elif w_prev_top is None and w_target_top is not None:
        turn_top = 0.5
      rebal_turn_bar[d_start] += turn_top
      rebal_turnovers.append(turn_top)

    w_top = w_target_top.copy() if w_target_top is not None else None
    w_mkt = w_target_mkt.copy() if w_target_mkt is not None else None

    for d in range(d_start, d_end + 1):
      r_vec = fwd_set.step_first[:, d] if d == d_start else fwd_set.step_cont[:, d]
      r_fin = np.isfinite(r_vec)
      r_clean = np.where(r_fin, np.maximum(r_vec, -0.9999), 0.0)

      if w_top is not None and np.any(r_fin & (w_top > 0.0)):
        port_ret = float(np.dot(w_top, r_clean))
        if d == d_start and k >= 1 and cost_bps > 0.0:
          port_ret -= 2.0 * turn_top * float(cost_bps) * 1e-4
        top_daily[d] = port_ret
        w_new = w_top * (1.0 + r_clean)
        w_sum = float(np.sum(w_new))
        w_top = (w_new / w_sum) if w_sum > 1e-12 else None

      if w_mkt is not None and np.any(r_fin & (w_mkt > 0.0)):
        mkt_ret = float(np.dot(w_mkt, r_clean))
        mkt_daily[d] = mkt_ret
        w_m_new = w_mkt * (1.0 + r_clean)
        w_m_sum = float(np.sum(w_m_new))
        w_mkt = (w_m_new / w_m_sum) if w_m_sum > 1e-12 else None

    w_prev_top = w_top
    w_prev_mkt = w_mkt

  ex_mkt_daily = np.where(
    np.isfinite(top_daily) & np.isfinite(mkt_daily),
    top_daily - mkt_daily,
    np.nan,
  )

  has_bench = benchmark_daily_ret is not None and len(benchmark_daily_ret) == bars
  b_ret = np.asarray(benchmark_daily_ret, dtype=np.float64) if has_bench else None
  ex_bench_daily = (
    np.where(np.isfinite(top_daily) & np.isfinite(b_ret), top_daily - b_ret, np.nan)
    if b_ret is not None
    else None
  )

  _, top_nav = _portfolio_stats_from_daily(top_daily, label=f"Q{n_quantiles}", mean_period_ret=0.0)
  _, market_nav = _portfolio_stats_from_daily(mkt_daily, label="Market", mean_period_ret=0.0)
  _, ex_mkt_nav = _portfolio_stats_from_daily(ex_mkt_daily, label=f"Q{n_quantiles}-Mkt", mean_period_ret=0.0)
  bench_nav: np.ndarray | None = None
  if b_ret is not None:
    _, bench_nav = _portfolio_stats_from_daily(b_ret, label="Benchmark", mean_period_ret=0.0)

  # Aggregate calendar-month metrics strictly over months with active holding returns
  ym_list = [str(d)[:7] for d in dates]
  month_order: list[str] = []
  month_indices: dict[str, list[int]] = {}
  for idx, ym in enumerate(ym_list):
    if ym not in month_indices:
      month_order.append(ym)
      month_indices[ym] = []
    month_indices[ym].append(idx)

  monthly_records: list[dict[str, Any]] = []
  m_top_rets: list[float] = []
  m_ex_mkt_rets: list[float] = []
  m_ex_bench_rets: list[float] = []
  m_turns: list[float] = []
  cum_top = 1.0
  cum_ex_mkt = 1.0

  for ym in month_order:
    idxs = np.asarray(month_indices[ym], dtype=np.int64)
    t_sub = top_daily[idxs]
    m_sub = mkt_daily[idxs]
    active = np.isfinite(t_sub) & np.isfinite(m_sub)
    if not np.any(active):
      continue
    t_act = np.maximum(t_sub[active], -0.9999)
    m_act = np.maximum(m_sub[active], -0.9999)
    top_m = float(np.prod(1.0 + t_act) - 1.0)
    mkt_m = float(np.prod(1.0 + m_act) - 1.0)
    ex_mkt_m = top_m - mkt_m
    turn_m = float(np.sum(rebal_turn_bar[idxs]))

    cum_top *= max(1.0 + top_m, 1e-4)
    cum_ex_mkt *= max(1.0 + ex_mkt_m, 1e-4)

    bench_m: float | None = None
    ex_bench_m: float | None = None
    if b_ret is not None:
      b_sub = b_ret[idxs]
      b_act_mask = active & np.isfinite(b_sub)
      if np.any(b_act_mask):
        b_act = np.maximum(b_sub[b_act_mask], -0.9999)
        bench_m = float(np.prod(1.0 + b_act) - 1.0)
        ex_bench_m = top_m - bench_m
        m_ex_bench_rets.append(ex_bench_m)

    m_top_rets.append(top_m)
    m_ex_mkt_rets.append(ex_mkt_m)
    m_turns.append(turn_m)
    monthly_records.append({
      "month": ym,
      "bars": int(np.sum(active)),
      "top_ret": top_m,
      "market_ret": mkt_m,
      "excess_mkt_ret": ex_mkt_m,
      "benchmark_ret": bench_m,
      "excess_bench_ret": ex_bench_m,
      "turnover": turn_m,
      "top_nav": cum_top,
      "excess_mkt_nav": cum_ex_mkt,
    })

  m_top_arr = np.asarray(m_top_rets, dtype=np.float64)
  m_ex_mkt_arr = np.asarray(m_ex_mkt_rets, dtype=np.float64)

  top_metrics = _discrete_metrics_from_returns(m_top_arr, top_daily, label=f"Q{n_quantiles}")
  ex_mkt_metrics = _discrete_metrics_from_returns(
    m_ex_mkt_arr, ex_mkt_daily, label=f"Q{n_quantiles}-Mkt"
  )
  ex_bench_metrics: DiscretePortfolioMetrics | None = None
  if ex_bench_daily is not None and m_ex_bench_rets:
    ex_bench_metrics = _discrete_metrics_from_returns(
      np.asarray(m_ex_bench_rets, dtype=np.float64),
      ex_bench_daily,
      label=f"Q{n_quantiles}-Bench",
    )

  monthly_turnover = float(np.mean(m_turns)) if m_turns else 0.0
  avg_rebal_turnover = float(np.mean(rebal_turnovers)) if rebal_turnovers else 0.0

  return {
    "n_rebalances": len(valid_signals),
    "n_months": len(monthly_records),
    "monthly_turnover": monthly_turnover,
    "avg_rebalance_turnover": avg_rebal_turnover,
    "top": top_metrics,
    "excess_market": ex_mkt_metrics,
    "excess_benchmark": ex_bench_metrics,
    "monthly_records": monthly_records,
    "top_nav": top_nav,
    "market_nav": market_nav,
    "excess_market_nav": ex_mkt_nav,
    "benchmark_nav": bench_nav,
  }


def compute_discrete_rebalance_analysis(
  dates: np.ndarray,
  factor: np.ndarray,
  fwd_set: ForwardReturnSet,
  rebalance: int | str,
  *,
  n_quantiles: int = 5,
  cost_bps: float = 0.0,
  benchmark_daily_ret: np.ndarray | None = None,
  bins: np.ndarray | None = None,
) -> DiscreteRebalanceAnalysis:
  """Evaluate top-quantile discrete periodic rebalancing with buy-and-hold drift and monthly metrics.

  Args:
    dates: 1D date array aligned to ``factor`` bars.
    factor: Preprocessed & direction-aligned factor matrix ``(n_objs, bars)``.
    fwd_set: Precomputed :class:`ForwardReturnSet`.
    rebalance: Positive integer trading-day interval or ``"month"`` for calendar month-end.
    n_quantiles: Number of quantile buckets (default 5).
    cost_bps: One-way transaction cost in bps deducted on actual rebalance bars.
    benchmark_daily_ret: Optional 1D benchmark daily return series of shape ``(bars,)``.
    bins: Optional precomputed quantile matrix from :func:`assign_quantiles`.

  Returns:
    :class:`DiscreteRebalanceAnalysis` with monthly KPIs (``Rex_ann``, ``SR_month``,
    ``Turnover_month``, ``MaxDD_month``), monthly breakdown, and phase-robustness stats.
  """
  parsed = parse_discrete_rebalance(rebalance)
  if parsed is None:
    raise ValueError("compute_discrete_rebalance_analysis requires a non-empty rebalance schedule.")

  bins_arr = assign_quantiles(factor, n_quantiles=n_quantiles) if bins is None else bins
  rebal_spec = "month" if parsed == "month" else f"{parsed}d"
  rebal_period = None if parsed == "month" else int(parsed)

  sig_bars = _build_rebalance_bars(dates, parsed, offset=0)
  primary = _simulate_discrete_path(
    dates,
    bins_arr,
    fwd_set,
    sig_bars,
    n_quantiles=n_quantiles,
    cost_bps=cost_bps,
    benchmark_daily_ret=benchmark_daily_ret,
  )

  phase_robustness: dict[str, Any] | None = None
  if rebal_period is not None and rebal_period > 1:
    if rebal_period <= 60:
      offsets = list(range(rebal_period))
    else:
      offsets = sorted({0, *{int(round(x)) for x in np.linspace(0, rebal_period - 1, 20)}})

    rex_vals: list[float] = []
    sr_vals: list[float] = []
    dd_vals: list[float] = []
    turn_vals: list[float] = []

    for off in offsets:
      if off == 0:
        sim = primary
      else:
        off_bars = _build_rebalance_bars(dates, rebal_period, offset=off)
        sim = _simulate_discrete_path(
          dates,
          bins_arr,
          fwd_set,
          off_bars,
          n_quantiles=n_quantiles,
          cost_bps=cost_bps,
          benchmark_daily_ret=benchmark_daily_ret,
        )
      rex_vals.append(float(sim["excess_market"].ann_return))
      sr_vals.append(float(sim["excess_market"].monthly_sharpe))
      dd_vals.append(float(sim["excess_market"].monthly_max_drawdown))
      turn_vals.append(float(sim["monthly_turnover"]))

    def _agg(vals: list[float]) -> dict[str, float]:
      arr = np.asarray(vals, dtype=np.float64)
      return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
      }

    phase_robustness = {
      "n_phases": len(offsets),
      "offsets": offsets,
      "rex_ann": _agg(rex_vals),
      "sr_month": _agg(sr_vals),
      "max_dd_month": _agg(dd_vals),
      "turnover_month": _agg(turn_vals),
    }

  return DiscreteRebalanceAnalysis(
    rebalance_spec=rebal_spec,
    rebalance_period=rebal_period,
    n_quantiles=int(n_quantiles),
    cost_bps=float(cost_bps),
    n_rebalances=primary["n_rebalances"],
    n_months=primary["n_months"],
    monthly_turnover=primary["monthly_turnover"],
    avg_rebalance_turnover=primary["avg_rebalance_turnover"],
    top=primary["top"],
    excess_market=primary["excess_market"],
    excess_benchmark=primary["excess_benchmark"],
    monthly_records=primary["monthly_records"],
    phase_robustness=phase_robustness,
    top_nav=primary["top_nav"],
    market_nav=primary["market_nav"],
    excess_market_nav=primary["excess_market_nav"],
    benchmark_nav=primary["benchmark_nav"],
  )
