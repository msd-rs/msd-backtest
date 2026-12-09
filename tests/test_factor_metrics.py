# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Unit tests for IC/RankIC, tranche quantile portfolios, turnover, holdout, and performance."""

from __future__ import annotations

import time
import numpy as np
import pytest

from mbt.factor import (
  DiscreteRebalanceAnalysis,
  Factor,
  FactorReport,
  MultiFactorReport,
  compute_discrete_rebalance_analysis,
  compute_forward_returns,
  compute_ic_series,
  compute_quantile_analysis,
  evaluate_panel,
  parse_discrete_rebalance,
)
from mbt.select.panel import Panel


def _make_monotone_panel(n_objs: int = 20, bars: int = 60) -> tuple[Panel, np.ndarray]:
  """Synthetic panel where stock i has deterministic daily drift proportional to i."""
  dates = np.arange(
    np.datetime64("2024-01-01"),
    np.datetime64("2024-01-01") + np.timedelta64(bars, "D"),
  )
  # Stock i grows at daily rate r_i = -0.005 + i * 0.001 (strictly increasing with i)
  rates = np.array([-0.005 + i * 0.001 for i in range(n_objs)], dtype=np.float64)
  t_idx = np.arange(bars, dtype=np.float64)[None, :]
  open_ = 10.0 * np.power(1.0 + rates[:, None], t_idx)
  close = open_ * (1.0 + 0.3 * rates[:, None])
  high = np.maximum(open_, close) * 1.005
  low = np.minimum(open_, close) * 0.995
  vol = np.full((n_objs, bars), 1e6, dtype=np.float64)
  objs = [f"SH60{i:04d}" for i in range(n_objs)]
  panel = Panel(
    {
      "ts": np.tile(dates, (n_objs, 1)),
      "open": open_,
      "high": high,
      "low": low,
      "close": close,
      "raw_open": open_,
      "raw_high": high,
      "raw_low": low,
      "raw_close": close,
      "vwap": close,
      "raw_vwap": close,
      "volume": vol,
      "amount": vol * close,
      "total_shares": np.full((n_objs, bars), 1e8, dtype=np.float64),
      "limited": np.zeros((n_objs, bars), dtype=np.int32),
    },
    objs,
    bars,
  )
  # Perfect causal factor: stock index i (known at t=0, no future dependence)
  perfect_signal = np.repeat(np.arange(n_objs, dtype=np.float64)[:, None], bars, axis=1)
  return panel, perfect_signal


def test_perfect_monotone_factor_ic_and_monotonicity_and_direction():
  panel, signal = _make_monotone_panel(n_objs=20, bars=60)

  class IndexFactor(Factor):
    name = "perfect_alpha"
    def compute(self, p: Panel) -> np.ndarray:
      return signal[:, : p.bars]

  rep = evaluate_panel(
    IndexFactor(),
    panel,
    periods=(1, 5, 10),
    primary_period=5,
    quantiles=5,
    entry="next_open",
    causality_check=True,
  )
  assert isinstance(rep, FactorReport)
  assert rep.diagnostics["causality_check"]["status"] == "PASS"

  for p in (1, 5, 10):
    assert rep.ic_summaries[p].rank_ic_mean == pytest.approx(1.0, abs=1e-6)
    assert rep.ic_summaries[p].ic_mean > 0.98
    assert rep.quantile_analyses[p].monotonicity == pytest.approx(1.0, abs=1e-6)
    assert rep.quantile_analyses[p].long_short.ann_return > 0.0
    assert rep.quantile_analyses[p].long_excess_market.ann_return > 0.0

  # Negative direction flips the signal so monotonicity becomes -1 -> flipped back to +1
  class ReverseFactor(Factor):
    name = "rev_alpha"
    direction = -1
    def compute(self, p: Panel) -> np.ndarray:
      return -signal[:, : p.bars]

  rep_rev = evaluate_panel(
    ReverseFactor(),
    panel,
    periods=(1, 5),
    primary_period=5,
    quantiles=5,
    entry="next_open",
  )
  assert isinstance(rep_rev, FactorReport)
  assert rep_rev.primary_ic.rank_ic_mean == pytest.approx(1.0, abs=1e-6)
  assert rep_rev.primary_quantile.monotonicity == pytest.approx(1.0, abs=1e-6)


def test_tranche_portfolio_has_no_overlapping_compounding_inflation():
  """Constant +1%/day growth must yield ~1.01^T NAV regardless of holding period p=1, 5, or 20."""
  n_objs, bars = 15, 50
  dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-01-01") + np.timedelta64(bars, "D"))
  t_idx = np.arange(bars, dtype=np.float64)[None, :]
  open_ = 10.0 * np.power(1.01, t_idx) * np.ones((n_objs, 1))
  close = open_ * 1.002
  objs = [f"SH60{i:04d}" for i in range(n_objs)]
  panel = Panel(
    {
      "ts": np.tile(dates, (n_objs, 1)),
      "open": open_,
      "high": close,
      "low": open_,
      "close": close,
      "raw_close": close,
      "vwap": close,
      "raw_vwap": close,
      "volume": np.full((n_objs, bars), 1e6),
      "limited": np.zeros((n_objs, bars), dtype=np.int32),
    },
    objs,
    bars,
  )
  factor_mat = np.repeat(np.arange(n_objs, dtype=np.float64)[:, None], bars, axis=1)
  fwd_set = compute_forward_returns(panel, periods=(1, 5, 20), entry="next_open")

  qa1 = compute_quantile_analysis(factor_mat, fwd_set, 1, n_quantiles=5)
  qa5 = compute_quantile_analysis(factor_mat, fwd_set, 5, n_quantiles=5)
  qa20 = compute_quantile_analysis(factor_mat, fwd_set, 20, n_quantiles=5)

  # Active trading days for next_open open-to-open steps: bars - 2 (entry_lag=1, last bar has no next open)
  expected_nav = 1.01 ** (bars - 2)
  assert qa1.quantile_navs["Q5"][-1] == pytest.approx(expected_nav, rel=1e-5)
  assert qa5.quantile_navs["Q5"][-1] == pytest.approx(expected_nav, rel=1e-5)
  assert qa20.quantile_navs["Q5"][-1] == pytest.approx(expected_nav, rel=1e-5)


def test_entry_modes_limit_mask_cost_drag_holdout_industry_and_multifactor():
  panel, signal = _make_monotone_panel(n_objs=20, bars=80)
  # Inject limit-up on bar 10 for stock 19 and verify exclude_limit filters bar 9 signal
  limited = panel.column("limited").copy()
  limited[19, 10] = 1
  panel_lim = Panel(
    {**{c: panel.column(c) for c in panel.columns}, "limited": limited},
    panel.objs,
    panel.bars,
  )

  fwd_excl = compute_forward_returns(panel_lim, periods=(1, 5), entry="open_close", exclude_limit=True)
  fwd_incl = compute_forward_returns(panel_lim, periods=(1, 5), entry="open_close", exclude_limit=False)
  assert np.isnan(fwd_excl.forward_returns[1][19, 9])
  assert np.isfinite(fwd_incl.forward_returns[1][19, 9])

  # Default next_vwap entry mode + rejected 'close' mode
  fwd_vwap = compute_forward_returns(panel_lim, periods=(5,))
  assert fwd_vwap.entry == "next_vwap"
  assert np.isnan(fwd_vwap.forward_returns[5][19, 9])
  assert np.isfinite(fwd_vwap.forward_returns[5][0, 0])

  with pytest.raises(ValueError, match="removed"):
    compute_forward_returns(panel_lim, periods=(5,), entry="close")

  # Multi-factor evaluation with holdout, cost drag, and industry breakdown
  rng = np.random.default_rng(123)
  noise = rng.normal(0.0, 3.0, size=(20, 80))

  class MultiDemo(Factor):
    def compute(self, p: Panel) -> dict[str, np.ndarray]:
      return {
        "strong": signal[:, : p.bars],
        "noisy": signal[:, : p.bars] + noise[:, : p.bars],
      }

  ind_map = {obj: ("银行" if i < 10 else "电子") for i, obj in enumerate(panel.objs)}
  rep_no_cost = evaluate_panel(
    MultiDemo(),
    panel,
    periods=(1, 5),
    primary_period=5,
    quantiles=5,
    holdout="25d",
    cost_bps=0.0,
    industry_map=ind_map,
    by_industry=True,
  )
  rep_with_cost = evaluate_panel(
    MultiDemo(),
    panel,
    periods=(1, 5),
    primary_period=5,
    quantiles=5,
    holdout="25d",
    cost_bps=25.0,
    industry_map=ind_map,
    by_industry=True,
  )

  assert isinstance(rep_no_cost, MultiFactorReport)
  assert isinstance(rep_with_cost, MultiFactorReport)
  assert rep_no_cost.correlation_matrix["strong"]["strong"] == pytest.approx(1.0)
  assert 0.3 < rep_no_cost.correlation_matrix["strong"]["noisy"] < 1.0

  noisy_0 = next(r for r in rep_no_cost.reports if r.name == "noisy")
  noisy_c = next(r for r in rep_with_cost.reports if r.name == "noisy")
  assert noisy_c.primary_quantile.quantiles[-1].total_return < noisy_0.primary_quantile.quantiles[-1].total_return
  assert noisy_0.holdout_breakdown is not None
  assert noisy_0.holdout_breakdown["in_sample"]["bars"] > 0
  assert noisy_0.holdout_breakdown["out_of_sample"]["bars"] > 0
  assert len(noisy_0.industry_breakdown) == 2


def test_factor_evaluation_performance_baseline():
  """200 stocks x 250 bars full multi-horizon evaluation + causality probe must finish < 3s."""
  rng = np.random.default_rng(99)
  n_objs, bars = 200, 250
  dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-01-01") + np.timedelta64(bars, "D"))
  rets = rng.normal(0.0002, 0.02, size=(n_objs, bars))
  close = 15.0 * np.cumprod(1.0 + rets, axis=1)
  open_ = close * (1.0 + rng.normal(0.0, 0.003, size=(n_objs, bars)))
  vol = rng.uniform(1e5, 5e6, size=(n_objs, bars))
  panel = Panel(
    {
      "ts": np.tile(dates, (n_objs, 1)),
      "open": open_,
      "high": np.maximum(open_, close) * 1.01,
      "low": np.minimum(open_, close) * 0.99,
      "close": close,
      "raw_close": close,
      "vwap": close,
      "raw_vwap": close,
      "volume": vol,
      "total_shares": np.full((n_objs, bars), 1e8),
      "limited": np.zeros((n_objs, bars), dtype=np.int32),
    },
    [f"SH60{i:04d}" for i in range(n_objs)],
    bars,
  )

  class MomFactor(Factor):
    name = "mom20"
    def compute(self, p: Panel) -> np.ndarray:
      c = p.column("close")
      out = np.full_like(c, np.nan)
      if p.bars > 20:
        out[:, 20:] = c[:, 20:] / c[:, :-20] - 1.0
      return out

  t0 = time.perf_counter()
  rep = evaluate_panel(
    MomFactor(),
    panel,
    periods=(1, 5, 10, 20),
    quantiles=5,
    winsorize="mad",
    neutralize=("mktcap",),
    causality_check=True,
  )
  elapsed = time.perf_counter() - t0
  assert isinstance(rep, FactorReport)
  assert elapsed < 3.0, f"Factor evaluation took too long: {elapsed:.2f}s"


def test_discrete_rebalance_buy_and_hold_drift_turnover_and_cost():
  # 4 stocks, 5 bars; entry="next_vwap" (entry_lag=1 -> d_start = s + 1, step at d is vwap[d+1]/vwap[d]-1)
  # Bar 1->2: stock 2 doubles (+100%), stock 3 flat (0%) -> Q2=[2,3] drift from [0.5,0.5] to [2/3,1/3]
  # Bar 2->3: stock 2 flat (0%), stock 3 +50% -> Q2 return = (1/3)*0.5 = 1/6, weight drifts to [4/7, 3/7]
  # Rebalance at s=2 -> d_start=3 (bar 3->4): Q2 stays [2,3] -> turnover T_1 = 0.5*(|0.5-4/7|+|0.5-3/7|) = 1/14
  dates = np.array(
    [
      np.datetime64("2024-01-02"),
      np.datetime64("2024-01-03"),
      np.datetime64("2024-01-04"),
      np.datetime64("2024-01-05"),
      np.datetime64("2024-01-08"),
    ]
  )
  vwap = np.array([
    [10.0, 10.0, 10.0, 10.0, 10.0],
    [10.0, 10.0, 10.0, 10.0, 10.0],
    [10.0, 10.0, 20.0, 20.0, 20.0],
    [10.0, 10.0, 10.0, 15.0, 15.0],
  ], dtype=np.float64)
  panel = Panel(
    {
      "ts": np.tile(dates, (4, 1)),
      "open": vwap.copy(),
      "high": vwap.copy(),
      "low": vwap.copy(),
      "close": vwap.copy(),
      "raw_close": vwap.copy(),
      "vwap": vwap.copy(),
      "raw_vwap": vwap.copy(),
      "volume": np.full((4, 5), 1e6, dtype=np.float64),
      "limited": np.zeros((4, 5), dtype=np.int32),
    },
    ["SH600000", "SH600001", "SH600002", "SH600003"],
    5,
  )
  factor_mat = np.repeat(np.array([[1.0], [2.0], [3.0], [4.0]]), 5, axis=1)
  fwd_set = compute_forward_returns(panel, periods=(1, 2), entry="next_vwap", exclude_limit=False)

  dr_zero_cost = compute_discrete_rebalance_analysis(
    dates,
    factor_mat,
    fwd_set,
    2,
    n_quantiles=2,
    cost_bps=0.0,
  )
  assert isinstance(dr_zero_cost, DiscreteRebalanceAnalysis)
  assert "long_short" not in dr_zero_cost.to_dict()
  assert dr_zero_cost.avg_rebalance_turnover == pytest.approx(1.0 / 14.0, rel=1e-6)
  # Total top return across bars 1..4: (1 + 0.5) * (1 + 1/6) - 1 = 0.75
  assert dr_zero_cost.top.total_return == pytest.approx(0.75, rel=1e-6)

  # Now test exact rebalance-day cost deduction when swapping completely from [2,3] to [0,1] at s=2 (d_start=3)
  swap_factor = factor_mat.copy()
  swap_factor[:, 2:] = np.array([[4.0], [3.0], [2.0], [1.0]])
  dr_with_cost = compute_discrete_rebalance_analysis(
    dates,
    swap_factor,
    fwd_set,
    2,
    n_quantiles=2,
    cost_bps=50.0,
  )
  assert dr_with_cost.avg_rebalance_turnover == pytest.approx(1.0, rel=1e-6)
  # On bar 3 (gross return 0.0), cost = 2 * 1.0 * 50 * 1e-4 = 0.01 -> total = (1 + 0.75) * (1 - 0.01) - 1
  assert dr_with_cost.top.total_return == pytest.approx(1.75 * 0.99 - 1.0, rel=1e-6)


def test_discrete_rebalance_month_and_phase_robustness():
  # Multi-month weekday trading calendar across 5 months (~110 bars)
  bdates = np.arange(np.datetime64("2024-01-02"), np.datetime64("2024-06-05"))
  bdates = bdates[np.isin(np.arange(len(bdates)) % 7, [0, 1, 2, 3, 4])]
  bars = len(bdates)
  n_objs = 20
  rates = np.array([-0.002 + i * 0.0004 for i in range(n_objs)], dtype=np.float64)
  t_idx = np.arange(bars, dtype=np.float64)[None, :]
  open_ = 10.0 * np.power(1.0 + rates[:, None], t_idx)
  close = open_ * (1.0 + 0.2 * rates[:, None])
  panel = Panel(
    {
      "ts": np.tile(bdates, (n_objs, 1)),
      "open": open_,
      "high": np.maximum(open_, close) * 1.005,
      "low": np.minimum(open_, close) * 0.995,
      "close": close,
      "raw_close": close,
      "vwap": close,
      "raw_vwap": close,
      "volume": np.full((n_objs, bars), 1e6),
      "limited": np.zeros((n_objs, bars), dtype=np.int32),
    },
    [f"SH60{i:04d}" for i in range(n_objs)],
    bars,
  )

  # Make signal noisy/oscillating so different offsets can produce phase sensitivity warning (warning-only!)
  rng = np.random.default_rng(123)
  base_sig = np.repeat(np.arange(n_objs, dtype=np.float64)[:, None], bars, axis=1)
  base_sig[:, ::20] = rng.normal(0.0, 1.0, size=(n_objs, len(range(0, bars, 20))))

  class SigFactor(Factor):
    name = "sig"
    def compute(self, p: Panel) -> np.ndarray:
      return base_sig[:, : p.bars]

  rep_20 = evaluate_panel(
    SigFactor(),
    panel,
    periods=(1, 5),
    primary_period=5,
    discrete_rebalance=20,
    causality_check=False,
  )
  assert isinstance(rep_20, FactorReport)
  dr20 = rep_20.discrete_rebalance
  assert dr20 is not None
  assert dr20.rebalance_spec == "20d"
  assert dr20.phase_robustness is not None
  assert dr20.phase_robustness["n_phases"] == 20
  assert len(dr20.monthly_records) >= 4
  assert any("start-date sensitivity" in w for w in rep_20.diagnostics["warnings"])

  # Monthly schedule
  rep_m = evaluate_panel(
    SigFactor(),
    panel,
    periods=(1, 5),
    primary_period=5,
    discrete_rebalance="month",
    causality_check=False,
  )
  assert isinstance(rep_m, FactorReport)
  drm = rep_m.discrete_rebalance
  assert drm is not None
  assert drm.rebalance_spec == "month"
  assert drm.phase_robustness is None
  assert drm.n_months >= 4

  with pytest.raises(ValueError, match="discrete_rebalance"):
    parse_discrete_rebalance(0)
  with pytest.raises(ValueError, match="Invalid discrete_rebalance"):
    parse_discrete_rebalance("weekly")
