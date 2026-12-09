# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Unit tests for Panel vectorized helpers, evaluator auto memory_pool, and AST perf advisories."""

from __future__ import annotations

from pathlib import Path

import alpha as al
import numpy as np
import pytest

from mbt.factor import Factor, FactorReport, check_factor_performance, evaluate_panel
from mbt.factor.evaluator import _auto_memory_pool
from mbt.select.panel import Panel


def _make_panel(
  n_objs: int = 4,
  bars: int = 10,
  dates: np.ndarray | None = None,
) -> Panel:
  if dates is None:
    dates = np.arange(
      np.datetime64("2024-01-01"),
      np.datetime64("2024-01-01") + np.timedelta64(bars, "D"),
    )
  close = np.tile(np.arange(1.0, bars + 1.0, dtype=np.float64), (n_objs, 1))
  open_ = close * 0.99
  low = close * 0.98
  high = close * 1.01
  report_ts = np.full((n_objs, bars), np.datetime64("NaT", "us"))
  return Panel(
    {
      "ts": np.tile(dates.astype("datetime64[us]"), (n_objs, 1)),
      "open": open_,
      "high": high,
      "low": low,
      "close": close,
      "raw_close": close,
      "vwap": close,
      "raw_vwap": close,
      "volume": np.full((n_objs, bars), 1e5, dtype=np.float64),
      "limited": np.zeros((n_objs, bars), dtype=np.int32),
      "report_ts": report_ts,
    },
    [f"SH60000{i}" for i in range(n_objs)],
    bars,
  )


def test_panel_backfill_basic_slice_and_validation():
  p = _make_panel(n_objs=3, bars=6)
  sparse = np.array(
    [
      [np.nan, 1.5, np.nan, np.nan, 2.5, np.nan],
      [10.0, np.nan, 20.0, np.nan, np.nan, np.nan],
      [np.nan, np.nan, np.nan, np.nan, np.nan, 3.0],
    ],
    dtype=np.float64,
  )
  filled = p.backfill(sparse)
  expected = np.array(
    [
      [np.nan, 1.5, 1.5, 1.5, 2.5, 2.5],
      [10.0, 10.0, 20.0, 20.0, 20.0, 20.0],
      [np.nan, np.nan, np.nan, np.nan, np.nan, 3.0],
    ],
    dtype=np.float64,
  )
  np.testing.assert_allclose(filled, expected, equal_nan=True)

  # Column name overload and non-contiguous panel.slice() view
  sub = p.slice(1, 5, objs=["SH600000", "SH600002"])
  sub_filled = sub.backfill("close")
  assert sub_filled.shape == (2, 4)
  assert sub_filled.flags.c_contiguous

  # 1D buffer accepted
  flat_filled = p.backfill(sparse.reshape(-1))
  np.testing.assert_allclose(flat_filled, expected, equal_nan=True)

  with pytest.raises(ValueError, match="shape mismatch"):
    p.backfill(np.zeros((2, 6)))
  with pytest.raises(ValueError, match="length mismatch"):
    p.backfill(np.zeros(5))


def test_panel_change_points_nat_and_float():
  p = _make_panel(n_objs=2, bars=6)
  rt = p.column("report_ts").copy()
  d1 = np.datetime64("2024-03-31", "us")
  d2 = np.datetime64("2024-06-30", "us")
  # Row 0: [NaT, NaT, d1, d1, d2, NaT] -> changes at bars 2, 4 (NaT->NaT & d2->NaT ignored!)
  rt[0, 2] = d1
  rt[0, 3] = d1
  rt[0, 4] = d2
  # Row 1: [d1, NaT, NaT, d2, d2, d2] -> without include_initial: bar 3; with include_initial: bars 0, 3
  rt[1, 0] = d1
  rt[1, 3:] = d2

  p_rt = Panel({"ts": p.column("ts"), "report_ts": rt, "sig": np.array([
    [np.nan, np.nan, 1.0, 1.0, 2.0, np.nan],
    [5.0, np.nan, np.nan, 6.0, 6.0, 6.0],
  ])}, p.objs, 6)

  rows, cols = p_rt.change_points("report_ts")
  assert list(zip(rows.tolist(), cols.tolist())) == [(0, 2), (0, 4), (1, 3)]

  rows_init, cols_init = p_rt.change_points("report_ts", include_initial=True)
  assert list(zip(rows_init.tolist(), cols_init.tolist())) == [(0, 2), (0, 4), (1, 0), (1, 3)]

  # Float NaN column
  s_rows, s_cols = p_rt.change_points("sig")
  assert list(zip(s_rows.tolist(), s_cols.tolist())) == [(0, 2), (0, 4), (1, 3)]

  # Single-bar panel edge case
  p_one = p_rt.slice(0, 1)
  r1, c1 = p_one.change_points("report_ts", include_initial=True)
  assert list(zip(r1.tolist(), c1.tolist())) == [(1, 0)]
  r0, c0 = p_one.change_points("report_ts", include_initial=False)
  assert r0.size == 0 and c0.size == 0


def test_panel_month_end_indices():
  # Jan 30, Jan 31 (Wed, month-end), Feb 01, Feb 28 (Wed, not month-end since Feb 29 is Thu leap day!)
  dates = np.array(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-28"], dtype="datetime64[D]")
  p = _make_panel(n_objs=2, bars=4, dates=dates)
  me = p.month_end_indices()
  assert me.tolist() == [1]

  # Extend to Feb 29 (Thu, last business day of Feb 2024)
  dates_full = np.array(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-29"], dtype="datetime64[D]")
  p_full = _make_panel(n_objs=2, bars=4, dates=dates_full)
  assert p_full.month_end_indices().tolist() == [1, 3]

  # Missing ts column
  p_no_ts = Panel({"close": np.ones((2, 3))}, ["A", "B"], 3)
  with pytest.raises(ValueError, match="without 'ts'"):
    p_no_ts.month_end_indices()


def test_panel_expand_bars():
  p = _make_panel(n_objs=2, bars=7)
  idx = np.array([1, 4], dtype=np.intp)
  compact = np.array([[10.0, 20.0], [np.nan, 50.0]], dtype=np.float64)

  expanded = p.expand_bars(compact, idx, backfill=True)
  expected = np.array(
    [
      [np.nan, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0],
      [np.nan, np.nan, np.nan, np.nan, 50.0, 50.0, 50.0],
    ],
    dtype=np.float64,
  )
  np.testing.assert_allclose(expanded, expected, equal_nan=True)

  sparse = p.expand_bars(compact, idx, backfill=False)
  expected_sparse = np.array(
    [
      [np.nan, 10.0, np.nan, np.nan, 20.0, np.nan, np.nan],
      [np.nan, np.nan, np.nan, np.nan, 50.0, np.nan, np.nan],
    ],
    dtype=np.float64,
  )
  np.testing.assert_allclose(sparse, expected_sparse, equal_nan=True)

  # Empty bar_indices
  empty_exp = p.expand_bars(np.empty((2, 0)), np.empty(0, dtype=np.intp))
  assert empty_exp.shape == (2, 7) and np.all(np.isnan(empty_exp))

  with pytest.raises(ValueError, match="strictly increasing"):
    p.expand_bars(compact, np.array([4, 1]))
  with pytest.raises(ValueError, match="out of bounds"):
    p.expand_bars(compact, np.array([1, 7]))
  with pytest.raises(ValueError, match="shape mismatch"):
    p.expand_bars(np.zeros((2, 3)), idx)


def test_check_factor_performance_advisories():
  bad_src = """
import numpy as np
from mbt.factor import Factor
class BadPerf(Factor):
  def compute(self, panel):
    n, t = panel.n_objs, panel.bars
    report_ts = panel.column("report_ts")
    close = panel.column("close")
    for g in range(n):
      r = report_ts[g]
      _ = np.flatnonzero(r[1:] != r[:-1])
    idx = np.maximum.accumulate(np.arange(t)[None, :], axis=1)
    ff = np.take_along_axis(close, idx, axis=1)
    _ = np.einsum("nt,ti,tj->nij", ff, np.ones((t, 2)), np.ones((t, 2)))
    return ff
"""
  warnings = check_factor_performance(bad_src, filename="bad.py")
  assert len(warnings) == 4
  joined = "\n".join(warnings)
  assert "maximum.accumulate" in joined
  assert "einsum" in joined
  assert "NaT != NaT" in joined
  assert "Per-stock Python loop" in joined

  good_src = """
import numpy as np
from mbt.factor import Factor
class GoodPerf(Factor):
  def compute(self, panel):
    ev_g, ev_t0 = panel.change_points("report_ts")
    buf = np.full((panel.n_objs, panel.bars), np.nan, dtype=np.float64)
    buf[ev_g, ev_t0] = 1.0
    return panel.backfill(buf)
"""
  assert check_factor_performance(good_src, filename="good.py") == []

  opt_path = Path("/home/jia/temp/qwtest/outputs/momentum/momentum_family_opt.py")
  if opt_path.exists():
    assert check_factor_performance(opt_path.read_text(encoding="utf-8"), filename=str(opt_path)) == []


def test_auto_memory_pool_threshold(monkeypatch):
  # Below 32 MiB threshold -> nullcontext (pool stays inactive)
  al.disable_mem_pool()
  with _auto_memory_pool(100, 100):
    stats = al.mem_pool_stats()
    assert stats["active_handler"] == "default_allocator"

  # Above 32 MiB threshold -> pool activates inside context and restores outside
  monkeypatch.setenv("ALPHA_MEM_POOL_MB", "64")
  with _auto_memory_pool(5000, 1000):
    stats = al.mem_pool_stats()
    assert stats["active_scopes"] >= 1
    assert stats["max_bytes"] == 64 * 1024 * 1024
  assert al.mem_pool_stats()["active_scopes"] == 0

  # Explicit disable via ALPHA_MEM_POOL_MB=0
  monkeypatch.setenv("ALPHA_MEM_POOL_MB", "0")
  with _auto_memory_pool(5000, 1000):
    assert al.mem_pool_stats()["active_scopes"] == 0

  # Evaluate small panel end-to-end with helper methods
  p = _make_panel(n_objs=10, bars=90)
  # Add cross-sectional differentiation across stocks
  cs_scale = np.arange(1.0, 11.0, dtype=np.float64)[:, None]

  class HelperFactor(Factor):
    name = "helper_test"
    def compute(self, panel: Panel) -> np.ndarray:
      me = panel.month_end_indices()
      return panel.expand_bars(panel.column("close")[:, me] * cs_scale, me)

  rep = evaluate_panel(
    HelperFactor(),
    p,
    periods=(1, 5),
    primary_period=1,
    quantiles=2,
    min_obs=2,
    causality_check=True,
  )
  assert isinstance(rep, FactorReport)
  assert rep.diagnostics["causality_check"]["status"] == "PASS"
