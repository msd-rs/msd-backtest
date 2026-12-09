# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Regression tests for P0/P1 backtest realism fixes."""

from __future__ import annotations

import sys
import numpy as np
import pytest

from mbt import (
  ACTION_BUY,
  ACTION_KEEP,
  ACTION_SELL,
  Account,
  Context,
  DataProvider,
  Fee,
  PortfolioAccount,
  PortfolioContext,
  PortfolioRunner,
  PortfolioStrategy,
  Runner,
  Strategy,
)
from mbt.run.backend import RunRequest
from mbt.run.cli import _execute_on_dp, parse_args
from mbt.run.report import build_markdown_summary
from mbt.shared.exec_mode import compute_limit_masks, resolve_deal_prices


def test_slippage_unit_tolerance_cli_and_execute_wiring(tmp_path, monkeypatch):
  strat_file = tmp_path / "dummy_port.py"
  strat_file.write_text(
    """
import mbt

class DummyPort(mbt.PortfolioStrategy):
  def execute(self, ctx):
    if ctx.bar == 1:
      ctx.rebalance_objs({"SH600000": 0.5})
""",
    encoding="utf-8",
  )

  monkeypatch.delenv("MSD_BT_SLIPPAGE", raising=False)
  monkeypatch.setattr(
    sys,
    "argv",
    [
      "mbt.run.cli",
      str(strat_file),
      "-s",
      "SH600000",
      "--slippage",
      "0.002",
      "-a",
      "unit=200",
      "tolerance=0.02",
    ],
  )
  req, _, _, fee = parse_args()
  assert req.slippage == pytest.approx(0.002)

  n = 4
  prices = np.full(n, 10.0, dtype=np.float64)
  zeros = np.zeros(n, dtype=np.float64)
  dp_p = DataProvider(
    {
      "ts": np.arange(n, dtype=np.int64) * 86400,
      "open": prices.copy(),
      "close": prices.copy(),
      "price": prices.copy(),
      "raw_vwap": prices.copy(),
      "volume": np.full(n, 1e6),
      "dividend": zeros.copy(),
      "transfer_shares": zeros.copy(),
      "right_shares": zeros.copy(),
      "right_price": zeros.copy(),
    },
    objs=["SH600000"],
  )

  req.cash = 10_000.0  # type: ignore[attr-defined]
  req.benchmark = ""
  reports, _, p_acc = _execute_on_dp(req, dp_p, Fee.zero(), "next_vwap")
  assert isinstance(p_acc, PortfolioAccount)
  assert p_acc.slippage == pytest.approx(0.002)
  assert p_acc.unit == 200
  assert p_acc.tolerance == pytest.approx(0.02)
  assert len(p_acc.records) == 1
  # 50% of 10,000 = 5,000; exec_price = 10.0 * 1.002 = 10.02; unit=200 -> 400 shares
  assert p_acc.records[0].exec_price == pytest.approx(10.02)
  assert p_acc.records[0].shares == 400.0

  md = build_markdown_summary(reports, account=p_acc)
  assert "**Slippage**: `0.20%`" in md

  # Single-stock Runner path also receives slippage and unit
  class SingleStrat(Strategy):
    def execute(self, ctx: Context):
      if ctx.bar == 1:
        ctx.buy(0, 1.0)

  dp_s = DataProvider(
    {
      "ts": np.arange(n, dtype=np.int64) * 86400,
      "open": prices.copy(),
      "close": prices.copy(),
      "price": prices.copy(),
      "raw_vwap": prices.copy(),
      "volume": np.full(n, 1e6),
      "dividend": zeros.copy(),
      "transfer_shares": zeros.copy(),
      "right_shares": zeros.copy(),
      "right_price": zeros.copy(),
    },
    objs=["SH600000"],
  )
  req_s = RunRequest(SingleStrat(), ["SH600000"], start="2024-01-01", end="2024-01-10")
  req_s.portfolio = False
  req_s.cash = 10_000.0  # type: ignore[attr-defined]
  req_s.slippage = 0.002
  req_s.unit = 200
  req_s.benchmark = ""
  _, _, s_acc = _execute_on_dp(req_s, dp_s, Fee.zero(), "next_vwap")
  assert isinstance(s_acc, Account)
  assert s_acc.slippage == pytest.approx(0.002)
  assert s_acc.unit == 200
  # 10,000 / 10.02 = 998 -> rounded down to unit=200 -> 800 shares
  assert dp_s.all("action_shares")[2] == 800.0

  # Fail-fast on invalid slippage or unit
  req_bad = RunRequest(SingleStrat(), ["SH600000"], start="2024-01-01", end="2024-01-10")
  req_bad.slippage = -0.01
  with pytest.raises(ValueError, match="slippage"):
    _execute_on_dp(req_bad, dp_s, Fee.zero(), "next_vwap")

  req_bad_u = RunRequest(SingleStrat(), ["SH600000"], start="2024-01-01", end="2024-01-10")
  req_bad_u.unit = 0
  with pytest.raises(ValueError, match="unit"):
    _execute_on_dp(req_bad_u, dp_s, Fee.zero(), "next_vwap")


def test_bar_by_bar_post_fill_visibility_and_universe_no_lookahead():
  # Bar 0: 10.0
  # Bar 1: signal to buy @ bar 2
  # Bar 2: fills at raw_vwap=10.0, closes at 9.0 (-10% intraday drop!) -> execute(2) must see shares>0 & trigger sell!
  # Bar 3: sell fills at raw_vwap=9.0 -> execute(3) must see shares==0!
  raw_close = np.array([10.0, 10.0, 9.0, 9.0, 9.0], dtype=np.float64)
  raw_vwap = np.array([10.0, 10.0, 10.0, 9.0, 9.0], dtype=np.float64)
  zeros = np.zeros(5, dtype=np.float64)

  def make_dp():
    return DataProvider(
      {
        "ts": np.arange(5, dtype=np.int64) * 86400,
        "open": raw_vwap.copy(),
        "high": np.maximum(raw_close, raw_vwap),
        "low": np.minimum(raw_close, raw_vwap),
        "close": raw_close.copy(),
        "price": raw_close.copy(),
        "raw_vwap": raw_vwap.copy(),
        "volume": np.full(5, 1e6),
        "dividend": zeros.copy(),
        "transfer_shares": zeros.copy(),
        "right_shares": zeros.copy(),
        "right_price": zeros.copy(),
      },
      objs=["SH600000"],
    )

  r_obs: list[tuple[int, float, float, int]] = []
  p_obs: list[tuple[int, float, float, int]] = []

  class IntradayStopSingle(Strategy):
    def execute(self, ctx: Context):
      pos = ctx.position(0)
      r_obs.append((ctx.bar, pos.shares, ctx.holding_ror(0), ctx.holding_days(0)))
      if ctx.bar == 1:
        ctx.buy(0, 1.0)
      elif pos.shares > 0 and ctx.holding_ror(0) <= -0.08:
        ctx.sell(0, 1.0)

  class IntradayStopPortfolio(PortfolioStrategy):
    def execute(self, ctx: PortfolioContext):  # type: ignore[override]
      pos = ctx.position("SH600000")
      p_obs.append((ctx.bar, pos.shares, ctx.holding_ror("SH600000"), ctx.holding_days("SH600000")))
      if ctx.bar == 1:
        ctx.buy("SH600000", 1.0)
      elif pos.shares > 0 and ctx.holding_ror("SH600000") <= -0.08:
        ctx.sell("SH600000", 1.0)

  dp_r = make_dp()
  Runner(Account(10_000.0, dp_r, fee=Fee.zero())).run(IntradayStopSingle())

  dp_p = make_dp()
  p_acc = PortfolioAccount(10_000.0, dp_p, fee=Fee.zero())
  PortfolioRunner(p_acc).run(IntradayStopPortfolio())

  # Bar 2 immediately observes 1000 shares bought @ 10.0, marked at 9.0 (-10%), holding_days=0
  assert r_obs == p_obs
  assert r_obs[1] == (2, 1000.0, pytest.approx(-0.10), 0)
  assert r_obs[2] == (3, 0.0, 0.0, 0)
  assert dp_r.all("actions").tolist() == [0, 0, ACTION_BUY, ACTION_SELL, 0]
  assert p_acc.records[0].bar == 2
  assert p_acc.records[1].bar == 3

  # Universe change at bar 2 must NOT retroactively block bar 1's buy executing at bar 2!
  dp_u = make_dp()
  p_acc_u = PortfolioAccount(10_000.0, dp_u, fee=Fee.zero())

  class UniverseLagStrat(PortfolioStrategy):
    def execute(self, ctx: PortfolioContext):  # type: ignore[override]
      if ctx.bar == 1:
        ctx.set_universe(["SH600000"])
        ctx.buy("SH600000", 1.0)
      elif ctx.bar == 2:
        # Bar 1's buy already filled on bar 2; clearing universe now only blocks future buys (bar 2+)
        assert ctx.position("SH600000").shares == 1000.0
        ctx.set_universe([])
        ctx.sell("SH600000", 1.0)
      elif ctx.bar == 3:
        # Try buying after universe was cleared at bar 2 -> blocked by buy() guard
        ctx.buy("SH600000", 1.0)

  PortfolioRunner(p_acc_u).run(UniverseLagStrat())
  assert len(p_acc_u.records) == 2
  assert p_acc_u.records[0].action == "BUY" and p_acc_u.records[0].bar == 2
  assert p_acc_u.records[1].action == "SELL" and p_acc_u.records[1].bar == 3


def test_limit_masks_half_up_rounding_eps_t_word_and_zero_ratio():
  # 3 independent 2-bar stocks (groups=3, bars=2):
  # Group 0: prev=10.15 -> 10% half-up limit_up = 11.17 (banker's np.round gives 11.16)
  #          raw_vwap = 11.17 - 1e-6 (float noise) -> still detected as limited_vwap == 1
  # Group 1: prev=5.05 -> 10% half-up limit_down = 4.55 (banker's np.round gives 4.54)
  #          T-word limit-down: open=4.60, high=4.60, low=4.55, close=4.55, vwap=4.554 (within 0.005)
  #          -> limited == -1, limited_open == 0, limited_vwap == -1
  # Group 2: prev=10.00 -> limit_up=11.00; afternoon seal (open=10.20, low=10.10, close=11.00, vwap=10.60)
  #          -> limited == 1, limited_open == 0, limited_vwap == 0 (unless strict_vwap_limit=True)
  data = {
    "raw_open": np.array([10.15, 11.17, 5.05, 4.60, 10.00, 10.20], dtype=np.float64),
    "raw_high": np.array([10.15, 11.17, 5.05, 4.60, 10.00, 11.00], dtype=np.float64),
    "raw_low": np.array([10.15, 11.10, 5.05, 4.55, 10.00, 10.10], dtype=np.float64),
    "raw_close": np.array([10.15, 11.17, 5.05, 4.55, 10.00, 11.00], dtype=np.float64),
    "close": np.array([10.15, 11.17, 5.05, 4.55, 10.00, 11.00], dtype=np.float64),
    "raw_vwap": np.array([10.15, 11.17 - 1e-6, 5.05, 4.554, 10.00, 10.60], dtype=np.float64),
  }
  compute_limit_masks(data, groups=3, limit_ratio=np.full(6, 0.1))
  assert data["limited"].tolist() == [0, 1, 0, -1, 0, 1]
  assert data["limited_open"].tolist() == [0, 1, 0, 0, 0, 0]
  assert data["limited_vwap"].tolist() == [0, 1, 0, -1, 0, 0]

  data_strict = dict(data)
  compute_limit_masks(data_strict, groups=3, limit_ratio=np.full(6, 0.1), strict_vwap_limit=True)
  assert data_strict["limited_vwap"].tolist() == [0, 1, 0, -1, 0, 1]

  # limit_ratio == 0.0 (e.g. indices / unlimited bars) never triggers limit masks
  data_zero = dict(data)
  compute_limit_masks(data_zero, groups=3, limit_ratio=np.zeros(6))
  assert data_zero["limited"].tolist() == [0, 0, 0, 0, 0, 0]
  assert data_zero["limited_open"].tolist() == [0, 0, 0, 0, 0, 0]
  assert data_zero["limited_vwap"].tolist() == [0, 0, 0, 0, 0, 0]


def test_next_open_skips_zero_volume_suspended_bar():
  # Bar 2 is suspended (volume == 0.0) even though stale raw_open == 10.0 is present
  raw_open = np.array([10.0, 10.0, 10.0, 11.0], dtype=np.float64)
  raw_close = np.array([10.0, 10.0, 10.0, 11.0], dtype=np.float64)
  volume = np.array([1e6, 1e6, 0.0, 1e6], dtype=np.float64)
  zeros = np.zeros(4, dtype=np.float64)

  deal = resolve_deal_prices({"raw_open": raw_open, "volume": volume}, "next_open")
  assert np.isnan(deal[2])
  assert deal[3] == 11.0

  def make_dp():
    return DataProvider(
      {
        "ts": np.arange(4, dtype=np.int64) * 86400,
        "open": raw_open.copy(),
        "raw_open": raw_open.copy(),
        "close": raw_close.copy(),
        "price": raw_close.copy(),
        "volume": volume.copy(),
        "dividend": zeros.copy(),
        "transfer_shares": zeros.copy(),
        "right_shares": zeros.copy(),
        "right_price": zeros.copy(),
      },
      objs=["SH600000"],
    )

  class BuyBar1Fast(Strategy):
    def signals(self, ctx: Context):
      return np.array([False, True, False, False]), np.zeros(4, dtype=bool)

  class BuyBar1Exec(Strategy):
    def execute(self, ctx: Context):
      if ctx.bar == 1:
        ctx.buy(0, 1.0)

  class BuyBar1Port(PortfolioStrategy):
    def execute(self, ctx: PortfolioContext):  # type: ignore[override]
      if ctx.bar == 1:
        ctx.buy("SH600000", 1.0)

  dp_f = make_dp()
  Runner(Account(10_000.0, dp_f, fee=Fee.zero()), exec_mode="next_open").run(BuyBar1Fast())
  assert dp_f.all("actions")[2] == ACTION_KEEP

  dp_e = make_dp()
  Runner(Account(10_000.0, dp_e, fee=Fee.zero()), exec_mode="next_open").run(BuyBar1Exec())
  assert dp_e.all("actions")[2] == ACTION_KEEP

  dp_p = make_dp()
  p_acc = PortfolioAccount(10_000.0, dp_p, fee=Fee.zero())
  PortfolioRunner(p_acc, exec_mode="next_open").run(BuyBar1Port())
  assert len(p_acc.records) == 0
