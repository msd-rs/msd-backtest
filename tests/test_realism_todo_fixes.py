# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Integration tests covering backtest realism enhancements (TODO items 1-5, 7-9)."""

import datetime
import sys

import numpy as np
import polars as pl
import pytest

from mbt import (
  Account,
  DataProvider,
  Fee,
  PortfolioAccount,
  PortfolioRunner,
  PortfolioStrategy,
  Runner,
  Strategy,
)
from mbt.account import FeeItem
from mbt.factor.metrics import compute_quantile_analyses
from mbt.factor.report import FactorReport
from mbt.factor.returns import compute_forward_returns
from mbt.run.cli import _resolve_realism_params, parse_args
from mbt.run.report import (
  build_json_report,
  build_markdown_summary,
  build_portfolio_report,
  build_report,
)
from mbt.select.panel import Panel
from mbt.shared import compute_daily_volatility, compute_limit_masks, get_price_tick


def _ts_epoch(days_offsets: list[int], base_ts: int = 1_700_000_000) -> np.ndarray:
  return np.array([base_ts + d * 86400 for d in days_offsets], dtype=np.int64)


def _ts_dt64(days_offsets: list[int], base: str = "2023-11-14") -> np.ndarray:
  b = np.datetime64(base, "D")
  return np.array([b + np.timedelta64(d, "D") for d in days_offsets], dtype="datetime64[s]")


def test_fee_native_transaction_fee_no_folding():
  """Item 5: Fee.to_sim_rules preserves native transaction_fee without folding into tax."""
  fee = Fee([
    FeeItem(
      ts=0,
      commission_buy=0.0003,
      min_commission_buy=5.0,
      tax_buy=0.0,
      transaction_fee_buy=0.00002,
      commission_sell=0.0003,
      min_commission_sell=5.0,
      tax_sell=0.001,
      transaction_fee_sell=0.00002,
    )
  ])
  rules = fee.to_sim_rules()
  assert len(rules) == 1
  assert rules[0].tax_buy == pytest.approx(0.0)
  assert rules[0].transaction_fee_buy == pytest.approx(0.00002)
  assert rules[0].tax_sell == pytest.approx(0.001)
  assert rules[0].transaction_fee_sell == pytest.approx(0.00002)


def test_volume_participation_cap_and_partial_fill_diagnostics():
  """Item 1: max_participation clips buys in single & portfolio modes and logs diagnostics."""
  n = 5
  ts = _ts_dt64([0, 1, 2, 3, 4])
  p = np.full(n, 10.0, dtype=np.float64)
  vol = np.array([10_000.0, 10_000.0, 2_000.0, 10_000.0, 10_000.0], dtype=np.float64)
  amt = vol * 10.0
  dp = DataProvider(
    {
      "ts": ts.copy(),
      "price": p.copy(),
      "open": p.copy(),
      "close": p.copy(),
      "raw_vwap": p.copy(),
      "volume": vol.copy(),
      "amount": amt.copy(),
      "dividend": np.zeros(n),
      "transfer_shares": np.zeros(n),
      "right_shares": np.zeros(n),
      "right_price": np.zeros(n),
    },
    objs=["SH600000"],
  )

  class BuyOnce(Strategy):
    def execute(self, ctx):
      if ctx.bar == 1:
        ctx.buy(0, 1.0)

  # Signal at bar 1 -> wants 10,000 shares @ 10 on bar 2, but vol[2]=2000 & cap=0.5 => capped at 1,000 shares
  acc = Account(100_000.0, dp, fee=Fee.zero(), max_participation=0.5)
  runner = Runner(acc, exec_mode="next_vwap")
  runner.run(BuyOnce())

  acc0 = runner.ctx.accounts[0]
  assert acc0.position.shares == pytest.approx(1000.0)
  assert acc0.partial_fill_count == 1
  assert acc0.clipped_order_value > 80_000.0

  reports = build_report(dp, runner.ctx.accounts)
  assert reports[0].execution_diagnostics["partial_fill_count"] == 1
  md = build_markdown_summary(reports, account=acc0)
  assert "Volume Participation Clipping" in md

  # Also test open_participation_factor scaling for next_open (2000 * 0.5 * 0.2 = 200 shares)
  dp_open = DataProvider(
    {k: v.copy() for k, v in dp.data.items()},
    objs=["SH600000"],
  )
  acc_open = Account(
    100_000.0,
    dp_open,
    fee=Fee.zero(),
    max_participation=0.5,
    open_participation_factor=0.2,
  )
  r_open = Runner(acc_open, exec_mode="next_open")
  r_open.run(BuyOnce())
  assert r_open.ctx.accounts[0].position.shares == pytest.approx(200.0)


def test_sqrt_market_impact_and_causal_volatility():
  """Item 2: impact_coeff applies sqrt impact scaled by causal sigma and order/daily amount."""
  n = 30
  ts = _ts_dt64(list(range(n)))
  # Alternating +2%/-2% close prices so causal volatility is strictly positive by bar 25
  closes = np.array([10.0 * (1.02 if i % 2 == 0 else 0.98) for i in range(n)], dtype=np.float64)
  vol = np.full(n, 50_000.0, dtype=np.float64)
  amt = vol * 10.0
  p = np.full(n, 10.0, dtype=np.float64)
  vol_arr = compute_daily_volatility({"close": closes, "price": p}, groups=1, window=20)
  assert vol_arr.shape == (n,)
  assert vol_arr[-1] > 0.01

  def _run_with_impact(ic: float) -> float:
    dp = DataProvider(
      {
        "ts": ts.copy(),
        "price": p.copy(),
        "open": p.copy(),
        "close": closes.copy(),
        "raw_vwap": p.copy(),
        "volume": vol.copy(),
        "amount": amt.copy(),
        "dividend": np.zeros(n),
        "transfer_shares": np.zeros(n),
        "right_shares": np.zeros(n),
        "right_price": np.zeros(n),
      },
      objs=["SH600000"],
    )

    class BuyLate(Strategy):
      def signals(self, ctx):
        b = np.zeros(n, dtype=bool)
        b[25] = True
        return b, np.zeros(n, dtype=bool)

    acc = Account(200_000.0, dp, fee=Fee.zero(), impact_coeff=ic)
    runner = Runner(acc, exec_mode="next_vwap")
    runner.run(BuyLate())
    return runner.ctx.accounts[0].position.raw_cost_price

  p_no_impact = _run_with_impact(0.0)
  p_with_impact = _run_with_impact(1.0)
  assert p_no_impact == pytest.approx(10.0)
  assert p_with_impact > p_no_impact


def test_tick_rounding_and_limit_clamp():
  """Item 3: clamp_exec_price rounds to stock(0.01)/ETF(0.001) tick and clamps to limit bounds."""
  ticks = get_price_tick(["SH600000", "SH510300", "SZ159915"])
  assert list(ticks) == [pytest.approx(0.01), pytest.approx(0.001), pytest.approx(0.001)]

  n = 4
  ts = _ts_dt64([0, 1, 2, 3])
  p = np.array([10.0, 10.0, 10.95, 10.95], dtype=np.float64)
  data = {
    "ts": ts.copy(),
    "price": p.copy(),
    "open": p.copy(),
    "high": p.copy(),
    "low": p.copy(),
    "close": p.copy(),
    "raw_close": p.copy(),
    "raw_open": p.copy(),
    "raw_high": p.copy(),
    "raw_low": p.copy(),
    "raw_vwap": np.array([10.0, 10.0, 10.95, 10.95], dtype=np.float64),
    "dividend": np.zeros(n),
    "transfer_shares": np.zeros(n),
    "right_shares": np.zeros(n),
    "right_price": np.zeros(n),
  }
  compute_limit_masks(data, groups=1, limit_ratio=np.full(n, 0.10))
  # Prev bar 1 close=10.0 => bar 2 limit_up_price=11.00, limit_down_price=9.00
  assert data["limit_up_price"][2] == pytest.approx(11.00)
  assert data["limit_down_price"][2] == pytest.approx(9.00)

  dp = DataProvider(data, objs=["SH600000"])

  class BuyBar2(Strategy):
    def execute(self, ctx):
      if ctx.bar == 1:
        ctx.buy(0, 0.5)

  # With 2% slippage on 10.95 -> 11.169, clamped_exec_price caps it to limit_up 11.00
  acc = Account(100_000.0, dp, fee=Fee.zero(), slippage=0.02, clamp_exec_price=True)
  runner = Runner(acc, exec_mode="next_vwap", check_limit=False)
  runner.run(BuyBar2())
  assert runner.ctx.accounts[0].position.raw_cost_price == pytest.approx(11.00)


def test_differential_dividend_tax_fifo_and_parity():
  """Item 4: A-share differential dividend tax (<=30d 20%, 31-365d 10%, >365d 0%)."""
  day_offsets = [0, 5, 10, 25, 70, 400]
  ts = _ts_dt64(day_offsets)
  n = len(ts)
  p = np.full(n, 10.0, dtype=np.float64)
  div = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)

  def _make_dp():
    return DataProvider(
      {
        "ts": ts.copy(),
        "price": p.copy(),
        "open": p.copy(),
        "close": p.copy(),
        "raw_vwap": p.copy(),
        "dividend": div.copy(),
        "transfer_shares": np.zeros(n),
        "right_shares": np.zeros(n),
        "right_price": np.zeros(n),
      },
      objs=["SH600000"],
    )

  # Bar 1 sig -> buy 1000 shares @ bar 2 (day 10)
  # Bar 3 (day 25, held 15d): div 1.0, signal bar 2 sells 20% = 200 -> 20% tax = 40.0
  # Bar 4 (day 70, held 60d): signal bar 3 sells 37.5% of 800 = 300 -> 10% tax = 30.0
  # Bar 5 (day 400, held 390d): signal bar 4 sells remaining 500 -> 0% tax = 0.0
  # Total tax = 70.0
  class DivStrategy(Strategy):
    def execute(self, ctx):
      if ctx.bar == 1:
        ctx.buy(0, 1.0)
      elif ctx.bar == 2:
        ctx.sell(0, 0.2)
      elif ctx.bar == 3:
        ctx.sell(0, 0.375)
      elif ctx.bar == 4:
        ctx.sell(0, 1.0)

  dp_r = _make_dp()
  acc_r = Account(10_000.0, dp_r, fee=Fee.zero(), dividend_tax=True)
  runner = Runner(acc_r, exec_mode="next_vwap")
  runner.run(DivStrategy())
  assert runner.ctx.accounts[0].dividend_tax_paid == pytest.approx(70.0)
  assert runner.ctx.accounts[0].cash == pytest.approx(10_000.0 + 1000.0 - 70.0)

  class DivPortStrategy(PortfolioStrategy):
    def execute(self, ctx):
      if ctx.bar == 1:
        ctx.buy("SH600000", 1.0)
      elif ctx.bar == 2:
        ctx.sell("SH600000", 0.2)
      elif ctx.bar == 3:
        ctx.sell("SH600000", 0.375)
      elif ctx.bar == 4:
        ctx.sell("SH600000", 1.0)

  dp_p = _make_dp()
  p_acc = PortfolioAccount(10_000.0, dp_p, fee=Fee.zero(), dividend_tax=True)
  PortfolioRunner(p_acc, exec_mode="next_vwap").run(DivPortStrategy())
  assert p_acc.dividend_tax_paid == pytest.approx(70.0)
  assert p_acc.cash == pytest.approx(10_000.0 + 1000.0 - 70.0)


def test_strict_limit_and_signal_close_rebalance_ref_and_cli_flags(tmp_path, monkeypatch):
  """Item 7: strict_vwap_limit blocks close-sealed bars & signal_close sizes portfolio before deal_price."""
  # Close-sealed bar 1 (close == high == 11.00) while VWAP = 10.60 (well below limit)
  n = 3
  ts = _ts_dt64([0, 1, 2])
  data_base = {
    "ts": ts,
    "price": np.array([10.0, 11.0, 11.0]),
    "raw_close": np.array([10.0, 11.0, 11.0]),
    "raw_open": np.array([10.0, 10.2, 11.0]),
    "raw_high": np.array([10.0, 11.0, 11.0]),
    "raw_low": np.array([10.0, 10.2, 11.0]),
    "raw_vwap": np.array([10.0, 10.6, 11.0]),
  }
  d_normal = {k: v.copy() for k, v in data_base.items()}
  d_strict = {k: v.copy() for k, v in data_base.items()}
  compute_limit_masks(d_normal, groups=1, limit_ratio=np.full(n, 0.10), strict_vwap_limit=False)
  compute_limit_masks(d_strict, groups=1, limit_ratio=np.full(n, 0.10), strict_vwap_limit=True)
  assert d_normal["limited_vwap"][1] == 0
  assert d_strict["limited_vwap"][1] == 1

  # signal_close sizing:
  # Bar 1 sig -> Bar 2 buy 0.25 of 20,000 (= 500 shares @ 10.0, cash = 15,000).
  # Bar 2 sig (signal_close=10.0) -> Bar 3 (deal_price=20.0): rebalance target weight 0.5.
  # - 'deal' (20.0): curr_val=10k, equity=25k, tgt=12.5k, deficit=2.5k @ 20 => +100 => 600 shares.
  # - 'signal_close' (10.0): curr_val=5k, equity=20k, tgt=10k, deficit=5k @ 20 => +200 => 700 shares.
  n_r = 5
  ts_r = _ts_dt64([0, 1, 2, 3, 4])
  p_s0 = np.array([10.0, 10.0, 10.0, 20.0, 20.0], dtype=np.float64)
  vwap_s = np.array([10.0, 10.0, 10.0, 20.0, 20.0], dtype=np.float64)

  def _run_rebal(ref_mode: str) -> float:
    dp = DataProvider(
      {
        "ts": ts_r.copy(),
        "price": p_s0.copy(),
        "open": vwap_s.copy(),
        "close": p_s0.copy(),
        "raw_vwap": vwap_s.copy(),
        "dividend": np.zeros(n_r),
        "transfer_shares": np.zeros(n_r),
        "right_shares": np.zeros(n_r),
        "right_price": np.zeros(n_r),
      },
      objs=["SH600000"],
    )

    class RebalStrat(PortfolioStrategy):
      def execute(self, ctx):
        if ctx.bar == 1:
          ctx.rebalance_objs({"SH600000": 0.25})
        elif ctx.bar == 2:
          ctx.rebalance_objs({"SH600000": 0.50})

    pa = PortfolioAccount(20_000.0, dp, fee=Fee.zero(), rebalance_ref_price=ref_mode)
    PortfolioRunner(pa, exec_mode="next_vwap").run(RebalStrat())
    return float(pa.shares_array()[0])

  sh_deal = _run_rebal("deal")
  sh_sig = _run_rebal("signal_close")
  assert sh_deal == pytest.approx(600.0)
  assert sh_sig == pytest.approx(700.0)

  # CLI flags parsing
  strat_f = tmp_path / "dummy.py"
  strat_f.write_text(
    "import mbt\nclass S(mbt.Strategy):\n  def execute(self, ctx):\n    pass\n",
    encoding="utf-8",
  )
  monkeypatch.setattr(
    sys,
    "argv",
    [
      "mbt-run",
      str(strat_f),
      "-s",
      "SH600000",
      "--max-participation",
      "0.05",
      "--open-participation-factor",
      "0.2",
      "--impact-coeff",
      "0.3",
      "--clamp-price",
      "--dividend-tax",
      "--strict-limit",
      "--rebalance-ref-price",
      "signal_close",
    ],
  )
  # Patch selector execution off-line so parse_args succeeds cleanly without DB
  import mbt.select.selector as sel_mod
  monkeypatch.setattr(sel_mod.StaticSelector, "execute", lambda self, dp, objs: list(objs))
  req, _, _, _ = parse_args()
  resolved = _resolve_realism_params(req, req.strategy)
  assert resolved["max_participation"] == pytest.approx(0.05)
  assert resolved["open_participation_factor"] == pytest.approx(0.2)
  assert resolved["impact_coeff"] == pytest.approx(0.3)
  assert resolved["clamp_exec_price"] is True
  assert resolved["dividend_tax"] is True
  assert resolved["strict_limit"] is True
  assert resolved["rebalance_ref_price"] == "signal_close"


def test_forfeited_rights_diagnostics_and_report():
  """Item 8: Forfeited paid rights events/shares/loss reported across Runner, Portfolio, & Report."""
  n = 4
  ts = _ts_dt64([0, 1, 2, 3])
  p = np.array([10.0, 10.0, 10.0, 9.5], dtype=np.float64)
  rs = np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float64)
  rp = np.array([0.0, 0.0, 0.0, 8.0], dtype=np.float64)
  dp = DataProvider(
    {
      "ts": ts.copy(),
      "price": p.copy(),
      "open": p.copy(),
      "close": p.copy(),
      "raw_vwap": p.copy(),
      "dividend": np.zeros(n),
      "transfer_shares": np.zeros(n),
      "right_shares": rs.copy(),
      "right_price": rp.copy(),
    },
    objs=["SH600000"],
  )

  class BuyAllPort(PortfolioStrategy):
    def execute(self, ctx):
      if ctx.bar == 1:
        ctx.buy("SH600000", 1.0)

  pa = PortfolioAccount(10_000.0, dp, fee=Fee.zero())
  PortfolioRunner(pa, exec_mode="next_vwap").run(BuyAllPort())
  assert pa.forfeited_rights_events == 1
  assert pa.forfeited_rights_shares == pytest.approx(500.0)
  expected_loss = 500.0 * (((10.0 + 0.5 * 8.0) / 1.5) - 8.0)
  assert pa.forfeited_rights_loss == pytest.approx(expected_loss)

  reports = build_portfolio_report(dp, pa)
  jrep = build_json_report(reports)
  assert jrep["PORTFOLIO"]["execution_diagnostics"]["forfeited_rights_events"] == 1
  md = build_markdown_summary(reports, account=pa)
  assert "Forfeited Paid Rights Warning" in md
  assert "forfeited_rights_loss" in md


def test_factor_exit_mask_carryover_and_gross_vs_net():
  """Item 9: Factor forward return & tranche carry over blocked limit-down exits and compare Gross vs Net."""
  # 2 stocks x 6 bars; entry_mode="next_vwap", period=1, entry_lag=1.
  # Stock A: bar 3 is limit-down (-1) blocking exit from signal s=1 (enters bar 2 @ vwap=10, nominal exit bar 3,
  # carries over to bar 4 @ vwap=8.0 => ret = -20% instead of nan).
  dates = np.array(
    [datetime.date(2024, 1, 2) + datetime.timedelta(days=i) for i in range(6)],
    dtype="datetime64[s]",
  )
  n_objs, bars = 2, 6
  rows = []
  vwap_a = [10.0, 10.0, 10.0, 9.0, 8.0, 8.0]
  vwap_b = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
  lim_a = [0, 0, 0, -1, 0, 0]
  lim_b = [0, 0, 0, 0, 0, 0]
  for g, (obj, v_list, l_list) in enumerate([("SH600000", vwap_a, lim_a), ("SZ000001", vwap_b, lim_b)]):
    for b in range(bars):
      px = v_list[b]
      rows.append({
        "ts": dates[b],
        "obj": obj,
        "open": px,
        "high": px,
        "low": px,
        "close": px,
        "vwap": px,
        "raw_open": px,
        "raw_close": px,
        "raw_vwap": px,
        "volume": 10_000.0,
        "limited": l_list[b],
        "limited_vwap": l_list[b],
      })
  df = pl.DataFrame(rows)
  panel = Panel(df, ["SH600000", "SZ000001"], bars)
  fwd_set = compute_forward_returns(panel, periods=[1], entry="next_vwap", exclude_limit=True)

  assert fwd_set.exit_limit_filtered_ratio > 0.0
  # Signal s=1 enters bar 2 @ 10.0, nominal exit bar 3 blocked (-1), sells bar 4 @ 8.0 => -0.20
  assert fwd_set.forward_returns[1][0, 1] == pytest.approx(-0.20)

  # Quantile analysis with 2 stocks (Q2 vs Q1) passes exit_mask & generates cost_comparison
  factor = np.array([
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  ])
  qa_map = compute_quantile_analyses(factor, fwd_set, [1], n_quantiles=2, cost_bps=0.0)
  qa = qa_map[1]
  assert qa.cost_comparison["ref_cost_bps"] == pytest.approx(15.0)
  assert qa.cost_comparison["is_custom_cost"] is False
  # Carried-over drop reflected in Q2 vs Gross/Net spread
  assert qa.cost_comparison["net_top_ann_return"] <= qa.cost_comparison["gross_top_ann_return"]
  d_qa = qa.to_dict()
  assert "cost_comparison" in d_qa

  # FactorReport renders both Gross vs Net & Exit Limit-Down Blocked
  from mbt.factor.evaluator import (
    compute_ic_series,
    compute_turnover_and_autocorr,
    summarize_ic,
  )
  ic_s, ric_s = compute_ic_series(factor, fwd_set.forward_returns[1], min_obs=2)
  ic_sum = summarize_ic(ic_s, ric_s, period=1)
  rep = FactorReport(
    name="test_f",
    dates=dates,
    n_objs=n_objs,
    bars=bars,
    start_date="2024-01-02",
    end_date="2024-01-07",
    periods=(1,),
    primary_period=1,
    quantiles=2,
    entry="next_vwap",
    winsorize="none",
    standardize="none",
    neutralize=(),
    cost_bps=0.0,
    direction=1,
    benchmark="",
    ic_summaries={1: ic_sum},
    quantile_analyses={1: qa},
    turnover=compute_turnover_and_autocorr(factor, n_quantiles=2, min_obs=2),
    annual_breakdown=[],
    holdout_breakdown=None,
    industry_breakdown=[],
    diagnostics={
      "coverage_mean": 1.0,
      "coverage_min": 1.0,
      "constant_cs_days": 0,
      "suspended_ratio": fwd_set.suspended_ratio,
      "limit_filtered_ratio": fwd_set.limit_filtered_ratio,
      "exit_limit_filtered_ratio": fwd_set.exit_limit_filtered_ratio,
      "causality_check": {"status": "PASS"},
      "warnings": [],
    },
    ic_series={1: ic_s},
    rank_ic_series={1: ric_s},
  )
  md = rep.to_markdown()
  assert "Gross vs Net Comparison" in md
  assert "Limit-Down Exit Blocked" in md
