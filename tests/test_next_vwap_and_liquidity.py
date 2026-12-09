# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Tests for next_vwap execution, Option B limit masks, Fail-Fast checks, and liquidity warnings."""

from __future__ import annotations

import json
import numpy as np
import pytest
from alpha.sim import MarketData, SimConfig, Simulator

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
from mbt.factor import compute_forward_returns, evaluate_panel
from mbt.factor.factor import Factor
from mbt.factor.returns import build_tradability_masks
from mbt.select.panel import Panel
from mbt.run.report import build_json_report, build_markdown_summary, build_portfolio_report, build_report
from mbt.server.config import SystemDefaults, load_server_config
from mbt.shared import (
  apply_price_adjustment,
  compute_limit_masks,
  resolve_deal_prices,
  resolve_limited_array,
)


def test_next_vwap_parity_across_all_engines_with_corp_actions():
  # Bar 0: 10.0
  # Bar 1: signal generated; close=10.5
  # Bar 2: fills at raw_vwap=10.2, closes at 11.0 (marked to market at 11.0!)
  # Bar 3: ex-date div=0.5, trans=0.2 (10送2), raw_close=9.0
  # Bar 4: raw_close=9.9, raw_vwap=9.8 -> sell signal at bar 3 fills at bar 4 raw_vwap=9.8
  raw_close = np.array([10.0, 10.5, 11.0, 9.0, 9.9], dtype=np.float64)
  raw_open = np.array([10.0, 10.2, 10.4, 9.1, 9.7], dtype=np.float64)
  raw_high = np.array([10.1, 10.6, 11.1, 9.2, 10.0], dtype=np.float64)
  raw_low = np.array([9.9, 10.1, 10.0, 8.9, 9.6], dtype=np.float64)
  vol = np.full(5, 1_000_000.0, dtype=np.float64)
  raw_vwap = np.array([10.0, 10.4, 10.2, 9.05, 9.8], dtype=np.float64)
  div = np.array([0.0, 0.0, 0.0, 0.5, 0.0], dtype=np.float64)
  trans = np.array([0.0, 0.0, 0.0, 0.2, 0.0], dtype=np.float64)
  zeros = np.zeros(5, dtype=np.float64)

  def make_dp():
    d = {
      "ts": np.arange(5, dtype=np.int64) * 86400,
      "open": raw_open.copy(),
      "high": raw_high.copy(),
      "low": raw_low.copy(),
      "close": raw_close.copy(),
      "volume": vol.copy(),
      "amount": vol * raw_vwap,
      "dividend": div.copy(),
      "transfer_shares": trans.copy(),
      "right_shares": zeros.copy(),
      "right_price": zeros.copy(),
    }
    apply_price_adjustment(d, groups=1)
    compute_limit_masks(d, groups=1, limit_ratio=np.full(5, 0.1))
    return DataProvider(d, objs=["SH600000"])

  class FastStrat(Strategy):
    def signals(self, ctx: Context):
      buy = np.array([False, True, False, False, False])
      sell = np.array([False, False, False, True, False])
      return buy, sell

  class ExecStrat(Strategy):
    def execute(self, ctx: Context):
      if ctx.bar == 1:
        ctx.buy(0, 1.0)
      elif ctx.bar == 3:
        ctx.sell(0, 1.0)

  class PortStrat(PortfolioStrategy):
    def execute(self, ctx: PortfolioContext):  # type: ignore[override]
      if ctx.bar == 1:
        ctx.buy("SH600000", 1.0)
      elif ctx.bar == 3:
        ctx.sell("SH600000", 1.0)

  dp_f = make_dp()
  acc_f = Account(10_200.0, dp_f, fee=Fee.zero())
  r_f = Runner(acc_f)
  assert r_f.exec_mode == "next_vwap"
  r_f.run(FastStrat())

  dp_e = make_dp()
  acc_e = Account(10_200.0, dp_e, fee=Fee.zero())
  r_e = Runner(acc_e)
  r_e.run(ExecStrat())

  dp_p = make_dp()
  acc_p = PortfolioAccount(10_200.0, dp_p, fee=Fee.zero())
  pr = PortfolioRunner(acc_p)
  assert pr.exec_mode == "next_vwap"
  pr.run(PortStrat())

  assert np.allclose(dp_f.all("assets"), dp_e.all("assets"))
  assert np.allclose(dp_f.all("assets"), acc_p.portfolio_assets)
  # Bar 2: 1000 shares @ 10.2, marked at bar 2 close 11.0 -> assets = 11000.0
  assert np.isclose(dp_f.all("assets")[2], 11_000.0)
  # Bar 3: 1000*1.2=1200 shares @ 9.0 + 500 div = 11300.0
  assert np.isclose(dp_f.all("assets")[3], 11_300.0)
  # Bar 4: sold 1200 shares @ 9.8 + 500 div = 12260.0
  assert np.isclose(r_f.ctx.accounts[0].cash, 12_260.0)
  assert np.isclose(r_e.ctx.accounts[0].cash, 12_260.0)
  assert np.isclose(acc_p.cash, 12_260.0)
  # adj_cost_price at buy bar 2 equals 10.2 * bw_factor[2] = 10.2 * 1.0
  assert np.isclose(acc_p.records[0].deal_price, 10.2)
  assert np.isclose(acc_p.records[1].deal_price, 9.8)


def test_next_vwap_suspended_nan_skips_trade_without_corruption():
  # Bar 2 is suspended (volume == 0, raw_vwap == NaN, raw_close == NaN)
  raw_close = np.array([10.0, 10.0, np.nan, 11.0, 11.0], dtype=np.float64)
  raw_vwap = np.array([10.0, 10.0, np.nan, 10.8, 11.0], dtype=np.float64)
  zeros = np.zeros(5, dtype=np.float64)
  dp = DataProvider(
    {
      "ts": np.arange(5, dtype=np.int64) * 86400,
      "open": raw_close.copy(),
      "high": raw_close.copy(),
      "low": raw_close.copy(),
      "close": raw_close.copy(),
      "price": raw_close.copy(),
      "raw_close": raw_close.copy(),
      "raw_vwap": raw_vwap.copy(),
      "vwap": raw_vwap.copy(),
      "dividend": zeros,
      "transfer_shares": zeros,
      "right_shares": zeros,
      "right_price": zeros,
    },
    objs=["SH600000"],
  )

  class BuySuspendedBarStrat(Strategy):
    def signals(self, ctx: Context):
      # Bar 1 tries to buy on suspended bar 2; bar 2 tries to buy on valid bar 3
      return np.array([False, True, True, False, False]), np.zeros(5, dtype=bool)

  acc = Account(11_000.0, dp, fee=Fee.zero())
  Runner(acc).run(BuySuspendedBarStrat())
  actions = dp.all("actions")
  assert actions[2] == ACTION_KEEP  # suspended bar skipped cleanly (not BUY_NO_CASH)
  assert actions[3] == ACTION_BUY   # filled on bar 3 @ 10.8
  assert np.all(np.isfinite(dp.all("assets")))
  assert np.isclose(dp.all("assets")[3], 11_200.0)

  # Portfolio rebalance also skips suspended bar without NaN
  p_acc = PortfolioAccount(11_000.0, dp, fee=Fee.zero())

  class PortSuspStrat(PortfolioStrategy):
    def execute(self, ctx: PortfolioContext):  # type: ignore[override]
      if ctx.bar in (1, 2):
        ctx.rebalance(np.array([1.0]))

  PortfolioRunner(p_acc).run(PortSuspStrat())
  assert np.all(np.isfinite(p_acc.portfolio_assets))
  assert len(p_acc.records) == 1
  assert p_acc.records[0].bar == 3
  assert np.isclose(p_acc.records[0].deal_price, 10.8)


def test_fail_fast_missing_prices_and_removed_close_mode():
  ts = np.arange(4, dtype=np.int64)
  close = np.array([10.0, 10.5, 11.0, 11.5])
  dp_no_vwap = DataProvider(
    {
      "ts": ts,
      "close": close,
      "price": close,
    },
    objs=["SH600000"],
  )
  with pytest.raises(ValueError, match="raw_vwap"):
    Runner(Account(10_000.0, dp_no_vwap)).run(Strategy())
  with pytest.raises(ValueError, match="raw_vwap"):
    PortfolioRunner(PortfolioAccount(10_000.0, dp_no_vwap)).run(PortfolioStrategy())
  with pytest.raises(ValueError, match="raw_vwap"):
    MarketData.from_dict({"ts": ts, "price": close}, groups=1, exec_mode="next_vwap")
  with pytest.raises(ValueError, match="raw_open"):
    resolve_deal_prices({"ts": ts, "price": close}, "next_open")

  # Removed 'close' rejected everywhere
  with pytest.raises(ValueError, match="removed"):
    Runner(Account(10_000.0, dp_no_vwap), exec_mode="close")
  with pytest.raises(ValueError, match="removed"):
    PortfolioRunner(PortfolioAccount(10_000.0, dp_no_vwap), exec_mode="close")
  with pytest.raises(ValueError, match="removed"):
    Runner.run_sweep(dp_no_vwap, Strategy, [{}], exec_mode="close")
  with pytest.raises(ValueError, match="removed"):
    SimConfig(exec_mode="close")
  with pytest.raises(ValueError, match="removed"):
    SystemDefaults.from_dict({"exec_mode": "close"})
  with pytest.raises(ValueError, match="removed"):
    SystemDefaults.from_dict({"factor_entry": "close"})


def test_option_b_mode_specific_limit_masks():
  # Bar 0: ref close=10.0 (limit_up=11.00, limit_down=9.00)
  # Bar 1: open limit-up then breaks (open=11.00, high=11.00, low=10.20, close=10.50, vwap=10.60)
  #        -> limited=0, limited_open=1, limited_vwap=0
  # Bar 2: ref close=10.50 (limit_up=11.55)
  #        flat open then seals limit-up at close (open=10.50, high=11.55, low=10.40, close=11.55, vwap=11.10)
  #        -> limited=1, limited_open=0, limited_vwap=0
  # Bar 3: ref close=11.55 (limit_up=12.71)
  #        one-word limit-up all day (open=12.71, high=12.71, low=12.71, close=12.71, vwap=12.71)
  #        -> limited=1, limited_open=1, limited_vwap=1
  raw_open = np.array([10.0, 11.00, 10.50, 12.71], dtype=np.float64)
  raw_high = np.array([10.0, 11.00, 11.55, 12.71], dtype=np.float64)
  raw_low = np.array([10.0, 10.20, 10.40, 12.71], dtype=np.float64)
  raw_close = np.array([10.0, 10.50, 11.55, 12.71], dtype=np.float64)
  raw_vwap = np.array([10.0, 10.60, 11.10, 12.71], dtype=np.float64)
  data = {
    "ts": np.arange(4, dtype=np.int64) * 86400,
    "open": raw_open.copy(),
    "high": raw_high.copy(),
    "low": raw_low.copy(),
    "close": raw_close.copy(),
    "raw_open": raw_open.copy(),
    "raw_high": raw_high.copy(),
    "raw_low": raw_low.copy(),
    "raw_close": raw_close.copy(),
    "price": raw_close.copy(),
    "raw_vwap": raw_vwap.copy(),
    "vwap": raw_vwap.copy(),
    "dividend": np.zeros(4),
    "transfer_shares": np.zeros(4),
    "right_shares": np.zeros(4),
    "right_price": np.zeros(4),
  }
  compute_limit_masks(data, groups=1, limit_ratio=np.full(4, 0.1))

  assert data["limited"].tolist() == [0, 0, 1, 1]
  assert data["limited_open"].tolist() == [0, 1, 0, 1]
  assert data["limited_vwap"].tolist() == [0, 0, 0, 1]

  assert resolve_limited_array(data, "next_open").tolist() == [0, 1, 0, 1]  # type: ignore[union-attr]
  assert resolve_limited_array(data, "next_vwap").tolist() == [0, 0, 0, 1]  # type: ignore[union-attr]

  # End-to-end check: signal at bar 0 buys on bar 1 under next_vwap (allowed), blocked under next_open
  dp = DataProvider(data, objs=["SH600000"])

  class BuyBar0(Strategy):
    def signals(self, ctx: Context):
      return np.array([True, False, False, False]), np.zeros(4, dtype=bool)

  acc_vwap = Account(10_000.0, dp, fee=Fee.zero())
  Runner(acc_vwap, exec_mode="next_vwap", check_limit=True).run(BuyBar0())
  assert dp.all("actions")[1] == ACTION_BUY

  dp_open = DataProvider(dict(data), objs=["SH600000"])
  acc_open = Account(10_000.0, dp_open, fee=Fee.zero())
  Runner(acc_open, exec_mode="next_open", check_limit=True).run(BuyBar0())
  assert dp_open.all("actions")[1] == ACTION_KEEP  # blocked by limited_open == 1 at bar 1


def test_liquidity_participation_warning_and_exec_mode_header():
  # 4 bars; bar 2 has tiny market turnover (50,000) while trade amount is ~10,000 (20% > 10%!)
  prices = np.array([10.0, 10.0, 10.0, 12.0], dtype=np.float64)
  mkt_amount_high = np.array([1e8, 1e8, 50_000.0, 1e8], dtype=np.float64)
  dp_warn = DataProvider(
    {
      "ts": np.arange(4, dtype=np.int64) * 86400,
      "open": prices,
      "close": prices,
      "price": prices,
      "raw_vwap": prices,
      "amount": mkt_amount_high,
      "dividend": np.zeros(4),
      "transfer_shares": np.zeros(4),
      "right_shares": np.zeros(4),
      "right_price": np.zeros(4),
    },
    objs=["SH600000"],
  )

  class BuyBar1(PortfolioStrategy):
    def execute(self, ctx: PortfolioContext):  # type: ignore[override]
      if ctx.bar == 1:
        ctx.rebalance(np.array([1.0]))

  p_acc = PortfolioAccount(10_000.0, dp_warn, fee=Fee.zero(), slippage=0.001)
  PortfolioRunner(p_acc).run(BuyBar1())
  p_reports = build_portfolio_report(dp_warn, p_acc)
  md_warn = build_markdown_summary(p_reports, account=p_acc)

  assert "**Exec Mode**: `next_vwap` | **Slippage**: `0.10%`" in md_warn
  assert "> [!WARNING]" in md_warn
  assert "Liquidity Participation Warning" in md_warn
  assert "18.02%" in md_warn
  jrep = build_json_report(p_reports)
  assert jrep["PORTFOLIO"]["liquidity_diagnostics"]["warn_count"] == 1
  assert jrep["PORTFOLIO"]["liquidity_diagnostics"]["high_count"] == 1

  # Single-stock Runner path also warns when > 5% and stays silent when <= 5%
  class SingleBuy(Strategy):
    def signals(self, ctx: Context):
      return np.array([False, True, False, False]), np.zeros(4, dtype=bool)

  s_acc = Account(10_000.0, dp_warn, fee=Fee.zero())
  r_s = Runner(s_acc)
  r_s.run(SingleBuy())
  s_rep = build_report(dp_warn, r_s.ctx.accounts)
  md_s_warn = build_markdown_summary(s_rep, account=s_acc)
  assert "Liquidity Participation Warning" in md_s_warn

  dp_ok = DataProvider(
    {
      "ts": np.arange(4, dtype=np.int64) * 86400,
      "open": prices,
      "close": prices,
      "price": prices,
      "raw_vwap": prices,
      "amount": np.full(4, 1e8, dtype=np.float64),
      "dividend": np.zeros(4),
      "transfer_shares": np.zeros(4),
      "right_shares": np.zeros(4),
      "right_price": np.zeros(4),
    },
    objs=["SH600000"],
  )
  s_acc_ok = Account(10_000.0, dp_ok, fee=Fee.zero())
  r_ok = Runner(s_acc_ok)
  r_ok.run(SingleBuy())
  md_ok = build_markdown_summary(build_report(dp_ok, r_ok.ctx.accounts), account=s_acc_ok)
  assert "**Exec Mode**: `next_vwap` | **Slippage**: `0.00%`" in md_ok
  assert "Liquidity Participation Warning" not in md_ok


def test_factor_next_vwap_default_limit_and_benchmark_mid():
  n_objs, bars = 12, 30
  dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-01-01") + np.timedelta64(bars, "D"))
  rates = np.array([-0.004 + i * 0.001 for i in range(n_objs)], dtype=np.float64)
  t_idx = np.arange(bars, dtype=np.float64)[None, :]
  vwap = 10.0 * np.power(1.0 + rates[:, None], t_idx)
  close = vwap * 1.001
  open_ = vwap * 0.999
  limited_vwap = np.zeros((n_objs, bars), dtype=np.int32)
  limited_open = np.zeros((n_objs, bars), dtype=np.int32)
  # Stock 0 bar 5: open limit-up only -> blocks next_open, allows next_vwap
  limited_open[0, 5] = 1
  # Stock 1 bar 5: one-word limit-up -> blocks next_vwap
  limited_vwap[1, 5] = 1

  panel = Panel(
    {
      "ts": np.tile(dates, (n_objs, 1)),
      "open": open_,
      "high": close * 1.01,
      "low": open_ * 0.99,
      "close": close,
      "raw_close": close,
      "vwap": vwap,
      "raw_vwap": vwap,
      "volume": np.full((n_objs, bars), 1e6),
      "limited_open": limited_open,
      "limited_vwap": limited_vwap,
    },
    [f"SH60{i:04d}" for i in range(n_objs)],
    bars,
  )

  sig_v, buy_v, _, _ = build_tradability_masks(panel, entry="next_vwap")
  sig_o, buy_o, _, _ = build_tradability_masks(panel, entry="next_open")
  assert buy_v[0, 5] and not buy_v[1, 5]
  assert not buy_o[0, 5] and buy_o[1, 5]

  fwd_v = compute_forward_returns(panel, periods=(1, 5))
  assert fwd_v.entry == "next_vwap"
  assert np.isfinite(fwd_v.forward_returns[1][0, 4])
  assert np.isnan(fwd_v.forward_returns[1][1, 4])  # bar 5 one-word limit blocks bar 4 signal
  # Exact vwap[t+1+p]/vwap[t+1] - 1
  expected_ret = vwap[2, 7] / vwap[2, 2] - 1.0
  assert np.isclose(fwd_v.forward_returns[5][2, 1], expected_ret)

  with pytest.raises(ValueError, match="removed"):
    compute_forward_returns(panel, periods=(1,), entry="close")

  class DriftFactor(Factor):
    name = "drift"
    def compute(self, p: Panel) -> np.ndarray:
      return np.repeat(np.arange(n_objs, dtype=np.float64)[:, None], p.bars, axis=1)

  # Benchmark uses open/close mid-price (does NOT require or use amount/volume)
  bench_open = np.linspace(3000.0, 3300.0, bars)
  bench_close = bench_open * 1.002
  rep = evaluate_panel(
    DriftFactor(),
    panel,
    periods=(1, 5),
    primary_period=5,
    quantiles=4,
    benchmark_name="SH000300",
    benchmark_open=bench_open,
    benchmark_close=bench_close,
  )
  assert rep.entry == "next_vwap"  # type: ignore[union-attr]
  assert rep.primary_ic.rank_ic_mean == pytest.approx(1.0, abs=1e-6)  # type: ignore[union-attr]
  assert rep.primary_quantile.benchmark_nav is not None  # type: ignore[union-attr]


def test_load_server_config_migrates_legacy_v1_close(tmp_path, caplog):
  cfg_path = tmp_path / "server.json"
  cfg_path.write_text(
    json.dumps(
      {
        "version": 1,
        "server": {"host": "127.0.0.1", "port": 8765},
        "defaults": {
          "exec_mode": "close",
          "factor_entry": "close",
          "begin": "2020-01-01",
        },
      }
    ),
    encoding="utf-8",
  )

  with caplog.at_level("WARNING"):
    cfg = load_server_config(tmp_path)

  assert cfg.version == 2
  assert cfg.defaults.exec_mode == "next_vwap"
  assert cfg.defaults.factor_entry == "next_vwap"
  assert cfg.defaults.begin == "2020-01-01"
  assert any("server.json" in rec.message for rec in caplog.records)

  persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
  assert persisted["version"] == 2
  assert persisted["defaults"]["exec_mode"] == "next_vwap"
  assert persisted["defaults"]["factor_entry"] == "next_vwap"


def test_load_server_config_v2_rejects_close_with_path(tmp_path):
  cfg_path = tmp_path / "server.json"
  cfg_path.write_text(
    json.dumps(
      {
        "version": 2,
        "server": {"host": "127.0.0.1", "port": 8765},
        "defaults": {
          "exec_mode": "close",
        },
      }
    ),
    encoding="utf-8",
  )

  with pytest.raises(ValueError, match=r"server\.json.*removed"):
    load_server_config(tmp_path)
