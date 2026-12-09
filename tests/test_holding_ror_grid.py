from pathlib import Path
import numpy as np
from mbt import Account, DataProvider, Fee, Runner
from mbt.account import ACTION_BUY, ACTION_BUY_NO_CASH, ACTION_SELL
from mbt.run.backend import RunRequest


def test_holding_ror_grid_entry_addon_takeprofit_and_reentry():
  root = Path(__file__).resolve().parent.parent
  strat = RunRequest.load_strategy(str(root / "strategy" / "holding_ror_grid.py"))

  # Build synthetic series (using ma_period=3 for compact deterministic test)
  strat.ma_period = 3
  strat.warmup_bars = 0

  # Under default next_vwap (signal at bar t fills at bar t+1 raw_vwap) and post-fill execute():
  # 0-2: 10.0, 10.0, 10.0 -> MA3=10.0 (not below MA)
  # 3: close=9.0 (< MA3=9.67) -> initial buy signal -> fills at bar 4 raw_vwap=9.0 (500 shares, cash=95,500)
  # 4: execute(4) sees bar 4 fill immediately -> no duplicate entry
  # 5: close=8.1 -> ror = -10% -> add-on #1 signal -> fills at bar 6 raw_vwap=8.1 (500 shares, avg cost=8.55)
  # 6: close=6.84 -> ror = -24% <= -20% -> add-on #2 signal -> fills at bar 7 raw_vwap=6.84 (600 shares, avg cost=7.90875)
  # 7: step_bar(7) fills add-on #2 @ 6.84; execute(7) sees close=9.50 -> ror=+20.12% >= +20% -> sell 100% signal -> fills at bar 8
  # 8: step_bar(8) fills sell @ 9.50 -> flat above MA3
  # 10: close=11.0 (> MA3) -> stays flat
  # 11: close=8.0 (< MA3) -> re-entry signal -> fills at bar 12 raw_vwap=8.0 (close=8.2, stays open)
  prices = np.array([10.0, 10.0, 10.0, 9.0, 9.8, 8.1, 6.84, 9.50, 9.50, 9.50, 11.0, 8.0, 8.2], dtype=np.float64)
  raw_vwap = np.array([10.0, 10.0, 10.0, 9.0, 9.0, 8.1, 8.1, 6.84, 9.50, 9.50, 11.0, 8.0, 8.0], dtype=np.float64)
  n = len(prices)
  zeros = np.zeros(n, dtype=np.float64)

  dp = DataProvider(
    {
      "ts": np.arange(n, dtype=np.int64) * 86400,
      "open": prices,
      "high": prices,
      "low": prices,
      "close": prices,
      "price": prices,
      "raw_vwap": raw_vwap,
      "dividend": zeros,
      "transfer_shares": zeros,
      "right_shares": zeros,
      "right_price": zeros,
    },
    objs=["SH600000"],
  )

  acc = Account(100_000.0, dp)
  runner = Runner(acc)
  runner.run(strat)

  actions = dp.all("actions")
  assert actions[4] == ACTION_BUY
  assert actions[6] == ACTION_BUY
  assert actions[7] == ACTION_BUY
  assert actions[8] == ACTION_SELL
  assert actions[10] == 0  # stays out above MA
  assert actions[12] == ACTION_BUY  # re-enters below MA

  diag = runner.diagnostics
  assert diag == {"initial_entries": 2, "add_on_buys": 2, "take_profit_exits": 1}


def test_holding_ror_grid_split_safety_and_insufficient_cash():
  root = Path(__file__).resolve().parent.parent
  strat = RunRequest.load_strategy(str(root / "strategy" / "holding_ror_grid.py"))
  strat.ma_period = 2
  strat.warmup_bars = 0

  # Under next_vwap:
  # Bar 2: close=10.0 (< MA2=11.0) -> buy signal -> fills at bar 3 @ 10.0 (100 shares)
  # Bar 3: fw_close=10.5 (> MA2=10.25) so no duplicate entry signal before bar 3 fill settles
  # Bar 4: 10-for-10 split (transfer_shares=1.0), raw price=5.0, fw_close=10.0 -> true ror=0%, NO add-on!
  # Bar 5: raw price=4.5, fw_close=9.0 -> holding_ror=-10% -> add-on signal -> fills at bar 6 @ 4.5
  raw_price = np.array([12.0, 12.0, 10.0, 10.5, 5.0, 4.5, 4.5], dtype=np.float64)
  raw_vwap_sp = np.array([12.0, 12.0, 10.0, 10.0, 5.0, 4.5, 4.5], dtype=np.float64)
  fw_close = np.array([12.0, 12.0, 10.0, 10.5, 10.0, 9.0, 9.0], dtype=np.float64)
  trans = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
  zeros = np.zeros(7, dtype=np.float64)

  dp = DataProvider(
    {
      "ts": np.arange(7, dtype=np.int64) * 86400,
      "open": fw_close,
      "high": fw_close,
      "low": fw_close,
      "close": fw_close,
      "price": raw_price,
      "raw_vwap": raw_vwap_sp,
      "dividend": zeros,
      "transfer_shares": trans,
      "right_shares": zeros,
      "right_price": zeros,
    },
    objs=["SH600000"],
  )

  runner = Runner(Account(25_000.0, dp))
  runner.run(strat)
  actions = dp.all("actions")
  assert actions[3] == ACTION_BUY
  assert actions[4] == 0  # split does NOT trigger false add-on
  assert actions[6] == ACTION_BUY  # true -10% triggers add-on

  # Verify insufficient cash case: initial cash 1,500 -> 5% = 75 < 100*10=1000 -> ACTION_BUY_NO_CASH
  dp_low = DataProvider(
    {
      "ts": np.arange(3, dtype=np.int64) * 86400,
      "open": np.array([12.0, 10.0, 10.0]),
      "close": np.array([12.0, 10.0, 10.0]),
      "price": np.array([12.0, 10.0, 10.0]),
      "raw_vwap": np.array([12.0, 10.0, 10.0]),
      "dividend": np.zeros(3),
      "transfer_shares": np.zeros(3),
      "right_shares": np.zeros(3),
      "right_price": np.zeros(3),
    },
    objs=["SH600000"],
  )
  strat_low = RunRequest.load_strategy(str(root / "strategy" / "holding_ror_grid.py"))
  strat_low.ma_period = 2
  strat_low.warmup_bars = 0
  runner_low = Runner(Account(1_500.0, dp_low))
  runner_low.run(strat_low)
  assert dp_low.all("actions")[2] == ACTION_BUY_NO_CASH


def test_context_vectorized_holding_apis():
  from mbt import PortfolioAccount, PortfolioRunner, Strategy

  ts = np.tile(np.arange(5, dtype=np.int64) * 86400, 2)
  prices = np.array([10.0, 10.0, 10.0, 12.0, 12.0, 20.0, 20.0, 20.0, 18.0, 18.0])
  zeros = np.zeros(10, dtype=np.float64)

  dp = DataProvider(
    {
      "ts": ts,
      "open": prices,
      "close": prices,
      "price": prices,
      "raw_vwap": prices,
      "dividend": zeros,
      "transfer_shares": zeros,
      "right_shares": zeros,
      "right_price": zeros,
    },
    objs=["A", "B"],
  )

  seen = []

  class ProbeStrat(Strategy):
    def execute(self, ctx):
      if ctx.bar == 1:
        ctx.buy(np.array([True, False]), percent=1.0)
      elif ctx.bar == 3:
        seen.append((ctx.holding_shares().copy(), ctx.holding_rors().copy()))

  Runner(Account(10_000.0, dp, fee=Fee.zero())).run(ProbeStrat())
  assert len(seen) == 1
  assert seen[0][0].tolist() == [1000.0, 0.0]
  assert np.allclose(seen[0][1], [0.2, 0.0])

  seen.clear()
  p_acc = PortfolioAccount(10_000.0, dp, fee=Fee.zero())
  PortfolioRunner(p_acc).run(ProbeStrat())
  assert len(seen) == 1
  assert seen[0][0].tolist() == [1000.0, 0.0]
  assert np.allclose(seen[0][1], [0.2, 0.0])


def test_buy_no_cash_guard_and_no_rejected_records(caplog):
  import logging
  from mbt.run.report import build_markdown_summary, build_report

  dp = DataProvider(
    {
      "ts": np.arange(4, dtype=np.int64) * 86400,
      "open": np.array([20.0, 18.0, 17.0, 16.0]),
      "close": np.array([20.0, 18.0, 17.0, 16.0]),
      "price": np.array([20.0, 18.0, 17.0, 16.0]),
      "raw_vwap": np.array([20.0, 18.0, 17.0, 16.0]),
      "bw_price": np.array([20.0, 18.0, 17.0, 16.0]),
      "dividend": np.zeros(4),
      "transfer_shares": np.zeros(4),
      "right_shares": np.zeros(4),
      "right_price": np.zeros(4),
    },
    objs=["SH600000"],
  )
  root = Path(__file__).resolve().parent.parent
  strat = RunRequest.load_strategy(str(root / "strategy" / "holding_ror_grid.py"))
  strat.ma_period = 2
  strat.warmup_bars = 0

  acc = Account(10_000.0, dp)  # 5% = 500 < 100 * 16 = 1600 -> rejected every bar
  runner = Runner(acc)
  with caplog.at_level(logging.WARNING, logger="mbt.run.runner"):
    runner.run(strat)

  assert dp.all("actions")[2] == ACTION_BUY_NO_CASH
  # Rejected orders must NOT bloat Account.records
  assert len(runner.ctx.accounts[0].records) == 0
  assert any("BUY_NO_CASH GUARD" in rec.message for rec in caplog.records)

  reports = build_report(dp, runner.ctx.accounts)
  md = build_markdown_summary(reports, account=acc)
  assert "BUY_NO_CASH" in md
  assert "> [!WARNING]" in md
