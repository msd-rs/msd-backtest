from pathlib import Path
import json
import pytest
from mbt import Fee
from mbt.account import FeeItem, DEFAULT_FEE_CONFIG
from mbt.run.cli import parse_args


def test_fee_default():
  fee = Fee.default()
  assert len(fee.config) == 3
  item_pre = fee.get(0)
  assert item_pre.commission_buy == 0.0003
  assert item_pre.min_commission_buy == 5.0
  assert item_pre.tax_buy == 0.0
  assert item_pre.transaction_fee_buy == 0.00002
  assert item_pre.commission_sell == 0.0003
  assert item_pre.min_commission_sell == 5.0
  assert item_pre.tax_sell == 0.0010
  assert item_pre.transaction_fee_sell == 0.00002

  # 2022-04-29+: transfer fee halved to 0.00001
  item_2022 = fee.get(1651190400)
  assert item_2022.transaction_fee_buy == 0.00001
  assert item_2022.transaction_fee_sell == 0.00001
  assert item_2022.tax_sell == 0.0010

  # 2023-08-28+: stamp duty halved to 0.0005
  item_2023 = fee.get(1693180800)
  assert item_2023.tax_sell == 0.0005
  assert item_2023.transaction_fee_buy == 0.00001
  assert item_2023.transaction_fee_sell == 0.00001


def test_fee_load_empty_or_none():
  fee_none = Fee.load(None)
  fee_empty = Fee.load("")
  assert fee_none.get(0).commission_buy == 0.0003
  assert fee_empty.get(0).commission_buy == 0.0003


def test_fee_load_non_existent_file():
  # When file does not exist, should gracefully fall back to default fee instead of raising error
  fee = Fee.load("path/that/does/not/exist/fee.json")
  assert fee.get(0).commission_buy == 0.0003
  assert fee.get(0).min_commission_buy == 5.0


def test_fee_load_json_string():
  custom_json = json.dumps([
    {
      "ts": 0,
      "commission_buy": 0.002,
      "min_commission_buy": 10.0,
      "tax_buy": 0.0,
      "transaction_fee_buy": 0.0,
      "commission_sell": 0.002,
      "min_commission_sell": 10.0,
      "tax_sell": 0.001,
      "transaction_fee_sell": 0.0,
    }
  ])
  fee = Fee.load(custom_json)
  assert fee.get(0).commission_buy == 0.002
  assert fee.get(0).min_commission_buy == 10.0
  assert fee.get(0).tax_sell == 0.001


def test_fee_load_custom_file(tmp_path):
  custom_fee_file = tmp_path / "custom_fee.json"
  custom_fee_file.write_text(
    json.dumps([
      {
        "ts": 0,
        "commission_buy": 0.003,
        "min_commission_buy": 1.0,
        "tax_buy": 0.0,
        "transaction_fee_buy": 0.0,
        "commission_sell": 0.003,
        "min_commission_sell": 1.0,
        "tax_sell": 0.0,
        "transaction_fee_sell": 0.0,
      }
    ]),
    encoding="utf-8",
  )
  fee = Fee.load(str(custom_fee_file))
  assert fee.get(0).commission_buy == 0.003
  assert fee.get(0).min_commission_buy == 1.0


def test_fee_default_fallback_when_no_files_exist(monkeypatch):
  # Simulate candidate.is_file() returning False for all candidate files
  monkeypatch.setattr(Path, "is_file", lambda self: False)
  fee = Fee.default()
  assert fee.get(0).commission_buy == 0.0003
  assert fee.get(0).min_commission_buy == 5.0


def test_cli_parse_args_without_fee_arg(tmp_path, monkeypatch):
  import sys

  strat_file = tmp_path / "dummy_strat.py"
  strat_file.write_text(
    """
import mbt

class DummyStrategy(mbt.Strategy):
  def execute(self, ctx):
    pass
""",
    encoding="utf-8",
  )

  # Clear MSD_BT_FEE env var
  monkeypatch.delenv("MSD_BT_FEE", raising=False)
  monkeypatch.setattr(
    sys,
    "argv",
    [
      "mbt.run.cli",
      str(strat_file),
      "-s",
      "SH600000",
      "-B",
      "SH000300",
    ],
  )
  _, _, _, fee = parse_args()
  assert fee is not None
  assert fee.get(0).commission_buy == 0.0003
  assert fee.get(0).min_commission_buy == 5.0


def test_cli_parse_args_with_missing_fee_file(tmp_path, monkeypatch):
  import sys

  strat_file = tmp_path / "dummy_strat.py"
  strat_file.write_text(
    """
import mbt

class DummyStrategy(mbt.Strategy):
  def execute(self, ctx):
    pass
""",
    encoding="utf-8",
  )

  monkeypatch.setenv("MSD_BT_FEE", "/non/existent/fee.json")
  monkeypatch.setattr(
    sys,
    "argv",
    [
      "mbt.run.cli",
      str(strat_file),
      "-s",
      "SH600000",
      "-B",
      "SH000300",
    ],
  )
  _, _, _, fee = parse_args()
  assert fee is not None
  # Gracefully fell back to default fee
  assert fee.get(0).commission_buy == 0.0003
  assert fee.get(0).min_commission_buy == 5.0


def test_fee_apply_overrides():
  fee = Fee.default()
  fee.apply_overrides({
    "commission": 0.0002,
    "min_commission": 0.0,
    "tax": 0.0005,
    "transaction_fee": 0.00002,
  })
  item = fee.get(0)
  assert item.commission_buy == 0.0002
  assert item.commission_sell == 0.0002
  assert item.min_commission_buy == 0.0
  assert item.min_commission_sell == 0.0
  assert item.transaction_fee_buy == 0.00002
  assert item.transaction_fee_sell == 0.00002
  assert (item.tax_buy == 0.0005 or item.tax_sell == 0.0005)


def test_cli_parse_args_with_fee_overrides(tmp_path, monkeypatch):
  import sys

  strat_file = tmp_path / "dummy_strat.py"
  strat_file.write_text("import mbt\nclass S(mbt.Strategy):\n  pass\n", encoding="utf-8")
  monkeypatch.setattr(
    sys,
    "argv",
    [
      "mbt.run.cli",
      str(strat_file),
      "-s",
      "SH600000",
      "-a",
      "commission=0.0003",
      "min_commission=1.0",
    ],
  )
  _, _, _, fee = parse_args()
  assert fee.get(0).commission_buy == 0.0003
  assert fee.get(0).commission_sell == 0.0003
  assert fee.get(0).min_commission_buy == 1.0
  assert fee.get(0).min_commission_sell == 1.0


def test_default_fee_config_matches_etc_fee_json():
  etc_fee = Path(__file__).resolve().parent.parent / "etc" / "fee.json"
  file_data = json.loads(etc_fee.read_text(encoding="utf-8"))
  assert DEFAULT_FEE_CONFIG == file_data
  assert DEFAULT_FEE_CONFIG[0]["tax_buy"] == 0.0
  assert DEFAULT_FEE_CONFIG[0]["tax_sell"] == 0.0010
  assert DEFAULT_FEE_CONFIG[-1]["tax_sell"] == 0.0005


def test_fee_zero_and_account_defaults_match_cli():
  import numpy as np
  from mbt import Account, DataProvider, PortfolioAccount, Runner, Strategy

  zero = Fee.zero()
  item = zero.get(0)
  assert item.buy(100000.0) == 0.0
  assert item.sell(100000.0) == 0.0

  dp = DataProvider(
    {
      "ts": np.arange(3),
      "open": np.array([10.0, 10.0, 10.0]),
      "close": np.array([10.0, 10.0, 10.0]),
      "price": np.array([10.0, 10.0, 10.0]),
      "raw_vwap": np.array([10.0, 10.0, 10.0]),
      "dividend": np.zeros(3),
      "transfer_shares": np.zeros(3),
      "right_shares": np.zeros(3),
      "right_price": np.zeros(3),
    },
    objs=["SH600000"],
  )
  cli_default = Fee.load("")
  acc = Account(100000.0, dp)
  p_acc = PortfolioAccount(100000.0, dp)
  assert acc.fee.get(0) == cli_default.get(0)
  assert p_acc.fee.get(0) == cli_default.get(0)

  class _BuyOnce(Strategy):
    def execute(self, ctx):
      ctx.buy(ctx.bar == 1, 1.0)

  res_default = Runner.run_sweep(dp, _BuyOnce, [{}], initial_cash=100000.0)
  res_cli = Runner.run_sweep(dp, _BuyOnce, [{}], initial_cash=100000.0, fee=cli_default)
  res_zero = Runner.run_sweep(dp, _BuyOnce, [{}], initial_cash=100000.0, fee=Fee.zero())
  assert res_default[0]["mean_profit"] == res_cli[0]["mean_profit"]
  assert res_default[0]["mean_profit"] < res_zero[0]["mean_profit"]


def test_proportional_transaction_fee_and_rust_parity():
  import numpy as np
  from mbt import Account, DataProvider, PortfolioAccount, PortfolioRunner, PortfolioStrategy, Runner, Strategy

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
    ),
    FeeItem(
      ts=1693180800,
      commission_buy=0.0003,
      min_commission_buy=5.0,
      tax_buy=0.0,
      transaction_fee_buy=0.00001,
      commission_sell=0.0003,
      min_commission_sell=5.0,
      tax_sell=0.0005,
      transaction_fee_sell=0.00001,
    ),
  ])
  # Buy 100,000 before 2023-08-28: commission=30.0 + transfer=2.0 -> 32.0
  assert fee.get(1650000000).buy(100_000.0) == pytest.approx(32.0)
  # Sell 100,000 before 2023-08-28: commission=30.0 + tax=100.0 + transfer=2.0 -> 132.0
  assert fee.get(1650000000).sell(100_000.0) == pytest.approx(132.0)
  # After 2023-08-28: buy 31.0, sell 81.0
  assert fee.get(1700000000).buy(100_000.0) == pytest.approx(31.0)
  assert fee.get(1700000000).sell(100_000.0) == pytest.approx(81.0)

  ts = np.array([1693094400, 1693094400 + 86400, 1693094400 + 2 * 86400, 1693094400 + 3 * 86400, 1693094400 + 4 * 86400], dtype=np.int64)
  prices = np.full(5, 10.0, dtype=np.float64)
  zeros = np.zeros(5, dtype=np.float64)

  def make_dp():
    return DataProvider(
      {
        "ts": ts.copy(),
        "open": prices.copy(),
        "close": prices.copy(),
        "price": prices.copy(),
        "raw_vwap": prices.copy(),
        "dividend": zeros.copy(),
        "transfer_shares": zeros.copy(),
        "right_shares": zeros.copy(),
        "right_price": zeros.copy(),
      },
      objs=["SH600000"],
    )

  class FastBuySell(Strategy):
    def signals(self, ctx):
      return np.array([False, True, False, False, False]), np.array([False, False, False, True, False])

  class ExecBuySell(Strategy):
    def execute(self, ctx):
      if ctx.bar == 1:
        ctx.buy(0, 1.0)
      elif ctx.bar == 3:
        ctx.sell(0, 1.0)

  class PortBuySell(PortfolioStrategy):
    def execute(self, ctx):
      if ctx.bar == 1:
        ctx.buy("SH600000", 1.0)
      elif ctx.bar == 3:
        ctx.sell("SH600000", 1.0)

  # Initial cash 100,000 + 31.0 -> buys exact 10,000 shares @ 10.0 on bar 2 (fee=31.0), sells 10,000 @ 10.0 on bar 4 (fee=81.0)
  init_cash = 100_031.0
  dp_f = make_dp()
  r_f = Runner(Account(init_cash, dp_f, fee=fee))
  r_f.run(FastBuySell())

  dp_e = make_dp()
  r_e = Runner(Account(init_cash, dp_e, fee=fee))
  r_e.run(ExecBuySell())

  dp_p = make_dp()
  p_acc = PortfolioAccount(init_cash, dp_p, fee=fee)
  PortfolioRunner(p_acc).run(PortBuySell())

  expected_final_cash = 100_000.0 - 81.0
  assert r_f.ctx.accounts[0].deducted == pytest.approx(112.0)
  assert r_e.ctx.accounts[0].deducted == pytest.approx(112.0)
  assert p_acc.deducted == pytest.approx(112.0)
  assert r_f.ctx.accounts[0].cash == pytest.approx(expected_final_cash)
  assert r_e.ctx.accounts[0].cash == pytest.approx(expected_final_cash)
  assert p_acc.cash == pytest.approx(expected_final_cash)
