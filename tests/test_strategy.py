from mbt import (
  Runner,
  Context,
  Strategy,
  Account,
  Fee,
  DataProvider,
  ACTION_BUY,
  ACTION_BUY_NO_CASH,
  ACTION_SELL,
  ACTION_SELL_NO_HOLD,
  ACTION_KEEP,
)
import numpy as np


class SyntheticStrategy(Strategy):
  def execute(self, ctx: Context):
    # Buy when price is close to 10.33
    buy_signal = np.isclose(ctx.close, 10.33)
    # Sell when price is close to 20.45
    sell_signal = np.isclose(ctx.close, 20.45)

    ctx.buy(buy_signal, 1.0)
    ctx.sell(sell_signal, 1.0)


def test_strategy_actions_and_assets_with_unrounded_data():
  # Create synthetic data with 7 bars using unrounded prices under default next_vwap (lag=1)
  prices = np.array([10.33, 10.33, 10.33, 20.45, 20.45, 10.33, 10.33])
  dates = np.arange(len(prices))

  dp = DataProvider(
    {
      "ts": dates,
      "open": prices,
      "high": prices,
      "low": prices,
      "close": prices,
      "price": prices,
      "raw_vwap": prices,
      "bw_price": prices,
      "fw_price": prices,
      "dividend": np.zeros(len(prices)),
      "transfer_shares": np.zeros(len(prices)),
      "right_shares": np.zeros(len(prices)),
      "right_price": np.zeros(len(prices)),
    },
    objs=["test_sym"],
  )

  # Initial cash 1500.0
  account = Account(1500.0, dp, fee=Fee.zero())
  runner = Runner(account)
  runner.run(SyntheticStrategy())

  # Expected actions (signal at bar t executes at bar t+1 raw_vwap):
  # Bar 0: Skipped by Runner (start_bar=1) -> Keep
  # Bar 1: no prior signal (lag=1) -> Keep; emits buy signal (10.33)
  # Bar 2: fills bar 1 buy @ 10.33 -> 100 shares (cost 1033.0, cash 467.0); emits buy signal (10.33)
  # Bar 3: fills bar 2 buy @ 20.45 -> cash 467 < 2045 -> BuyNoCash; emits sell signal (20.45)
  # Bar 4: fills bar 3 sell @ 20.45 -> 100 shares sold -> cash 2512.0; emits sell signal (20.45)
  # Bar 5: fills bar 4 sell @ 10.33 -> 0 shares -> SellNoHold; emits buy signal (10.33)
  # Bar 6: fills bar 5 buy @ 10.33 -> 200 shares (cost 2066.0, cash 446.0)
  expected_actions = [
    ACTION_KEEP,
    ACTION_KEEP,
    ACTION_BUY,
    ACTION_BUY_NO_CASH,
    ACTION_SELL,
    ACTION_SELL_NO_HOLD,
    ACTION_BUY,
  ]
  actual_actions = account.actions.tolist()
  assert actual_actions == expected_actions, (
    f"Expected actions {expected_actions}, got {actual_actions}"
  )

  expected_assets = [1500.0, 1500.0, 1500.0, 2512.0, 2512.0, 2512.0, 2512.0]
  actual_assets = account.assets.tolist()
  assert np.allclose(actual_assets, expected_assets), (
    f"Expected assets {expected_assets}, got {actual_assets}"
  )


if __name__ == "__main__":
  test_strategy_actions_and_assets_with_unrounded_data()
