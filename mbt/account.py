# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

from collections import deque
from pathlib import Path
import json
from dataclasses import dataclass
from typing import Any
from .data_provider import DataProvider
from .shared.exec_mode import DEFAULT_EXEC_MODE
import numpy as np
import logging


ACTION_KEEP = 0

ACTION_BUY = 1
ACTION_BUY_PERCENT = 3
ACTION_BUY_NO_CASH = 5

ACTION_SELL = 2
ACTION_SELL_PERCENT = 4
ACTION_SELL_NO_HOLD = 6

logger = logging.getLogger(__name__)


@dataclass
class TaxLot:
  """FIFO tax lot for A-share differential dividend income tax calculation."""

  entry_ts: int
  entry_bar: int
  shares: float
  pending_div_per_share: float = 0.0


def validate_realism_params(
  *,
  max_participation: float | None = None,
  open_participation_factor: float = 0.15,
  impact_coeff: float = 0.0,
  rebalance_ref_price: str | None = None,
) -> None:
  """Validate realism configuration parameters fail-fast."""
  if max_participation is not None:
    mp = float(max_participation)
    if not np.isfinite(mp) or mp <= 0.0 or mp > 1.0:
      raise ValueError(
        f"max_participation must be in (0.0, 1.0], got {max_participation}"
      )
  opf = float(open_participation_factor)
  if not np.isfinite(opf) or opf <= 0.0 or opf > 1.0:
    raise ValueError(
      f"open_participation_factor must be in (0.0, 1.0], got {open_participation_factor}"
    )
  ic = float(impact_coeff)
  if not np.isfinite(ic) or ic < 0.0:
    raise ValueError(
      f"impact_coeff must be non-negative finite float, got {impact_coeff}"
    )
  if rebalance_ref_price is not None and rebalance_ref_price not in ("deal", "signal_close"):
    raise ValueError(
      f"rebalance_ref_price must be 'deal' or 'signal_close', got {rebalance_ref_price!r}"
    )


def apply_corp_to_lots(
  lots: deque[TaxLot],
  div: float,
  trans: float,
  actual_r: float,
  ts_val: int,
  bar: int,
) -> None:
  """Update FIFO tax lots across dividend, stock split/transfer, and rights issue."""
  if div > 0.0 and not np.isnan(div):
    for lot in lots:
      lot.pending_div_per_share += div
  if trans > 0.0 and not np.isnan(trans):
    factor = 1.0 + trans
    for lot in lots:
      lot.shares *= factor
      lot.pending_div_per_share /= factor
  if actual_r > 0.0:
    lots.append(TaxLot(entry_ts=int(ts_val), entry_bar=int(bar), shares=float(actual_r)))


def consume_lots_for_sell(
  lots: deque[TaxLot],
  sell_shares: float,
  sell_ts: int,
  sell_bar: int,
  dividend_tax: bool,
) -> float:
  """Consume FIFO tax lots on sell and return A-share differential dividend tax (0% / 10% / 20%)."""
  rem = float(sell_shares)
  div_tax = 0.0
  while rem > 1e-9 and lots:
    front = lots[0]
    take = min(rem, front.shares)
    if dividend_tax and front.pending_div_per_share > 0.0:
      if sell_ts >= 100_000_000 and front.entry_ts >= 100_000_000:
        held_days = max(0, int(sell_ts) - int(front.entry_ts)) / 86400.0
      else:
        held_days = max(0, int(sell_bar) - int(front.entry_bar)) * (365.0 / 252.0)
      if held_days <= 30.0:
        rate = 0.20
      elif held_days <= 365.0:
        rate = 0.10
      else:
        rate = 0.0
      div_tax += take * front.pending_div_per_share * rate
    front.shares -= take
    rem -= take
    if front.shares <= 1e-9:
      lots.popleft()
  return div_tax


def compute_forfeited_rights_loss(
  forfeited: float,
  ref_p: float,
  div: float,
  trans: float,
  r_share: float,
  r_price: float,
) -> float:
  """Estimate foregone theoretical ex-rights discount value for unsubscribed paid rights."""
  if forfeited <= 0.0:
    return 0.0
  if ref_p > 0.0 and not np.isnan(ref_p):
    d = float(div) if (div > 0.0 and not np.isnan(div)) else 0.0
    tr = float(trans) if (trans > 0.0 and not np.isnan(trans)) else 0.0
    ex_p = (ref_p - d + r_share * r_price) / (1.0 + tr + r_share)
  else:
    ex_p = r_price
  return float(forfeited * max(ex_p - r_price, 0.0))


def _resolve_adj_factors(
  data: dict[str, np.ndarray],
  off: int,
  ts: int,
) -> tuple[float, float, float] | None:
  """Return (f_prev, f_cur, prev_raw) where f = close / price for paid-rights scaling."""
  if "price" not in data or "close" not in data:
    return None
  raw_arr = data["price"]
  fw_arr = data["close"]
  idx = off + ts
  raw_cur = float(raw_arr[idx])
  fw_cur = float(fw_arr[idx])
  if np.isnan(raw_cur) or raw_cur <= 0.0 or np.isnan(fw_cur) or fw_cur <= 0.0:
    return None
  f_cur = fw_cur / raw_cur
  f_prev = f_cur
  prev_raw = 0.0
  for k in range(ts - 1, -1, -1):
    p_idx = off + k
    rp = float(raw_arr[p_idx])
    fp = float(fw_arr[p_idx])
    if not np.isnan(rp) and rp > 0.0 and not np.isnan(fp) and fp > 0.0:
      prev_raw = rp
      f_prev = fp / rp
      break
  return (f_prev, f_cur, prev_raw)


def update_adj_cost_for_paid_rights(
  adj_cost: float,
  old_shares: float,
  new_shares: float,
  actual_r: float,
  r_price: float,
  div: float,
  trans: float,
  data: dict[str, np.ndarray] | None,
  off: int,
  ts: int,
) -> float:
  """Reweight adjusted equivalent cost price on paid rights subscription."""
  if new_shares <= 0.0 or actual_r <= 0.0 or r_price <= 0.0 or np.isnan(r_price) or not data:
    return adj_cost
  adj_info = _resolve_adj_factors(data, off, ts)
  if adj_info is None:
    return adj_cost
  f_prev, f_cur, prev_raw = adj_info
  step_factor = (f_cur / f_prev) if f_prev > 0.0 else 1.0
  if div > 0.0 and not np.isnan(div) and prev_raw > div:
    step_factor *= (prev_raw - div) / prev_raw
  if trans > 0.0 and not np.isnan(trans):
    step_factor /= 1.0 + trans
  return float((old_shares * adj_cost * step_factor + actual_r * r_price * f_cur) / new_shares)


class Position:
  """Position represents a stock holding position in an account.

  Attributes:
    shares (float): Number of shares held (>= 0).
    raw_cost_price (float): Average unadjusted acquisition price per share (真实成交未复权加权买入均价).
    cost_basis (float): Total acquisition cost of currently held shares (shares * raw_cost_price).
    raw_mark_price (float): Latest unadjusted mark-to-market price per share (最新未复权收盘价/现价).
    adj_cost_price (float): Adjusted equivalent cost price (复权等效成本价),
      which can be directly compared with adjusted prices like `ctx.close`.
    dividends (float): Accumulated cash dividends received during holding this position.
    holding_ror (float): Rate of return of current position as a decimal (e.g. 0.05 for +5%).
    holding_pnl (float): Net profit/loss amount of current position.
    ror (float): Alias for holding_ror.
    unrealized_pnl (float): Alias for holding_pnl.
    pnl (float): Alias for holding_pnl.
    holding_days (int): Number of bars/trading days this position has been held.
    holding_bars (int): Alias for holding_days.
    is_holding (bool): True if currently holding shares (shares > 0).
  """

  def __init__(
    self,
    shares: float,
    price: float = 0.0,
    raw_cost_price: float | None = None,
    raw_mark_price: float | None = None,
    dividends: float = 0.0,
    adj_cost_price: float | None = None,
    holding_days: int = 0,
  ):
    self.shares = float(shares)
    init_price = float(price) if price is not None else 0.0
    self.raw_cost_price = float(raw_cost_price) if raw_cost_price is not None else init_price
    self.raw_mark_price = float(raw_mark_price) if raw_mark_price is not None else init_price
    self.dividends = float(dividends)
    self._adj_cost_price = float(adj_cost_price) if adj_cost_price is not None else self.raw_cost_price
    self._holding_days = max(0, int(holding_days)) if holding_days is not None else 0

    if self.shares <= 0:
      self.shares = 0.0
      self.raw_cost_price = 0.0
      self.raw_mark_price = 0.0
      self.dividends = 0.0
      self._adj_cost_price = 0.0
      self._holding_days = 0

  @property
  def cost_price(self) -> float:
    """Alias for raw_cost_price."""
    return self.raw_cost_price

  @cost_price.setter
  def cost_price(self, val: float):
    self.raw_cost_price = float(val)

  @property
  def mark_price(self) -> float:
    """Alias for raw_mark_price."""
    return self.raw_mark_price

  @mark_price.setter
  def mark_price(self, val: float):
    self.raw_mark_price = float(val)

  @property
  def price(self) -> float:
    """[AMBIGUOUS] Backward-compatible price accessor.

    WARNING: Do NOT mix pos.price with adjusted `ctx.close`!
    - For holding rate of return / stop-loss: use `pos.holding_ror` or `acc.holding_ror(obj)`.
    - For unadjusted acquisition cost: use `pos.raw_cost_price`.
    - For adjusted equivalent cost: use `pos.adj_cost_price`.
    - For current unadjusted market price: use `pos.raw_mark_price`.
    """
    if self.raw_mark_price > 0:
      return self.raw_mark_price
    return self.raw_cost_price

  @price.setter
  def price(self, val: float):
    p = float(val)
    self.raw_mark_price = p
    if self.raw_cost_price == 0.0 and p > 0:
      self.raw_cost_price = p

  @property
  def cost_basis(self) -> float:
    """Total acquisition cash cost for currently held shares."""
    return self.shares * self.raw_cost_price

  @property
  def market_value(self) -> float:
    """Current market value based on latest mark price."""
    p = self.raw_mark_price if self.raw_mark_price > 0 else self.raw_cost_price
    return self.shares * p

  @property
  def value(self) -> float:
    """Alias for market_value."""
    return self.market_value

  @property
  def adj_cost_price(self) -> float:
    """Adjusted equivalent cost price (复权等效成本价).

    Safe to compare directly with adjusted prices such as `ctx.close`.
    """
    return self._adj_cost_price

  @adj_cost_price.setter
  def adj_cost_price(self, val: float):
    self._adj_cost_price = float(val)

  @property
  def holding_pnl(self) -> float:
    """Holding profit/loss amount: (market_value + accumulated dividends) - cost_basis."""
    if self.shares <= 0 or self.cost_basis <= 0:
      return 0.0
    return (self.market_value + self.dividends) - self.cost_basis

  @property
  def holding_ror(self) -> float:
    """Holding rate of return as a decimal (e.g. -0.05 for -5% loss).

    Accurately accounts for bonus shares (splits), cash dividends, and dilution.
    """
    if self.shares <= 0 or self.cost_basis <= 0:
      return 0.0
    return self.holding_pnl / self.cost_basis

  @property
  def ror(self) -> float:
    """Holding rate of return as a decimal (alias for holding_ror, e.g. -0.05 for -5% loss)."""
    return self.holding_ror

  @property
  def unrealized_pnl(self) -> float:
    """Unrealized net profit/loss amount of currently held shares (alias for holding_pnl)."""
    return self.holding_pnl

  @property
  def pnl(self) -> float:
    """Alias for holding_pnl / unrealized_pnl."""
    return self.holding_pnl

  @property
  def holding_days(self) -> int:
    """Number of bars/trading days this position has been held."""
    return getattr(self, "_holding_days", 0)

  @holding_days.setter
  def holding_days(self, val: int):
    self._holding_days = max(0, int(val))

  @property
  def holding_bars(self) -> int:
    """Alias for holding_days."""
    return self.holding_days

  @property
  def is_holding(self) -> bool:
    """True if currently holding shares (shares > 0)."""
    return self.shares > 0

  @staticmethod
  def zero() -> "Position":
    return Position(0.0, 0.0)

  @staticmethod
  def from_cash(cash: float, price: float, unit: int = 100) -> "Position":
    if price <= 0 or np.isnan(price):
      return Position.zero()
    shares = int(cash / price)
    shares = shares - shares % unit  # round down to unit
    return Position(float(shares), float(price))

  def __add__(self, other: "Position") -> "Position":
    shares = self.shares + other.shares
    if shares <= 0:
      return Position.zero()
    cost_basis = self.cost_basis + other.cost_basis
    raw_cost_price = cost_basis / shares
    raw_mark_price = other.raw_mark_price if other.raw_mark_price > 0 else self.raw_mark_price
    dividends = self.dividends + other.dividends
    adj_cost_basis = (self.shares * self._adj_cost_price) + (other.shares * other._adj_cost_price)
    adj_cost_price = adj_cost_basis / shares if shares > 0 else 0.0
    # Retain holding duration from existing holding if present
    h_days = self._holding_days if self.shares > 0 else other._holding_days
    return Position(
      shares,
      raw_cost_price,
      raw_cost_price=raw_cost_price,
      raw_mark_price=raw_mark_price,
      dividends=dividends,
      adj_cost_price=adj_cost_price,
      holding_days=h_days,
    )

  def __sub__(self, other: "Position") -> "Position":
    shares = self.shares - other.shares
    if shares <= 0:
      return Position.zero()
    # Partial liquidation retains same per-share average cost
    raw_cost_price = self.raw_cost_price
    raw_mark_price = other.raw_mark_price if other.raw_mark_price > 0 else self.raw_mark_price
    ratio = shares / self.shares if self.shares > 0 else 0.0
    dividends = self.dividends * ratio
    adj_cost_price = self._adj_cost_price
    return Position(
      shares,
      raw_cost_price,
      raw_cost_price=raw_cost_price,
      raw_mark_price=raw_mark_price,
      dividends=dividends,
      adj_cost_price=adj_cost_price,
      holding_days=self._holding_days,
    )

  def __str__(self):
    return f"Position(shares={self.shares}, price={self.price})"


class Operation:
  """Operation is a operation in a day of a backtest account"""

  def __init__(self, action: int, position: Position | None):
    self.action = action
    self.position = position

  @staticmethod
  def keep(price: float) -> "Operation":
    return Operation(ACTION_KEEP, Position(0, price))

  @staticmethod
  def buy(position: Position) -> "Operation":
    return Operation(ACTION_BUY, position)

  @staticmethod
  def buy_percent(percent: float, price: float) -> "Operation":
    return Operation(ACTION_BUY_PERCENT, Position(percent, price))

  @staticmethod
  def sell(position: Position) -> "Operation":
    return Operation(ACTION_SELL, position)

  @staticmethod
  def sell_percent(percent: float, price: float) -> "Operation":
    return Operation(ACTION_SELL_PERCENT, Position(percent, price))

  @staticmethod
  def buy_no_cash(position: Position) -> "Operation":
    return Operation(ACTION_BUY_NO_CASH, position)

  @staticmethod
  def sell_no_hold(position: Position) -> "Operation":
    return Operation(ACTION_SELL_NO_HOLD, position)

  def __str__(self):
    kind = "None"
    if self.action == ACTION_KEEP:
      kind = "Keep"
    elif self.action == ACTION_BUY:
      kind = "Buy"
    elif self.action == ACTION_BUY_PERCENT:
      kind = "BuyPercent"
    elif self.action == ACTION_SELL:
      kind = "Sell"
    elif self.action == ACTION_SELL_PERCENT:
      kind = "SellPercent"
    elif self.action == ACTION_BUY_NO_CASH:
      kind = "BuyNoCash"
    elif self.action == ACTION_SELL_NO_HOLD:
      kind = "SellNoHold"
    if self.position is None:
      return f"{kind}"
    return f"{kind}({self.position})"


@dataclass
class FeeItem:
  ts: int = 0
  commission_buy: float = 0.0
  min_commission_buy: float = 0.0
  tax_buy: float = 0.0
  transaction_fee_buy: float = 0.0
  commission_sell: float = 0.0
  min_commission_sell: float = 0.0
  tax_sell: float = 0.0
  transaction_fee_sell: float = 0.0

  def buy(self, value: float) -> float:
    if value == 0:
      return 0.0

    commission = value * self.commission_buy
    min_commission = self.min_commission_buy
    tax = value * self.tax_buy
    transaction_fee = value * self.transaction_fee_buy
    return max(commission, min_commission) + tax + transaction_fee

  def sell(self, value: float) -> float:
    if value == 0:
      return 0.0
    commission = value * self.commission_sell
    min_commission = self.min_commission_sell
    tax = value * self.tax_sell
    transaction_fee = value * self.transaction_fee_sell
    return max(commission, min_commission) + tax + transaction_fee


DEFAULT_FEE_CONFIG: list[dict] = [
  {
    "ts": 0,
    "commission_buy": 0.0003,
    "min_commission_buy": 5.0,
    "tax_buy": 0.0,
    "transaction_fee_buy": 0.00002,
    "commission_sell": 0.0003,
    "min_commission_sell": 5.0,
    "tax_sell": 0.0010,
    "transaction_fee_sell": 0.00002,
  },
  {
    "ts": 1651190400,
    "commission_buy": 0.0003,
    "min_commission_buy": 5.0,
    "tax_buy": 0.0,
    "transaction_fee_buy": 0.00001,
    "commission_sell": 0.0003,
    "min_commission_sell": 5.0,
    "tax_sell": 0.0010,
    "transaction_fee_sell": 0.00001,
  },
  {
    "ts": 1693180800,
    "commission_buy": 0.0003,
    "min_commission_buy": 5.0,
    "tax_buy": 0.0,
    "transaction_fee_buy": 0.00001,
    "commission_sell": 0.0003,
    "min_commission_sell": 5.0,
    "tax_sell": 0.0005,
    "transaction_fee_sell": 0.00001,
  },
]


class Fee:
  def __init__(
    self,
    config: list[FeeItem] | list[str] | list[dict] | str | Path | bytes | None = None,
  ):
    """Initialize a Fee calculator.

    When `config` is None, creates a zero-fee model (`[FeeItem()]`).
    Use `Fee.default()` to load the project default A-share fee schedule
    (`etc/fee.json`), or `Fee.zero()` for an explicit zero-fee model.
    """
    def build_fee_item(x):
      return FeeItem(**x)

    self.config: list[FeeItem]
    if isinstance(config, list):
      items: list[FeeItem] = []
      for x in config:
        if isinstance(x, FeeItem):
          items.append(x)
        elif isinstance(x, str):
          items.append(json.loads(x, object_hook=build_fee_item))
        elif isinstance(x, dict):
          items.append(FeeItem(**x))
        else:
          raise TypeError(f"Unsupported fee config item type: {type(x).__name__}")
      items.sort(key=lambda x: x.ts)
      self.config = items
    elif isinstance(config, (str, Path)):
      p = Path(config)

      if p.is_file():
        self.config = json.load(p.open("r", encoding="utf-8"), object_hook=build_fee_item)
      else:
        project_p = Path(__file__).resolve().parent.parent / p
        if project_p.is_file():
          self.config = json.load(project_p.open("r", encoding="utf-8"), object_hook=build_fee_item)
        else:
          try:
            self.config = json.loads(str(config), object_hook=build_fee_item)
          except Exception:
            logger.warning(
              "Fee config '%s' not found or invalid JSON, falling back to default fee configuration",
              config,
            )
            self.config = [FeeItem(**item) for item in DEFAULT_FEE_CONFIG]
    elif isinstance(config, bytes):
      self.config = json.loads(config.decode("utf-8"), object_hook=build_fee_item)
    else:
      self.config = [FeeItem()]

    # add a default fee item at the beginning when no fee item is provided
    if len(self.config) == 0:
      self.config = [FeeItem()]
    self.config.sort(key=lambda x: x.ts)

  def apply_overrides(self, overrides: dict[str, Any] | None) -> None:
    """Apply fee parameter overrides from a dict (e.g. from CLI -a arguments)."""
    if not overrides:
      return

    applied: dict[str, float] = {}
    for item in self.config:
      if "commission" in overrides:
        c = float(overrides["commission"])
        item.commission_buy = c
        item.commission_sell = c
        applied["commission"] = c
      if "min_commission" in overrides:
        mc = float(overrides["min_commission"])
        item.min_commission_buy = mc
        item.min_commission_sell = mc
        applied["min_commission"] = mc
      if "tax" in overrides:
        t = float(overrides["tax"])
        if getattr(item, "tax_buy", 0.0) > 0 and getattr(item, "tax_sell", 0.0) == 0.0:
          item.tax_buy = t
        elif getattr(item, "tax_sell", 0.0) > 0 and getattr(item, "tax_buy", 0.0) == 0.0:
          item.tax_sell = t
        else:
          item.tax_sell = t
        applied["tax"] = t
      if "transaction_fee" in overrides:
        tf = float(overrides["transaction_fee"])
        item.transaction_fee_buy = tf
        item.transaction_fee_sell = tf
        applied["transaction_fee"] = tf

      for field in (
        "commission_buy",
        "commission_sell",
        "min_commission_buy",
        "min_commission_sell",
        "tax_buy",
        "tax_sell",
        "transaction_fee_buy",
        "transaction_fee_sell",
      ):
        if field in overrides:
          val = float(overrides[field])
          setattr(item, field, val)
          applied[field] = val

    if applied:
      logger.info("Fee configuration overridden by parameters: %s", applied)

  @classmethod
  def zero(cls) -> "Fee":
    """Return a zero-fee model for frictionless analytical tests."""
    return cls([FeeItem()])

  @classmethod
  def default(cls) -> "Fee":
    """
    Return a Fee instance initialized with default project fee config.
    Tries ./etc/fee.json and project_root/etc/fee.json, falling back to DEFAULT_FEE_CONFIG.
    """
    for candidate in [
      Path.cwd() / "etc" / "fee.json",
      Path(__file__).resolve().parent.parent / "etc" / "fee.json",
    ]:
      if candidate.is_file():
        try:
          return cls(candidate)
        except Exception as e:
          logger.warning("Failed to load fee config from %s: %s", candidate, e)
    return cls([FeeItem(**item) for item in DEFAULT_FEE_CONFIG])

  @classmethod
  def load(
    cls,
    config: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
  ) -> "Fee":
    """
    Load Fee from a given file path or JSON string, optionally applying overrides.
    If config is empty/None or file not found, fall back to default fee configuration.
    """
    fee: "Fee"
    if not config:
      fee = cls.default()
    else:
      p = Path(config)
      if p.is_file():
        try:
          fee = cls(p)
        except Exception as e:
          logger.warning(
            "Failed to load fee config from %s: %s, falling back to default fee",
            p,
            e,
          )
          fee = cls.default()
      else:
        project_p = Path(__file__).resolve().parent.parent / p
        if project_p.is_file():
          try:
            fee = cls(project_p)
          except Exception as e:
            logger.warning(
              "Failed to load fee config from %s: %s, falling back to default fee",
              project_p,
              e,
            )
            fee = cls.default()
        elif isinstance(config, str) and config.strip().startswith(("{", "[")):
          try:
            fee = cls(config)
          except Exception as e:
            logger.warning(
              "Failed to parse fee JSON config: %s, falling back to default fee",
              e,
            )
            fee = cls.default()
        else:
          logger.warning(
            "Fee config '%s' not found, falling back to default fee configuration",
            config,
          )
          fee = cls.default()

    if overrides:
      fee.apply_overrides(overrides)
    return fee

  def get(self, ts: int) -> FeeItem:
    """
    find the last fee item whose ts is less than or equal to the given ts
    Args:
      ts: timestamp
    Returns:
      fee item
    """
    for i in range(len(self.config)):
      if self.config[i].ts > ts:
        if i == 0:
          return self.config[0]
        return self.config[i - 1]
    return self.config[-1]

  def to_sim_rules(self) -> list[FeeItem]:
    """Return fee rules directly; ``alpha.sim`` multiplies ``transaction_fee_*`` by trade value."""
    return list(self.config)


class Record:
  """Record is a record of a backtest account"""

  def __init__(
    self,
    ts: int,
    operation: Operation,
    cash: float,
    hold_profit: float,
    position: Position,
    deducted: float,
  ):
    """
    Args:
      ts: timestamp of the record
      operation: incoming operation of the record
      cash: cash after operation
      hold_profit: profit when position was bought
      position: position after operation
      deducted: deducted commission and other fees
    """

    """the date of the record"""
    self.ts = ts
    """incoming operation of the record"""
    self.operation = operation
    """cash after operation"""
    self.cash = cash
    """profit when position was bought"""
    self.hold_profit = hold_profit
    """position after operation"""
    self.position = position
    """value of position"""
    self.value = self.position.market_value
    """total assets"""
    self.assets = self.cash + self.value
    """deducted commission and other fees"""
    self.deducted = deducted


class Account:
  """Account is a backtest account, with initial cash and data provider

  data_provider used to get the actions, price, dividend, commission, etc.
  """

  def __init__(
    self,
    initial_cash: float,
    dp: DataProvider,
    /,
    group: int = 0,
    fee: Fee | None = None,
    unit: int = 100,
    slippage: float = 0.0,
    *,
    max_participation: float | None = None,
    open_participation_factor: float = 0.15,
    impact_coeff: float = 0.0,
    clamp_exec_price: bool = False,
    dividend_tax: bool = False,
    price_tick: np.ndarray | None = None,
    _dates_i64: np.ndarray | None = None,
    _skip_fill: bool = False,
  ):
    """
    Args:
      initial_cash: initial cash of the account
      dp: data provider of the account, the data kinds will be used are:
        - "price": price of the stock, without dividend
        - "transfer_shares": transfers per share in dividend
        - "dividend": dividend per share in dividend
        - "right_shares": right share per share in dividend
        - "right_price": right price per share in dividend
      fee: Fee model (defaults to `Fee.default()`, matching CLI; pass `Fee.zero()` for zero fees).
      unit: trading unit, default is 100
      slippage: slippage of the buy and sell operations, for buy: deal_price = price * (1 + slippage), for sell: deal_price = price * (1 - slippage)
      max_participation: Maximum fraction of bar volume allowed per order in ``(0, 1]`` (None disables cap).
      open_participation_factor: Volume fraction proxy used for ``next_open`` call auction liquidity cap.
      impact_coeff: Square-root market impact coefficient ``Y`` (0 disables nonlinear market impact).
      clamp_exec_price: Round execution prices to valid tick increments and clamp within daily limit bounds.
      dividend_tax: Enable A-share differential dividend personal income tax (20%/10%/0% via FIFO lots).
      price_tick: Optional per-group minimum tick size array (length ``dp.groups``).
    """
    validate_realism_params(
      max_participation=max_participation,
      open_participation_factor=open_participation_factor,
      impact_coeff=impact_coeff,
    )

    """initial cash of the account"""
    self.initial_cash = initial_cash
    self.cash = initial_cash
    """data provider of the account"""
    self.dp = dp
    """trading unit"""
    self.unit = unit
    """position of the account"""
    self.position = Position(0, 0)
    self._holding_bars = 0
    """assets after first buy operation"""
    self.per_assets = 0.0
    """deducted commission and other fees"""
    self.deducted = 0.0
    """realism execution configuration and diagnostics"""
    self.max_participation: float | None = (
      float(max_participation) if max_participation is not None else None
    )
    self.open_participation_factor: float = float(open_participation_factor)
    self.impact_coeff: float = float(impact_coeff)
    self.clamp_exec_price: bool = bool(clamp_exec_price)
    self.dividend_tax: bool = bool(dividend_tax)
    self.price_tick: np.ndarray | None = (
      np.asarray(price_tick, dtype=np.float64) if price_tick is not None else None
    )
    self.dividend_tax_paid: float = 0.0
    self.partial_fill_count: int = 0
    self.clipped_order_value: float = 0.0
    self.forfeited_rights_events: int = 0
    self.forfeited_rights_shares: float = 0.0
    self.forfeited_rights_loss: float = 0.0
    self._lots: deque[TaxLot] = deque()
    """records of the account (materialized lazily when backed by Rust trades)"""
    self._records: list[Record] | None = []
    self._raw_trades: tuple[dict[str, np.ndarray], int, int] | None = None
    """fee calculator"""
    self.fee = fee if fee is not None else Fee.default()
    """slippage of the buy and sell operations"""
    self.slippage = slippage
    """group index"""
    self.group = group
    """execution mode ('next_vwap' or 'next_open')"""
    self.exec_mode: str = DEFAULT_EXEC_MODE

    s = self.group * dp.bars
    e = s + dp.bars
    """dates of current group"""
    if _dates_i64 is not None:
      self.dates = _dates_i64[s:e]
    else:
      self.dates = dp.dates[s:e].astype('datetime64[s]').astype(int)
    """history of assets for current group"""
    self.assets = dp.all("assets", create_if_not_exist=np.float64)[s:e]
    """history of rate of return for current group"""
    self.ror = dp.all("ror", create_if_not_exist=np.float64)[s:e]
    """history of rate of return since last clear"""
    self.ror_hold = dp.all("ror_hold", create_if_not_exist=np.float64)[s:e]

    self.actions = dp.all("actions", create_if_not_exist=np.int32)[s:e]
    self.action_shares = dp.all("action_shares", create_if_not_exist=np.float64)[s:e]

    """corporate actions"""
    if _skip_fill:
      self.dividends = None  # type: ignore[assignment]
      self.transfer_shares = None  # type: ignore[assignment]
      self.right_shares = None  # type: ignore[assignment]
      self.right_prices = None  # type: ignore[assignment]
    else:
      self.dividends = dp.all("dividend")[s:e] if "dividend" in dp.data else np.zeros(dp.bars, dtype=np.float64)
      self.transfer_shares = dp.all("transfer_shares")[s:e] if "transfer_shares" in dp.data else np.zeros(dp.bars, dtype=np.float64)
      self.right_shares = dp.all("right_shares")[s:e] if "right_shares" in dp.data else np.zeros(dp.bars, dtype=np.float64)
      self.right_prices = dp.all("right_price")[s:e] if "right_price" in dp.data else np.zeros(dp.bars, dtype=np.float64)

      self.assets.fill(initial_cash)
      self.ror.fill(0.0)
      self.actions.fill(ACTION_KEEP)
      self.action_shares.fill(0.0)

  @property
  def records(self) -> list[Record]:
    if self._records is None:
      self._records = self._materialize_records()
    return self._records

  @records.setter
  def records(self, val: list[Record]):
    self._records = val
    self._raw_trades = None

  def _materialize_records(self) -> list[Record]:
    raw_info = self._raw_trades
    if raw_info is None:
      return []
    trades, start, end = raw_info
    if end <= start:
      return []
    t_bars = trades["bar"][start:end].tolist()
    t_actions = trades["action"][start:end].tolist()
    t_shares = trades["shares"][start:end].tolist()
    t_prices = trades["deal_price"][start:end].tolist()
    t_fees = trades["fee"][start:end].tolist()
    t_cash = trades["cash_after"][start:end].tolist()
    t_pos_sh = trades["pos_shares"][start:end].tolist()
    t_cost = trades["raw_cost_price"][start:end].tolist()

    recs: list[Record] = []
    for k in range(len(t_bars)):
      act = t_actions[k]
      sh = t_shares[k]
      dp_val = t_prices[k]
      if act == ACTION_BUY:
        op = Operation.buy(Position(sh, dp_val))
      elif act == ACTION_SELL:
        op = Operation.sell(Position(sh, dp_val))
      elif act == ACTION_BUY_NO_CASH:
        op = Operation.buy_no_cash(Position(0.0, 0.0))
      elif act == ACTION_SELL_NO_HOLD:
        op = Operation.sell_no_hold(Position(0.0, 0.0))
      else:
        op = Operation(act, Position(sh, dp_val))
      pos_snap = Position(t_pos_sh[k], t_cost[k])
      recs.append(Record(t_bars[k], op, t_cash[k], 0.0, pos_snap, t_fees[k]))
    return recs

  def clone(
    self,
    group: int = 0,
    *,
    _dates_i64: np.ndarray | None = None,
    _skip_fill: bool = False,
  ) -> "Account":
    acc = Account(
      self.cash,
      self.dp,
      group=group,
      fee=self.fee,
      unit=self.unit,
      slippage=self.slippage,
      max_participation=self.max_participation,
      open_participation_factor=self.open_participation_factor,
      impact_coeff=self.impact_coeff,
      clamp_exec_price=self.clamp_exec_price,
      dividend_tax=self.dividend_tax,
      price_tick=self.price_tick,
      _dates_i64=_dates_i64,
      _skip_fill=_skip_fill,
    )
    acc.exec_mode = self.exec_mode
    return acc

  @property
  def asset(self):
    """current asset"""
    return self.position.value + self.cash

  def do_operation(self, ts: int, operation: Operation):
    """
    perform operation, add record to records

    Args:
        ts: timestamp of the record
        operation: incoming operation of the record
    """

    if operation.position is None:
      raise ValueError(f"invalid operation: {operation}")

    fee = 0.0
    if (
      self.position.shares > 0
      and self.dividends is not None
      and self.transfer_shares is not None
      and self.right_shares is not None
      and self.right_prices is not None
    ):
      dividend = self.dividends[ts]
      transfer_shares = self.transfer_shares[ts]
      right_share = self.right_shares[ts]
      right_price = self.right_prices[ts]

      if dividend > 0 or transfer_shares > 0 or right_share > 0:
        if dividend > 0 and not np.isnan(dividend):
          self.cash += self.position.shares * dividend
          self.position.dividends += self.position.shares * dividend
        if transfer_shares > 0 and not np.isnan(transfer_shares):
          old_shares = self.position.shares
          self.position.shares += self.position.shares * transfer_shares
          if self.position.shares > 0:
            ratio = old_shares / self.position.shares
            self.position.raw_cost_price *= ratio
        actual_paid_r = 0.0
        if right_share > 0 and not np.isnan(right_share):
          max_right_shares = self.position.shares * right_share
          if right_price > 0 and not np.isnan(right_price):
            affordable = int(self.cash / right_price) if self.cash > 0 else 0
            actual_right = min(max_right_shares, float(affordable))
            self.cash -= actual_right * right_price
            right_cost = actual_right * right_price
            actual_paid_r = actual_right
            if actual_right + 1e-9 < max_right_shares:
              forfeited = max(max_right_shares - actual_right, 0.0)
              ref_p = self.position.raw_mark_price if self.position.raw_mark_price > 0 else self.position.raw_cost_price
              self.forfeited_rights_events += 1
              self.forfeited_rights_shares += forfeited
              self.forfeited_rights_loss += compute_forfeited_rights_loss(
                forfeited, ref_p, float(dividend), float(transfer_shares), float(right_share), float(right_price),
              )
          else:
            actual_right = max_right_shares
            right_cost = 0.0
            actual_paid_r = actual_right
          if actual_right > 0:
            old_shares = self.position.shares
            old_cost = self.position.cost_basis
            self.position.shares += actual_right
            if self.position.shares > 0:
              self.position.raw_cost_price = (old_cost + right_cost) / self.position.shares
              if right_cost > 0:
                self.position._adj_cost_price = update_adj_cost_for_paid_rights(
                  self.position._adj_cost_price,
                  old_shares,
                  self.position.shares,
                  actual_right,
                  float(right_price),
                  float(dividend),
                  float(transfer_shares),
                  getattr(self.dp, "data", None),
                  self.group * self.dp.bars,
                  ts,
                )
        apply_corp_to_lots(
          self._lots,
          float(dividend),
          float(transfer_shares),
          actual_paid_r,
          int(self.dates[ts]),
          ts,
        )

    op_price = operation.position.price
    is_valid_price = not np.isnan(op_price) and op_price > 0

    if operation.action == ACTION_BUY:
      operation, fee = self.do_buy(ts, operation.position)
    elif operation.action == ACTION_BUY_PERCENT:
      if not is_valid_price:
        operation, fee = Operation.buy_no_cash(Position(0, 0)), 0.0
      else:
        operation, fee = self.do_buy(
          ts,
          Position.from_cash(
            self.cash * operation.position.shares, operation.position.price, self.unit
          ),
        )
    elif operation.action == ACTION_SELL:
      if not is_valid_price:
        operation, fee = Operation.sell_no_hold(Position(0, 0)), 0.0
      else:
        operation, fee = self.do_sell(ts, operation.position)
    elif operation.action == ACTION_SELL_PERCENT:
      if not is_valid_price:
        operation, fee = Operation.sell_no_hold(Position(0, 0)), 0.0
      else:
        operation, fee = self.do_sell(
          ts,
          Position(
            self.position.shares * operation.position.shares,
            operation.position.price,
          ),
        )
    elif operation.action == ACTION_KEEP:
      if is_valid_price:
        self.position.price = operation.position.price
    else:
      raise ValueError(f"invalid operation: {operation}")

    hold_profit = (
      (self.asset - self.per_assets) / self.per_assets if self.per_assets > 0 else 0.0
    )
    self.records.append(
      Record(ts, operation, self.cash, hold_profit, self.position, fee)
    )
    self.assets[ts] = self.asset
    self.ror[ts] = self.asset / self.assets[0] - 1
    self.ror_hold[ts] = hold_profit
    self.actions[ts] = operation.action
    self.action_shares[ts] = (
      operation.position.shares if operation.position is not None else 0.0
    )
    if self.position.shares > 0:
      self._holding_bars += 1
      self.position.holding_days = self._holding_bars
    else:
      self._holding_bars = 0
      self.position.holding_days = 0
    logger.debug(
      f"group: {self.group}, ts: {ts}, operation: {operation}, cash: {self.cash}, position: {self.position}, asset: {self.asset}, ror: {self.ror[ts]}"
    )

  def do_buy(self, ts: int, position: Position) -> tuple[Operation, float]:
    """
    perform buy operation

    Args:
        ts: timestamp of the record
        position: position to buy

    Returns:
        operation: because buy operation may be rejected or partially filled, return the actual operation
    """

    if self.cash <= 0 or np.isnan(position.price) or position.price <= 0:
      return Operation.buy_no_cash(Position(0, 0)), 0.0

    fee_item = self.fee.get(self.dates[ts])
    fee = fee_item.buy(position.value)
    if position.value + fee > self.cash:
      position = Position.from_cash(max(self.cash - fee, 0.0), position.price, self.unit)
      fee = fee_item.buy(position.value)
      while position.shares > 0 and position.value + fee > self.cash:
        position = Position(max(position.shares - self.unit, 0.0), position.price)
        fee = fee_item.buy(position.value)

    if position.shares <= 0:
      return Operation.buy_no_cash(Position(0, 0)), 0.0

    # Initialize adjusted equivalent price if data available
    j = self.group * self.dp.bars + ts
    adj_cost = position.price
    if hasattr(self.dp, "data") and "close" in self.dp.data and "price" in self.dp.data:
      raw_p = self.dp.data["price"][j]
      fw_p = self.dp.data["close"][j]
      if raw_p > 0 and not np.isnan(raw_p) and not np.isnan(fw_p):
        adj_cost = position.price * (fw_p / raw_p)
    position._adj_cost_price = float(adj_cost)

    self.cash -= position.value + fee
    self.position += position
    self.deducted += fee
    self._lots.append(TaxLot(entry_ts=int(self.dates[ts]), entry_bar=ts, shares=float(position.shares)))
    if self.per_assets == 0:
      self.per_assets = self.asset
    return Operation.buy(position), fee

  def do_sell(self, ts: int, position: Position) -> tuple[Operation, float]:
    """
    perform sell operation
    Args:
        ts: timestamp of the record
        position: position to sell

    Returns:
        operation: because sell operation may be rejected or partially filled, return the actual operation
    """

    if position.shares > self.position.shares:
      position.shares = self.position.shares

    if position.shares == 0:
      return Operation.sell_no_hold(Position(0, 0)), 0.0

    fee_item = self.fee.get(self.dates[ts])
    fee = fee_item.sell(position.value)
    div_tax = consume_lots_for_sell(
      self._lots,
      float(position.shares),
      int(self.dates[ts]),
      ts,
      self.dividend_tax,
    )
    self.dividend_tax_paid += div_tax
    self.cash += position.value - fee - div_tax
    self.position -= position
    self.deducted += fee + div_tax
    if self.position.shares == 0:
      self.per_assets = 0.0
      self._lots.clear()
    return Operation.sell(position), fee + div_tax

  @property
  def holding_ror(self) -> float:
    """Holding rate of return of the current position as a decimal (e.g. -0.05 for -5%)."""
    return self.position.holding_ror

  @property
  def holding_pnl(self) -> float:
    """Holding profit/loss amount of the current position."""
    return self.position.holding_pnl

  def cost_price(self, adjusted: bool = False) -> float:
    """Return position acquisition cost price.

    Args:
      adjusted: If True, returns adjusted equivalent cost (adj_cost_price),
        safe to compare with `ctx.close`. If False, returns unadjusted raw execution cost.
    """
    return self.position.adj_cost_price if adjusted else self.position.raw_cost_price

  @property
  def holding_days(self) -> int:
    """Number of bars current position has been held."""
    return getattr(self, "_holding_bars", 0)
