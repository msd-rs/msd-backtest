# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

from mbt.strategy import Strategy, PortfolioStrategy
from mbt.shared.exec_mode import DEFAULT_EXEC_MODE
from typing import Any, IO
import inspect
import difflib
import logging

logger = logging.getLogger("backend")

SYSTEM_ARGS = {
  "commission",
  "min_commission",
  "tax",
  "transaction_fee",
  "slippage",
  "tolerance",
  "unit",
  "tradable_start",
  "cash",
  "portfolio",
  "summary",
  "fin_only_year",
  "fin_fields",
  "fin_lookback_days",
  "warmup_bars",
  "holdout",
  "exec_mode",
  "max_participation",
  "open_participation_factor",
  "impact_coeff",
  "clamp_price",
  "clamp_exec_price",
  "dividend_tax",
  "strict_limit",
  "rebalance_ref_price",
}


def parse_kv_args(args: list[str] | dict[str, Any] | None) -> dict[str, Any]:
  """Parse a list of 'key=val' strings into a typed dictionary."""
  if args is None:
    return {}
  if isinstance(args, dict):
    return dict(args)

  def try_val(s: str) -> Any:
    low = s.lower()
    if low in ("true", "t", "yes", "y", "on"):
      return True
    if low in ("false", "f", "no", "n", "off"):
      return False
    try:
      return int(s)
    except ValueError:
      pass
    try:
      return float(s)
    except ValueError:
      pass
    return s

  kwargs: dict[str, Any] = {}
  for item in args:
    if isinstance(item, str):
      if "=" not in item:
        raise ValueError(
          f"Invalid argument format '{item}' passed via -a/--args. Expected 'key=value' format."
        )
      k, v = item.split("=", 1)
      if not k.strip():
        raise ValueError(
          f"Invalid argument format '{item}' passed via -a/--args. Key cannot be empty."
        )
      kwargs[k.strip()] = try_val(v.strip())
  return kwargs


def instantiate_class(cls: type, args: list | dict[str, Any] | None = None):
  """Instantiate `cls` with either `key=val` kwargs (filtered by signature) or positional args."""
  if not args:
    return cls()

  if isinstance(args, dict) or (
    isinstance(args, list)
    and all(isinstance(x, str) and "=" in x for x in args)
  ):
    if cls.__init__ is object.__init__:
      return cls()

    kwargs = parse_kv_args(args)
    sig = inspect.signature(cls.__init__)
    valid_params = [p for p in sig.parameters if p != "self"]
    has_var_kw = any(
      p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if has_var_kw:
      for k in kwargs:
        if k not in sig.parameters and k not in SYSTEM_ARGS:
          matches = difflib.get_close_matches(k, valid_params, n=1, cutoff=0.7)
          if matches:
            logger.warning(
              f"Argument '{k}' passed to {cls.__name__} closely matches parameter '{matches[0]}', "
              f"possible typo? Valid parameters: {valid_params}"
            )
      return cls(**kwargs)

    unrecognized = [
      k for k in kwargs if k not in sig.parameters and k not in SYSTEM_ARGS
    ]
    for k in unrecognized:
      matches = difflib.get_close_matches(k, valid_params, n=1, cutoff=0.6)
      hint = f" (did you mean '{matches[0]}' ?)" if matches else ""
      logger.warning(
        f"Unrecognized argument '{k}' for {cls.__name__}{hint}. "
        f"Valid parameters: {valid_params}"
      )

    accepted = {
      k: v for k, v in kwargs.items() if k in sig.parameters and k != "self"
    }
    return cls(**accepted)

  return cls(*args)


class RunRequest:
  def __init__(
    self,
    strategy: str | IO | Strategy,
    objs: list[str],
    /,
    start: str,
    end: str,
    args: list | dict[str, Any] | None = None,
    fin_fields: list[str] | str | None = None,
    fin_only_year: bool = False,
  ):
    self.strategy = RunRequest.load_strategy(strategy, args=args)
    self.objs = objs
    self.start = start
    self.end = end
    self.fin_fields = fin_fields
    self.fin_only_year = fin_only_year
    self.portfolio: bool = False
    self.cash: float = 1000000.0
    self.summary: bool = False
    self.benchmark: str = ""
    self.selector: Any = None
    self.warmup_bars: int = 0
    self.exec_mode: str = DEFAULT_EXEC_MODE
    self.slippage: float | None = None
    self.unit: int | None = None
    self.tolerance: float | None = None
    self.fin_lookback_days: int | None = None
    self.starts: list[str] | None = None
    self.holdout: str | None = None
    self.raw_objs: list[str] = []
    self.kv_kwargs: dict[str, Any] | None = None
    self.strategy_path: str = ""
    self.notify: str | None = None
    self.notify_on_trade: bool = False
    self.notify_detail: Any = None
    self.overview: str | None = None
    self.max_participation: float | None = None
    self.open_participation_factor: float | None = None
    self.impact_coeff: float | None = None
    self.clamp_exec_price: bool | None = None
    self.dividend_tax: bool | None = None
    self.strict_limit: bool | None = None
    self.rebalance_ref_price: str | None = None

  @staticmethod
  def load_strategy(
    strategy: str | IO | Strategy, args: list | dict[str, Any] | None = None
  ) -> Strategy:
    import sys
    import os
    import importlib.util

    if isinstance(strategy, Strategy):
      return strategy

    if hasattr(strategy, "read"):
      # input is file-like object, read it and import it and return Strategy class instance in it
      if hasattr(strategy, "name") and strategy.name.endswith(".py"):
        path = os.path.abspath(strategy.name)
        if os.path.isfile(path):
          with open(path, "r", encoding="utf-8") as f:
            code_text = f.read()
          from .validator import check_strategy_source
          check_strategy_source(code_text, filename=path, fail_fast=True)

        dir_path = os.path.dirname(path)
        if dir_path not in sys.path:
          sys.path.insert(0, dir_path)

        module_name = os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec and spec.loader:
          module = importlib.util.module_from_spec(spec)
          spec.loader.exec_module(module)
          for obj in vars(module).values():
            if (
              isinstance(obj, type)
              and issubclass(obj, Strategy)
              and obj not in (Strategy, PortfolioStrategy)
            ):
              inst = instantiate_class(obj, args)
              setattr(inst, "_source_module", module)
              return inst

      content = strategy.read()
      if isinstance(content, bytes):
        content = content.decode("utf-8")
      return RunRequest.load_strategy(content, args=args)

    if isinstance(strategy, str):
      if os.path.isfile(strategy) and strategy.endswith(".py"):
        with open(strategy, "r", encoding="utf-8") as f:
          return RunRequest.load_strategy(f, args=args)

      from .validator import check_strategy_source
      check_strategy_source(strategy, filename="<strategy_source>", fail_fast=True)

      # input is source code, import it and return Strategy class instance in it
      loc = {}
      # Use the same dictionary for globals and locals to avoid NameError in class methods
      # also include Strategy class in the loc to avoid NameError
      loc["Strategy"] = Strategy
      loc["PortfolioStrategy"] = PortfolioStrategy
      exec(strategy, loc)
      for obj in loc.values():
        if (
          isinstance(obj, type)
          and issubclass(obj, Strategy)
          and obj not in (Strategy, PortfolioStrategy)
        ):
          return instantiate_class(obj, args)
      raise ValueError("No Strategy subclass found in source code")

    raise ValueError("Invalid strategy type")

  @staticmethod
  def from_json(
    data: str | IO[str] | IO[bytes] | bytes,
    /,
    objs: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    args: list | dict[str, Any] | None = None,
    fin_fields: list[str] | str | None = None,
    fin_only_year: bool | None = None,
  ) -> "RunRequest":
    import json

    if hasattr(data, "read"):
      content = data.read()
    else:
      content = data

    config = json.loads(content) #type: ignore


    return RunRequest(
      config.get("strategy"),
      objs if objs is not None else config.get("objs"),
      start=start if start is not None else config.get("start"),
      end=end if end is not None else config.get("end"),
      args=args if args is not None else config.get("args"),
      fin_fields=fin_fields if fin_fields is not None else config.get("fin_fields"),
      fin_only_year=fin_only_year if fin_only_year is not None else config.get("fin_only_year", False),
    )
