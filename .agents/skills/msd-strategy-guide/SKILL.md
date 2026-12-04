---
name: msd-strategy-guide
description: guide user to write a stock strategy use msd stack
---

# Technical stack

Programming language: Python 3.12+
Package manager: `uv` is preferred when it had installed, or use `pip` create a local virtual environment.
Database: msd, see [msd setup guide](./references/msd.md).
Algorithm Library: [py-alpha-lib](./references/algo.md), polars, numpy
Strategy Framework: msd-backtest


# Preparation

- Ensure `msd-backtest[server]` (which includes `msd-backtest[cli]`) is installed via the project package manager (`uv add "msd-backtest[server]"` or `pip install "msd-backtest[server]"`). If running strictly in CLI mode without the Web UI, `msd-backtest[cli]` is sufficient.
- Ensure `MSD_HOST` environment variable be set, can be find in `.env` file or test by shell command `env | grep MSD_HOST`. If not set, you can ask the user to set it first. When user can't provide it, you can ask and install it by [msd setup guide](./references/msd.md).
- `MSD_BT_FEE` is optional. `./etc/fee.json` can be used to customize trade fees, defaulting to standard rates if omitted:

# Write Strategy

The `msd-backtest` import name is `mbt`, it's well documented. After python env setup, use `[uv run] python -m pydoc mbt` to read it.

There are 4 kinds of Strategy / Research artifacts

- Factor: Used to research, validate, and compare cross-sectional alpha factors (IC/RankIC, quantile returns, turnover, neutrality, causality checks) via Python `Factor` classes or `alpha.lang` expressions before deploying into a portfolio strategy.
- Selector: Used to build cross-sectional stock selection
- Trading: Use to build time series trading signals strategy, each stock has it's fund account, such strategies are often used to evaluate performance on a per-stock basis.
- Portfolio: Use to build  time series trading signals strategy, but share a portfolio account, such strategies are usually paired with a stock-selection strategy for portfolio rebalancing, and then the overall performance is evaluated.

So, first, please choose what will be build, then reading the relevant documentation to proceed with the build.

- [How to build and evaluate a factor](./references/factor.md)
- [How to build a selector](./references/selector.md)
- [How to build a trading strategy](./references/trading.md)
- [How to build a portfolio trading strategy](./references/portfolio.md)


## Strategy Metadata (`M_AUTHOR`)

When writing a strategy file, define a module-level constant `M_AUTHOR` near the top of the file (right after `logger` / imports) and fill in your own model name, for example:

```python
M_AUTHOR = "<Your Model Name>"  # e.g. "Gemini 4 Hydrogen", "Claude Sonnet 4"
```

Backtest overview reports (`mbt.run.overview`) automatically read `M_AUTHOR` to credit the authoring model.


## Combining Selector and Strategy in a Single File

A single `.py` file can define both a `Selector` (subclass of `mbt.Selector`) and a `Strategy` (subclass of `mbt.Strategy` or `mbt.PortfolioStrategy`):

- When running `mbt.run.cli <STRATEGY_PATH>` without `-s`, it automatically runs the `Selector` in the file first to select the stock pool, then runs `Strategy` on the selected stocks.
- Arguments passed via `-a key=value` are automatically matched and dispatched to `Selector.__init__` and `Strategy.__init__` by parameter name.


## Official Strategy Templates (Cookbook)

Before writing a strategy from scratch, check the official verified templates in package `mbt.strategy_templates`:
- `mbt.strategy_templates.fundamental_timing`: Fundamental screening + trend timing (combined Selector + PortfolioStrategy, Davis Double Play / Fisher / Dreman style).
- `mbt.strategy_templates.multifactor_rotation`: Cross-sectional multi-factor periodic rotation (Value + Quality + Momentum, periodic rebalancing using `ctx.rebalance_objs`).
- `mbt.strategy_templates.cta_momentum`: CTA pure price-volume momentum and channel tracking (Donchian breakout + ATR trailing stop, zero-overhead in `execute()` using vectorization in `prepare()`).

You can inspect or import templates directly via `from mbt import strategy_templates`:
- Read source: `inspect.getsource(strategy_templates.fundamental_timing)` or `strategy_templates.get_template_source("fundamental_timing")`
- Get file path: `strategy_templates.fundamental_timing.__file__` or `strategy_templates.get_template_path("fundamental_timing")`

# Optimize Strategy

- **Strategy return / parameter iteration**: When the user asks to optimize strategy performance, adjust parameters, or iterate across backtest rounds, read [guide of optimize](./references/optimize.md).
- **Computation performance & vectorization**: When writing full-market (`A_STOCKS*`) multi-factor families, event factors, rolling regressions, or speeding up slow `compute()` / `prepare()` pipelines (> 3 s), read [performance guide](./references/performance.md) and [algo reference](./references/algo.md).

If the user has not explicitly asked you to optimize trading parameters, do not tune strategy parameters on your own.

# Register Strategy & Share Link with `mbt.server`

When you finish writing (and optionally smoke-testing) a strategy, selector, or factor file, the recommended workflow is to ensure the local `mbt.server` is running in the background, register the file path, and present the strategy's clickable Web UI link to the user so they can immediately inspect parameters, run backtests, and explore results interactively:

1. **Ensure `mbt.server` is running** (starts in the background if not already running; idempotent and exits 0 if already healthy):

```bash
uv run mbt-server serve --daemon
```

2. **Register the strategy / selector / factor file** (idempotent on canonical file path; directly prints the clickable Web UI link on success, or the failure reason on stderr):

```bash
# Register without parameters (or idempotently refresh an existing strategy)
uv run mbt-server register <STRATEGY_PATH>

# Register a new file with default execution parameters (sets strategy default_params / default_mode)
uv run mbt-server register <STRATEGY_PATH> --mode portfolio -s A_STOCKS_EXCLUDE_ST -b 2023-01-01 -e 2025-12-31 -a hold_bars=5

# Already registered + parameters -> update strategy defaults in place (--update-default)
uv run mbt-server register <STRATEGY_PATH> --update-default --mode factor -s A_STOCKS_EXCLUDE_ST --neutralize industry,mktcap --cost-bps 15

# Already registered + parameters -> creates a new shortcut (BOTH --name and --notes are required)
uv run mbt-server register <STRATEGY_PATH> --name "2024沪深300" --notes "2024年沪深300回测方案" -s SH000300 -b 2024-01-01 -a hold_bars=10
```

   - **No parameters passed**: registers (or idempotently updates `name`/`notes` for) the strategy and prints `http://127.0.0.1:8765/strategies/<id>`.
   - **Parameters passed + file not yet registered**: registers the strategy and updates its `default_params` (and `default_mode` if `--mode` is given), printing `http://127.0.0.1:8765/strategies/<id>`.
   - **Parameters passed + file already registered + `--update-default`**: updates the strategy's `default_params` (and `default_mode` / `name` / `notes` if given) in place via `PATCH`, printing `http://127.0.0.1:8765/strategies/<id>`.
   - **Parameters passed + file already registered (without `--update-default`)**: creates a new shortcut under that strategy with those parameters (or updates the existing shortcut in place if one with the same `--name` already exists); **`--name` and `--notes` are both required** (fails fast if either is omitted), and prints `http://127.0.0.1:8765/strategies/<id>/shortcuts/<shortcut_id>`.
   - Supported parameter flags include `--mode`, `-s`/`--objs`, `--use-internal-selector`, `-b`/`--begin`, `-e`/`--end`, `-d`/`--select-date`, `-B`/`--benchmark`, `-c`/`--cash`, `-f`/`--fee`, `--exec-mode`, `--warmup-bars`, `--holdout`, `-m`/`--msd-host`/`--msd`, `-a`/`--args` (`key=value`), `--params '<JSON>'`, and factor evaluation flags (both `--factor-*` and unprefixed `mbt.factor` aliases: `--periods`, `--primary-period`, `--quantiles`, `--entry`, `--exclude-limit`/`--include-limit`, `--min-listed-days`, `--winsorize`, `--standardize`, `--neutralize`, `--cost-bps`, `--min-obs`, `--by-industry`, `--industry-category`, `--causality-check`/`--no-causality-check`, `--direction`, `--combine`, `--combine-min-ratio`, `--discrete-rebalance`). Include the printed link in your response to the user so they can click directly to open it in the Web UI.

- You can also look up the URL for an already-registered file without re-registering via `uv run mbt-server link <STRATEGY_PATH>`, check server health with `uv run mbt-server status`, or register via HTTP `POST http://127.0.0.1:8765/api/strategies` with JSON `{"path": "<ABS_STRATEGY_PATH>"}`.

