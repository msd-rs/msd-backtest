# Backtest Realism Improvement TODO

本文档记录在完成 `next_vwap` 默认撮合、P0 硬缺陷修复（滑点/手数/容差透传、逐 Bar `execute()` 因果顺序与 `universe_mask` 滞后、按成交额比例计收过户费与历史分段税费）及 P1 涨跌停精度/停牌/涨跌幅规则修复之后，仍待落地的回测真实度增强事项。

---

## 1. [已完成] 撮合期流动性参与率上限与部分成交（Volume Participation Cap & Partial Fill）

- **现状**：已完成。已在 `alpha-lib-rs`（`SimConfig`/`MarketSlices`/`AccountState`/`PortfolioEngine`）、`mbt`（`Account`/`PortfolioAccount`/`Runner`/`PortfolioRunner`）及 CLI/Worker（`--max-participation`、`--open-participation-factor`）中实现按日成交量比例封顶、部分成交（`next_open` 结合折算系数）及组合 `Pass 2` 现金动态缩放，并在 `Report.execution_diagnostics` 与 Markdown/JSON 报告中导出 `partial_fill_count` 与 `clipped_order_value`。

---

## 2. [已完成] 非线性市场冲击成本模型（Market Impact & Volatility Slippage）

- **现状**：已完成。已在 `alpha-lib-rs` 实现平方根冲击公式 `slippage + impact_coeff * sigma * sqrt(order_amount / eff_daily_amount)`，在 `mbt/shared/exec_mode.py` 提供无前视 1-bar 滞后波动率 `compute_daily_volatility`，并在 CLI/Worker 中接入 `--impact-coeff` 与 `--open-participation-factor`。

---

## 3. [已完成] 成交价涨跌停/日内极值钳位与最小变动价位（Tick）取整

- **现状**：已完成。`compute_limit_masks` 导出 `limit_up_price` / `limit_down_price`，`mbt.shared.get_price_tick` 提供股票 `0.01` / 基金 `0.001` 最小变动价位，`alpha-lib-rs` 与 `--clamp-price` 支持先按不利方向 Tick 取整（买向上、卖向下）再钳位至当日涨跌停价区间。

---

## 4. [已完成] A 股股息红利差别化个人所得税

- **现状**：已完成。已在 Rust `AccountState`/`PortfolioEngine` 及 Python `Account`/`PortfolioAccount` 实现 FIFO 买入批次税务跟踪，在卖出时按持股天数（<=30d 20%、31~365d 10%、>365d 0%）扣缴差别化红利税并记录 `dividend_tax_paid`，通过 `--dividend-tax` / `dividend_tax=True` 控制。

---

## 5. [已完成] 上游 `alpha-lib-rs` 原生支持按成交额比例计收 `transaction_fee`

- **现状**：已完成。已在 `alpha-lib-rs` `FeeRule::buy_fee` / `sell_fee` 中原生按 `value * transaction_fee_*` 计收，并简化 `mbt/account.py` `Fee.to_sim_rules()` 直接透传原始费率规则。

---

## 6. Point-in-Time 历史 ST、退市标的（幸存者偏差）与新股前 5 日无涨跌幅限制

- **现状**：
  - `mbt/shared/stocks.py` 中的 `A_STOCKS_EXCLUDE_ST` 仅依据当前最新的 `stock_infos` 快照过滤，存在时间穿越（提前剔除未来才 ST 的公司，或保留历史曾 ST 后摘帽的公司）。
  - 若 MSD 股票池缺少已退市股票历史 K 线，全市场因子与轮动策略存在幸存者偏差；且标的在回测中途退市或长期停牌时，`raw_mark_price` 会冻结在最后有效价格，缺乏持仓冻结警告。
  - 新股上市前 5 个交易日 A 股无涨跌幅限制（当前仅靠是否有足够前置价格，首日无前收不触发，但第 2~5 日若有前收且大涨 >10%/20% 会被 `compute_limit_masks` 误判为涨停限制买入）。
- **改造方案**：
  1. 依托 MSD 补充历史 `list_date`（上市日期）、历史 ST 变更区间表、退市日期与退市整理期状态。
  2. 在 `compute_limit_masks` 中对上市前 5 个交易日（以及主板/创业板/科创板对应的历史新股无涨跌幅期规则）将 `limit_ratio` 置为 `0.0`（不限价）。
  3. 在 `mbt/run/report.py` 中增加尾部停牌/退市冻结持仓检测：若期末持仓标的连续停牌超过阈值（如 >= 10 个交易日）或已无后续有效行情，在 Markdown/JSON 报告中给出 `> [!WARNING]` 与冻结资产占比。

---

## 7. [已完成] `next_vwap` 盘中早封板保守过滤与组合调仓盘前估值分离

- **现状**：已完成。已在 CLI/Loader 暴露 `--strict-limit`（开启 `strict_vwap_limit=True`），并在 `PortfolioAccount` / `PortfolioEngine` / CLI 中暴露 `--rebalance-ref-price`（可选 `deal` 或 `signal_close` 定单参考价）。

---

## 8. [已完成] 配股因现金不足被迫弃权诊断

- **现状**：已完成。已在 Rust 引擎、Python `Account` / `PortfolioAccount` 及回测报告（JSON/Markdown 警告）中记录并展示 `forfeited_rights_events`、`forfeited_rights_shares` 与估算损失 `forfeited_rights_loss`。

---

## 9. [已完成] 因子评估（`mbt.factor`）与回测真实度进一步对齐

- **现状**：已完成。已在 `mbt/factor/returns.py` 增加 `sell_mask` 退出日跌停/停牌顺延至首个可卖出日、在 `alpha.TRANCHE_RETURNS(..., exit_mask=...)` 中支持分层持仓顺延，并在 `QuantileAnalysis` 与 `FactorReport` 中并列展示 Gross vs Net（15 bps 参考或自定义 `cost_bps`）对比。
