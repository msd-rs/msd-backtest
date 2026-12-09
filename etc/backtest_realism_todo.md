# Backtest Realism Improvement TODO

本文档记录在完成 `next_vwap` 默认撮合、P0 硬缺陷修复（滑点/手数/容差透传、逐 Bar `execute()` 因果顺序与 `universe_mask` 滞后、按成交额比例计收过户费与历史分段税费）及 P1 涨跌停精度/停牌/涨跌幅规则修复之后，仍待落地的回测真实度增强事项。

---

## 1. 撮合期流动性参与率上限与部分成交（Volume Participation Cap & Partial Fill）

- **现状**：`mbt/run/report.py` 已提供事后 `liquidity_diagnostics`（成交额占比 > 5% / > 10% 告警），但撮合引擎仍允许单笔订单超越当日市场总成交额 100% 成交。
- **影响**：小盘股、微盘股或大资金组合回测时，即使事后触发告警，净值曲线与夏普比率仍然虚高，且无法在参数搜索（Sweep）阶段自动惩罚流动性容量不足的方案。
- **改造方案**：
  1. 在 `SimConfig`、`Runner`、`PortfolioRunner` 及 CLI 中新增可选参数 `max_participation: float | None`（例如 `0.05` 或 `0.10`），以及 `next_open` 集合竞价容量折算系数。
  2. 在 `alpha-lib-rs`（`AccountBatch` / `Simulator` / `PortfolioEngine`）及 Python `Account` / `PortfolioAccount` 中传入每日市场成交量/成交额数组 `volume` / `amount`。
  3. 当买入或卖出需求超过 `daily_volume * max_participation` 时，按整手（买入）或上限（卖出）执行**部分成交**，并在组合调仓 `Pass 1 (Sell)` 释放现金后再精确缩放 `Pass 2 (Buy)`。
  4. 在交易记录与报告中新增 `partial_fill_count` 与流动性截断损失金额统计。

---

## 2. 非线性市场冲击成本模型（Market Impact & Volatility Slippage）

- **现状**：目前仅支持固定比例滑点 `deal_price * (1 ± slippage)`，无法反映大额订单或高波动日对冲击成本的非线性放大，也未区分 `next_open`（集合竞价流动性薄）与 `next_vwap`（全天均价）的冲击差异。
- **改造方案**：
  1. 在 `alpha-lib-rs` 与 `mbt` 中扩展可插拔滑点模型，支持经典平方根冲击公式：
     `impact = base_bps + k * sigma * sqrt(order_amount / daily_amount)`
  2. 支持为 `next_open` 与 `next_vwap` 配置不同的基准滑点或冲击系数。
  3. 同步更新 CLI（`--slippage-model`）、Server Schema 与 UI 参数面板。

---

## 3. 成交价涨跌停/日内极值钳位与最小变动价位（Tick）取整

- **现状**：加入滑点后，`exec_price = deal_price * (1 ± slippage)` 可能超出当日涨跌停价或当日 `[raw_low, raw_high]` 区间，且可能保留多位小数（非 A 股 0.01 元股票 / 0.001 元基金最小变动价位）。
- **改造方案**：
  1. 在 `mbt/shared/exec_mode.py` 导出并向引擎提供每日 `limit_up_price` / `limit_down_price` 及品种 `price_tick`（股票 `0.01`，基金 `0.001`）。
  2. 成交价先按 `price_tick` 向不利方向取整（买向上、卖向下），再钳位至 `[limit_down_price, limit_up_price]`（或可选钳位至 `[raw_low, raw_high]`）。

---

## 4. A 股股息红利差别化个人所得税

- **现状**：`Account.do_operation` 与 `PortfolioAccount.apply_corporate_actions` / Rust `PortfolioEngine` 将现金分红 100% 免税直接计入现金与 `dividends`，未扣减红利税。
- **影响**：对高股息短线轮动策略（持股 <= 1 个月税率 20%；1 个月至 1 年税率 10%；超过 1 年免税），当前回测会高估分红收益（尤其在除权除息日前买入、除息后立即卖出的策略）。
- **改造方案**：
  1. 明确分红除息时先全额入账（A 股实际在卖出时由中登公司按 FIFO 扣缴补税）。
  2. 在 `alpha-lib-rs`（`AccountState` / `PortfolioAccountState`）与 Python `Account` / `PortfolioAccount` 中引入 FIFO 买入批次队列（记录每批买入 `bar` / 日期与剩余股数），在 `do_sell` 时计算该批次持股天数并扣减相应期间已派发分红对应的差别化红利税（<= 1 个月 20%，1 个月~1 年 10%，> 1 年 0%）。
  3. 增加配置开关（如 `dividend_tax: bool = True`）以兼容历史无税基准对比。

---

## 5. 上游 `alpha-lib-rs` 原生支持按成交额比例计收 `transaction_fee`

- **现状**：`alpha-lib-rs`（`alpha-algo/src/sim/config.rs`）当前仍将 `transaction_fee_buy` / `transaction_fee_sell` 作为固定金额直接相加，目前在 `mbt/account.py` 中通过 `Fee.to_sim_rules()` 将过户费费率折算进 `tax_buy` / `tax_sell` 保证计算一致。
- **改造方案**：
  1. 在 `alpha-lib-rs` 的 `FeeRule::buy_fee` / `sell_fee` 中修改为 `value * self.transaction_fee_buy` / `value * self.transaction_fee_sell`（或显式区分费率字段与固定杂费字段）。
  2. 同步升级 `py-alpha-lib` 版本并移除 `mbt/account.py` 中 `to_sim_rules()` 的字段折算逻辑，使导出的成交费用明细语义更直观。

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

## 7. `next_vwap` 盘中早封板保守过滤与组合调仓盘前估值分离

- **现状**：
  - `limited_vwap` 已识别一字板、VWAP 封板与贴板 T 字板（`vwap >= limit_up - 0.005`），但对于早盘前 15 分钟冲板封死全天（如 9:45 后不再开板，全天 VWAP 仍低于涨停价较多）仍按 100% VWAP 成交。
  - `PortfolioAccount` / `PortfolioEngine` 在 `rebalance_step` 中使用当日 `deal_price`（全天 VWAP）计算总权益与下单股数，严格来说全天 VWAP 在盘前尚未知晓。
- **改造方案**：
  1. 在 CLI / `SimConfig` 暴露 `--strict-limit`（启用 `compute_limit_masks(..., strict_vwap_limit=True)`，凡收盘封板即禁止同向 VWAP 成交），供对涨跌停敏感的打板/超短策略做保守压力测试。
  2. 为组合调仓提供可选的“信号日估值定单（`signal_close` 估算目标股数）+ 执行日 `deal_price` 实际成交”模式，消除最后一点组合权重计算的日内前视。

---

## 8. 配股因现金不足被迫弃权诊断

- **现状**：`Account.do_operation`、`PortfolioAccount.apply_corporate_actions` 与 Rust 引擎在遇配股（`right_shares > 0`）且账户可用现金不足时，会自动按当前可用现金缩减甚至放弃全部配股，由于除权参考价按全额配股计算，弃权会直接造成真实的净值跳空损失，但目前无显式提示。
- **改造方案**：
  1. 在 Python 与 Rust 引擎中记录 `forfeited_rights_events` / `forfeited_rights_loss`。
  2. 在回测报告汇总中输出配股弃权次数与估算损失提醒，避免用户误以为是数据异常。

---

## 9. 因子评估（`mbt.factor`）与回测真实度进一步对齐

- **现状**：`mbt/factor/returns.py` 的 `compute_forward_returns` 通过 `buy_mask` 拦截了买入日涨停与停牌，但退出日遇到跌停（`limited == -1`）或停牌时仅将对应 cell 置 `NaN` 丢弃，而非模拟实际持有顺延至可卖出日；同时 `mbt.factor` 与 `mbt.server` 默认 `cost_bps = 0.0`。
- **改造方案**：
  1. 在 `mbt/factor/metrics.py` 的分层组合（Tranche）模拟中增加持仓延续约束：退出日若目标标的跌停或停牌，则顺延持有至首个可卖出日（同时占用次日仓位）。
  2. 在因子默认报告中并列展示 `gross`（0 费率）与参考双边摩擦成本（如单边 `10–15 bps`）后的净值指标，减少因子研究到实盘组合回测的落差。
