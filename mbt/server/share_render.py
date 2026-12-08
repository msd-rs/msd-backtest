# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""On-demand cached PNG overview and Hybrid PDF share card rendering for ``mbt.server``."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import polars as pl

from mbt.run.overview import PALETTE, _configure_fonts, _draw_card, render_strategy_overview
from mbt.run.report import Report
from mbt.server.storage import _decode_curve_lf, read_manifest
from mbt.server.worker import build_kv_kwargs, split_objs_text
from mbt.share.card import inspect_source_ast_only
from mbt.share.manifest import RunParams, ShareManifest, get_mbt_version, validate_safe_filename
from mbt.share.pdf_io import embed_strategy_into_pdf

_RENDER_LOCK = threading.Lock()


class RunNotReadyError(RuntimeError):
  """Raised when share artifacts are requested for a run that is not completed."""


def build_content_disposition(filename: str, *, attachment: bool = False) -> str:
  """Build an RFC 5987 safe inline or attachment ``Content-Disposition`` header."""
  p = Path(filename)
  ext = p.suffix or ""
  raw_stem = p.stem
  ascii_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_stem).strip("_")
  if not ascii_stem:
    ascii_stem = "strategy_share"
  ascii_name = f"{ascii_stem}{ext}"
  utf8_quoted = quote(filename, safe="")
  disposition = "attachment" if attachment else "inline"
  return f'{disposition}; filename="{ascii_name}"; filename*=UTF-8\'\'{utf8_quoted}'


def _load_run_spec(result_dir: Path, run_rec: dict[str, Any]) -> dict[str, Any]:
  spec_file = result_dir / "spec.json"
  if spec_file.is_file():
    try:
      return json.loads(spec_file.read_text(encoding="utf-8"))
    except Exception:
      pass
  rp = run_rec.get("resolved_params")
  return dict(rp) if isinstance(rp, dict) else {}


def _build_run_params_from_spec(spec: dict[str, Any], mode: str) -> RunParams | None:
  if mode not in ("portfolio", "timing"):
    return None

  raw_objs = split_objs_text(str(spec.get("objs") or ""))
  kv_args = build_kv_kwargs(
    spec.get("strategy_args") if isinstance(spec.get("strategy_args"), dict) else None,
    str(spec.get("extra_args") or ""),
  )
  raw_cash = spec.get("cash")
  cash_val = float(raw_cash) if raw_cash not in (None, "") else None
  raw_warmup = spec.get("warmup_bars")
  warmup_val = int(raw_warmup) if raw_warmup not in (None, "") else 0
  raw_lb = spec.get("fin_lookback_days")
  lb_val = int(raw_lb) if raw_lb not in (None, "") else None

  fin_raw = str(spec.get("fin_fields") or "")
  fin_fields = [f.strip() for f in fin_raw.split(",") if f.strip()] if fin_raw else []

  return RunParams(
    objs=raw_objs,
    start=str(spec.get("begin")) if spec.get("begin") else None,
    end=str(spec.get("end")) if spec.get("end") else None,
    portfolio=(mode == "portfolio"),
    cash=cash_val,
    benchmark=str(spec.get("benchmark")) if spec.get("benchmark") else None,
    args=kv_args,
    exec_mode=str(spec.get("exec_mode")) if spec.get("exec_mode") else None,
    warmup_bars=warmup_val,
    holdout=str(spec.get("holdout")) if spec.get("holdout") else None,
    fin_fields=fin_fields,
    fin_only_year=bool(spec.get("fin_only_year", False)),
    fin_lookback_days=lb_val,
  )


def _dates_to_yyyymmdd_int(dates: list[str]) -> np.ndarray:
  out: list[int] = []
  for idx, s in enumerate(dates):
    digits = "".join(ch for ch in str(s)[:10] if ch.isdigit())
    if len(digits) == 8:
      out.append(int(digits))
    else:
      out.append(20200101 + idx)
  return np.asarray(out, dtype=np.int64)


def _extract_source_meta(strategy_path: str | None) -> tuple[str, str, str]:
  """Return ``(title, docstring, author)`` via pure-AST inspection if possible."""
  if not strategy_path:
    return ("", "", "")
  p = Path(strategy_path)
  if not p.is_file() or p.suffix.lower() != ".py":
    return ("", "", "")
  try:
    text = p.read_text(encoding="utf-8")
    info = inspect_source_ast_only(text, str(p))
    return (
      str(info.get("title") or ""),
      str(info.get("docstring") or ""),
      str(info.get("author") or ""),
    )
  except Exception:
    return ("", "", "")


def _reconstruct_portfolio_report(
  result_dir: Path,
  manifest: dict[str, Any],
  spec: dict[str, Any],
) -> tuple[list[Report], Any, Any]:
  summary = manifest.get("summary") or {}
  metrics = dict(summary.get("metrics") or {})
  p_meta = (manifest.get("curves") or {}).get("portfolio") or {}
  curve_path = result_dir / str(p_meta.get("file", "curve.parquet"))
  enc_meta = p_meta.get("encoding") if isinstance(p_meta.get("encoding"), dict) else None
  df_curve = _decode_curve_lf(pl.scan_parquet(curve_path).sort("bar_idx"), enc_meta).collect()

  dates = [str(x) for x in df_curve["date"].to_list()]
  date_arr = _dates_to_yyyymmdd_int(dates)
  ror = np.asarray(df_curve["ror"].to_list(), dtype=np.float64)
  ror_orig = (
    np.asarray(df_curve["ror_original"].to_list(), dtype=np.float64)
    if "ror_original" in df_curve.columns
    else np.zeros(len(ror), dtype=np.float64)
  )
  bench_ror = (
    np.asarray(df_curve["benchmark_ror"].to_list(), dtype=np.float64)
    if "benchmark_ror" in df_curve.columns
    else np.zeros(len(ror), dtype=np.float64)
  )
  nav = (
    np.asarray(df_curve["nav"].to_list(), dtype=np.float64)
    if "nav" in df_curve.columns
    else (1.0 + ror)
  )
  actions = (
    np.asarray(df_curve["actions"].to_list(), dtype=np.int32)
    if "actions" in df_curve.columns
    else np.zeros(len(ror), dtype=np.int32)
  )

  tables = manifest.get("tables") or {}
  trades: list[dict[str, Any]] = []
  if "trades" in tables:
    t_file = result_dir / str(tables["trades"]["file"])
    if t_file.is_file():
      trades = pl.read_parquet(t_file).to_dicts()

  rebal_records: list[Any] = []
  if "rebalances" in tables:
    r_file = result_dir / str(tables["rebalances"]["file"])
    if r_file.is_file():
      for row in pl.read_parquet(r_file).to_dicts():
        rebal_records.append(SimpleNamespace(ts=0, **row))

  payload: dict[str, Any] = {
    **metrics,
    "date": date_arr,
    "ror": ror,
    "ror_hold": ror,
    "ror_original": ror_orig,
    "benchmark_ror": bench_ror,
    "benchmark_obj": str(summary.get("benchmark_obj") or p_meta.get("benchmark_obj") or spec.get("benchmark") or ""),
    "actions": actions,
    "price": nav,
    "fw_price": nav,
    "bw_price": nav,
    "trades": trades,
    "diagnostics": summary.get("diagnostics"),
  }
  rep = Report.from_dict("PORTFOLIO", payload)
  rep.pool_size = int(summary.get("pool_size") or metrics.get("pool_size") or 0)
  rep.traded_objs_count = int(summary.get("traded_objs_count") or metrics.get("traded_objs_count") or 0)

  init_cash = float(metrics.get("initial_cash") or spec.get("cash") or 10_000_000.0)
  stub_account = SimpleNamespace(initial_cash=init_cash, records=rebal_records)
  warmup = int(spec.get("warmup_bars") or 0)
  stub_dp = SimpleNamespace(warmup_bars=warmup) if warmup > 0 else None
  return ([rep], stub_account, stub_dp)


def _reconstruct_timing_reports(
  result_dir: Path,
  manifest: dict[str, Any],
) -> tuple[list[Report], str | None]:
  summary = manifest.get("summary") or {}
  tc_meta = (manifest.get("curves") or {}).get("timing_curves") or {}
  objs = [str(o) for o in (tc_meta.get("objs") or summary.get("objs") or [])]
  bench_obj = str(tc_meta.get("benchmark_obj") or summary.get("benchmark_obj") or "")
  tc_enc = tc_meta.get("encoding") if isinstance(tc_meta.get("encoding"), dict) else None
  diag = summary.get("diagnostics")

  tables = manifest.get("tables") or {}
  metrics_by_obj: dict[str, dict[str, Any]] = {}
  if "metrics" in tables:
    m_file = result_dir / str(tables["metrics"]["file"])
    if m_file.is_file():
      for row in pl.read_parquet(m_file).to_dicts():
        metrics_by_obj[str(row.get("obj", ""))] = row

  summary_file = tc_meta.get("summary_file")
  if len(objs) > 50 and summary_file and (result_dir / str(summary_file)).is_file():
    sum_enc = (
      {
        "kind": tc_enc.get("kind"),
        "scale": tc_enc.get("scale", 10_000),
        "delta_columns": tc_enc.get("summary_delta_columns", tc_enc.get("delta_columns", [])),
        "fixed_columns": [],
      }
      if tc_enc
      else None
    )
    df_sum = _decode_curve_lf(
      pl.scan_parquet(result_dir / str(summary_file)).sort("bar_idx"), sum_enc
    ).collect()
    dates = [str(x) for x in df_sum["date"].to_list()]
    ror = np.asarray(df_sum["ror"].to_list(), dtype=np.float64)
    ror_orig = (
      np.asarray(df_sum["ror_original"].to_list(), dtype=np.float64)
      if "ror_original" in df_sum.columns
      else np.zeros(len(ror), dtype=np.float64)
    )
    bench_ror = (
      np.asarray(df_sum["benchmark_ror"].to_list(), dtype=np.float64)
      if "benchmark_ror" in df_sum.columns
      else np.zeros(len(ror), dtype=np.float64)
    )
    all_rows = list(metrics_by_obj.values())
    avg_metrics: dict[str, Any] = {}
    if all_rows:
      for k in (
        "alpha", "beta", "sharpe", "information_ratio", "ir", "sortino", "treynor",
        "max_drawdown", "calmar", "win_rate", "avg_win", "avg_loss", "profit_factor",
        "fee_rate",
      ):
        vals = [float(r[k]) for r in all_rows if r.get(k) is not None and np.isfinite(float(r[k]))]
        avg_metrics[k] = float(np.mean(vals)) if vals else 0.0
      avg_metrics["trade_count"] = int(sum(int(r.get("trade_count") or 0) for r in all_rows))

    rep = Report.from_dict(
      f"等权聚合({len(objs)}只)",
      {
        **avg_metrics,
        "date": _dates_to_yyyymmdd_int(dates),
        "ror": ror,
        "ror_hold": ror,
        "ror_original": ror_orig,
        "benchmark_ror": bench_ror,
        "benchmark_obj": bench_obj,
        "actions": np.zeros(len(ror), dtype=np.int32),
        "price": 1.0 + ror,
        "fw_price": 1.0 + ror,
        "bw_price": 1.0 + ror,
        "profit": float(ror[-1]) if len(ror) > 0 else float(summary.get("mean_profit") or 0.0),
        "profit_original": float(ror_orig[-1]) if len(ror_orig) > 0 else 0.0,
        "benchmark_profit": float(bench_ror[-1]) if len(bench_ror) > 0 else float(summary.get("benchmark_profit") or 0.0),
        "diagnostics": diag,
      },
    )
    return ([rep], f"多标的独立 · {len(objs)} 只")

  curve_path = result_dir / str(tc_meta.get("file", "curves.parquet"))
  df_all = _decode_curve_lf(
    pl.scan_parquet(curve_path).sort(["obj", "bar_idx"]), tc_enc
  ).collect()
  reports: list[Report] = []
  target_objs = objs or [str(o) for o in df_all["obj"].unique(maintain_order=True).to_list()]
  for obj in target_objs:
    sub = df_all.filter(pl.col("obj") == obj)
    if sub.is_empty():
      continue
    dates = [str(x) for x in sub["date"].to_list()]
    ror = np.asarray(sub["ror"].to_list(), dtype=np.float64)
    ror_orig = (
      np.asarray(sub["ror_original"].to_list(), dtype=np.float64)
      if "ror_original" in sub.columns
      else np.zeros(len(ror), dtype=np.float64)
    )
    bench_ror = (
      np.asarray(sub["benchmark_ror"].to_list(), dtype=np.float64)
      if "benchmark_ror" in sub.columns
      else np.zeros(len(ror), dtype=np.float64)
    )
    actions = (
      np.asarray(sub["actions"].to_list(), dtype=np.int32)
      if "actions" in sub.columns
      else np.zeros(len(ror), dtype=np.int32)
    )
    px = (
      np.asarray(sub["price"].to_list(), dtype=np.float64)
      if "price" in sub.columns
      else (1.0 + ror)
    )
    m_row = dict(metrics_by_obj.get(obj) or {})
    m_row.pop("obj", None)
    rep = Report.from_dict(
      obj,
      {
        **m_row,
        "date": _dates_to_yyyymmdd_int(dates),
        "ror": ror,
        "ror_hold": ror,
        "ror_original": ror_orig,
        "benchmark_ror": bench_ror,
        "benchmark_obj": bench_obj,
        "actions": actions,
        "price": px,
        "fw_price": px,
        "bw_price": px,
        "diagnostics": diag,
      },
    )
    reports.append(rep)

  if not reports:
    raise ValueError("Cannot render timing overview: no valid timing curves found in run artifacts.")
  return (reports, None)


def _render_factor_result_card(
  result_dir: Path,
  manifest: dict[str, Any],
  output_path: Path,
  *,
  author: str,
  title: str,
  share_badge: str | None = None,
) -> None:
  _configure_fonts()
  plt.rcParams["pdf.fonttype"] = 42

  summary = manifest.get("summary") or {}
  factors_meta = list(summary.get("factors") or [])
  primary_period = int(summary.get("primary_period") or 5)
  composite_name = summary.get("composite_name")
  target_meta = (
    next((f for f in factors_meta if f.get("name") == composite_name), None)
    if composite_name
    else None
  ) or (factors_meta[0] if factors_meta else {})
  factor_name = str(target_meta.get("name") or (summary.get("factor_names") or ["Factor"])[0])
  eff_author = str(target_meta.get("author") or author or "AI Agent")

  tables = manifest.get("tables") or {}
  ic_rows: list[dict[str, Any]] = []
  if "ic_summary" in tables and (result_dir / str(tables["ic_summary"]["file"])).is_file():
    ic_rows = pl.read_parquet(result_dir / str(tables["ic_summary"]["file"])).filter(
      pl.col("factor") == factor_name
    ).to_dicts()

  q_rows: list[dict[str, Any]] = []
  if "quantiles" in tables and (result_dir / str(tables["quantiles"]["file"])).is_file():
    q_rows = pl.read_parquet(result_dir / str(tables["quantiles"]["file"])).filter(
      (pl.col("factor") == factor_name) & (pl.col("period") == primary_period)
    ).to_dicts()

  f_meta = (manifest.get("curves") or {}).get("factor_daily") or {}
  f_enc = f_meta.get("encoding") if isinstance(f_meta.get("encoding"), dict) else None
  daily_path = result_dir / str(f_meta.get("file", "daily_series.parquet"))
  df_daily = _decode_curve_lf(
    pl.scan_parquet(daily_path)
    .filter((pl.col("factor") == factor_name) & (pl.col("period") == primary_period))
    .sort("bar_idx"),
    f_enc,
  ).collect()

  dates_str = [str(x)[:10] for x in df_daily["date"].to_list()] if not df_daily.is_empty() else []
  dt_list: list[datetime.datetime] = []
  for idx, s in enumerate(dates_str):
    try:
      dt_list.append(datetime.datetime.fromisoformat(s))
    except ValueError:
      dt_list.append(datetime.datetime(2020, 1, 1) + datetime.timedelta(days=idx))
  x_dates = np.asarray(mdates.date2num(dt_list), dtype=np.float64) if dt_list else np.zeros(0, dtype=np.float64)

  prim_ic = next((r for r in ic_rows if int(r.get("period", -1)) == primary_period), ic_rows[0] if ic_rows else {})
  bucket_rows = [r for r in q_rows if r.get("kind") == "bucket"]
  spread_ls = next((r for r in q_rows if r.get("kind") == "spread" and "空" in str(r.get("label", ""))), {})
  spread_ex = next((r for r in q_rows if r.get("kind") == "spread" and "超" in str(r.get("label", ""))), {})
  mono = float((target_meta.get("monotonicities") or {}).get(str(primary_period), 0.0))

  fig = plt.figure(figsize=(11.5, 8.2), dpi=180, facecolor=PALETTE["bg"])
  gs = fig.add_gridspec(
    3,
    2,
    height_ratios=[0.95, 2.2, 2.2],
    hspace=0.38,
    wspace=0.20,
    left=0.06,
    right=0.97,
    top=0.955,
    bottom=0.075,
  )

  # Header Banner
  ax_hdr = fig.add_subplot(gs[0, :])
  ax_hdr.set_facecolor(PALETTE["card"])
  ax_hdr.set_xticks([])
  ax_hdr.set_yticks([])
  for spine in ax_hdr.spines.values():
    spine.set_color(PALETTE["border"])
    spine.set_linewidth(1.0)

  head_title = title or f"因子评估报告：{factor_name}"
  ax_hdr.text(0.015, 0.74, head_title, fontsize=13.5, fontweight="bold", color=PALETTE["text_primary"], transform=ax_hdr.transAxes, va="center")
  start_d = str(target_meta.get("start_date") or (dates_str[0] if dates_str else "-"))
  end_d = str(target_meta.get("end_date") or (dates_str[-1] if dates_str else "-"))
  n_bars = int(target_meta.get("bars") or len(dates_str))
  n_objs = int(target_meta.get("n_objs") or 0)
  n_q = int(target_meta.get("quantiles") or len(bucket_rows) or 5)
  ax_hdr.text(
    0.015,
    0.34,
    f"因子：{factor_name} ｜ 区间：{start_d} ~ {end_d}（{n_bars}日 · {n_objs}股）｜ 主周期：{primary_period}日 ｜ 分组：{n_q}组",
    fontsize=8.6,
    color=PALETTE["text_secondary"],
    transform=ax_hdr.transAxes,
    va="center",
  )

  rank_ic_mean = float(prim_ic.get("rank_ic_mean") or 0.0)
  rank_icir = float(prim_ic.get("rank_icir") or 0.0)
  ex_ann = float(spread_ex.get("ann_return") or 0.0)
  ls_sharpe = float(spread_ls.get("sharpe") or 0.0)
  kpis = [
    ("RankIC 均值", f"{rank_ic_mean:+.4f}", PALETTE["up"] if rank_ic_mean >= 0 else PALETTE["down"]),
    ("RankICIR", f"{rank_icir:+.3f}", PALETTE["strategy"]),
    ("多头年化超额", f"{ex_ann * 100:+.1f}%", PALETTE["up"] if ex_ann >= 0 else PALETTE["down"]),
    ("多空夏普", f"{ls_sharpe:+.2f}", PALETTE["text_primary"]),
    ("分层单调性", f"{mono:+.2f}", PALETTE["strategy"]),
  ]
  ax_hdr.plot([0.575, 0.575], [0.14, 0.86], color=PALETTE["border"], linewidth=1.0, transform=ax_hdr.transAxes)
  x0 = 0.585
  step_x = (0.985 - x0) / len(kpis)
  for idx, (kl, kv, kc) in enumerate(kpis):
    xc = x0 + idx * step_x + step_x * 0.5
    ax_hdr.text(xc, 0.68, kv, fontsize=11.0, fontweight="bold", color=kc, transform=ax_hdr.transAxes, ha="center", va="center")
    ax_hdr.text(xc, 0.27, kl, fontsize=7.8, color=PALETTE["text_muted"], transform=ax_hdr.transAxes, ha="center", va="center")

  def _style(ax: Any, panel_title: str) -> None:
    ax.set_facecolor(PALETTE["card"])
    ax.set_title(panel_title, loc="left", fontsize=10.5, fontweight="bold", color=PALETTE["text_primary"], pad=7)
    ax.grid(True, color=PALETTE["grid"], linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["border"])
    ax.spines["bottom"].set_color(PALETTE["border"])
    ax.tick_params(colors=PALETTE["text_muted"], labelsize=8.2)

  # Panel 1: Quantile NAV
  ax1 = fig.add_subplot(gs[1, 0])
  _style(ax1, f"分层累计净值曲线（{primary_period}日）")
  q_cols = [c for c in df_daily.columns if c.startswith("Q") and c.endswith("_nav")]
  cmap = plt.get_cmap("coolwarm")
  if len(x_dates) > 0:
    for i, qc in enumerate(q_cols):
      q_label = qc[:-4]
      vals = np.asarray(df_daily[qc].to_list(), dtype=np.float64)
      lw = 2.0 if i in (0, len(q_cols) - 1) else 1.2
      ax1.plot(x_dates, vals, label=q_label, color=cmap(i / max(1, len(q_cols) - 1)), linewidth=lw)
    if "market_nav" in df_daily.columns:
      ax1.plot(x_dates, np.asarray(df_daily["market_nav"].to_list(), dtype=np.float64), label="市场等权", color=PALETTE["benchmark"], linewidth=1.3, linestyle="--")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["border"], ncol=2)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

  # Panel 2: Long-Excess & Long-Short NAV
  ax2 = fig.add_subplot(gs[1, 1])
  _style(ax2, f"多头超额与多空组合净值（{primary_period}日）")
  if len(x_dates) > 0:
    if "long_excess_nav" in df_daily.columns:
      ax2.plot(x_dates, np.asarray(df_daily["long_excess_nav"].to_list(), dtype=np.float64), label="多头超额", color=PALETTE["up"], linewidth=1.9)
    if "long_short_nav" in df_daily.columns:
      ax2.plot(x_dates, np.asarray(df_daily["long_short_nav"].to_list(), dtype=np.float64), label="多空组合", color=PALETTE["strategy"], linewidth=1.7)
    ax2.axhline(1.0, color=PALETTE["border"], linewidth=1.0, linestyle="--")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["border"])
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

  # Panel 3: Cum RankIC & Rolling RankIC
  ax3 = fig.add_subplot(gs[2, 0])
  _style(ax3, f"RankIC 累计与滚动趋势（{primary_period}日）")
  if len(x_dates) > 0 and "cum_rank_ic" in df_daily.columns:
    cum_ric = np.asarray(df_daily["cum_rank_ic"].to_list(), dtype=np.float64)
    ax3.plot(x_dates, cum_ric, color=PALETTE["strategy"], linewidth=1.9, label="累计 RankIC")
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    if "rank_ic" in df_daily.columns:
      ric_raw = np.asarray([float(v) if v is not None else np.nan for v in df_daily["rank_ic"].to_list()], dtype=np.float64)
      win = min(60, max(5, len(ric_raw) // 5))
      roll = np.full(len(ric_raw), np.nan, dtype=np.float64)
      for idx_r in range(win - 1, len(ric_raw)):
        seg = ric_raw[idx_r - win + 1 : idx_r + 1]
        fin = seg[np.isfinite(seg)]
        if len(fin) > 0:
          roll[idx_r] = float(np.mean(fin))
      ax3_r = ax3.twinx()
      ax3_r.plot(x_dates, roll, color=PALETTE["rebal"], linewidth=1.2, alpha=0.9, label=f"{win}日滚动")
      ax3_r.axhline(0.0, color=PALETTE["border"], linewidth=0.8, linestyle="--")
      ax3_r.spines["top"].set_visible(False)
      ax3_r.tick_params(colors=PALETTE["text_muted"], labelsize=8.0)

  # Panel 4: Quantile Ann Return Bar + Horizon Strip
  ax4 = fig.add_subplot(gs[2, 1])
  _style(ax4, f"各分位组年化收益（{primary_period}日）与多周期 IC")
  if bucket_rows:
    q_labels = [str(r.get("label", "")) for r in bucket_rows]
    q_ann = [float(r.get("ann_return") or 0.0) * 100.0 for r in bucket_rows]
    colors = [PALETTE["up"] if v >= 0 else PALETTE["down"] for v in q_ann]
    xp = np.arange(len(q_labels))
    bars = ax4.bar(xp, q_ann, color=colors, alpha=0.85, width=0.56, edgecolor=PALETTE["border"])
    ax4.axhline(0.0, color=PALETTE["text_muted"], linewidth=0.8)
    ax4.set_xticks(xp)
    ax4.set_xticklabels(q_labels)
    ax4.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    y_max = max(0.0, max(q_ann))
    y_min = min(0.0, min(q_ann))
    y_span = max(2.0, y_max - y_min)
    ax4.set_ylim(y_min - 0.14 * y_span if y_min < 0 else 0.0, y_max + 0.34 * y_span)
    for rect, val in zip(bars, q_ann):
      ax4.text(
        rect.get_x() + rect.get_width() * 0.5,
        val + (0.03 * y_span if val >= 0 else -0.03 * y_span),
        f"{val:+.1f}%",
        ha="center",
        va="bottom" if val >= 0 else "top",
        fontsize=8.0,
        color=PALETTE["text_primary"],
      )
  if ic_rows:
    items = [
      f"{int(r['period'])}日: {float(r.get('rank_ic_mean') or 0.0):+.4f} (IR {float(r.get('rank_icir') or 0.0):+.2f})"
      for r in sorted(ic_rows, key=lambda x: int(x.get("period", 0)))
    ]
    ax4.text(
      0.5,
      0.955,
      "多周期 RankIC： " + " ｜ ".join(items),
      transform=ax4.transAxes,
      fontsize=7.5,
      va="top",
      ha="center",
      color=PALETTE["text_secondary"],
      bbox=dict(boxstyle="round,pad=0.30", facecolor=PALETTE["accent_blue_bg"], edgecolor=PALETTE["border"], alpha=0.95),
    )

  if share_badge:
    fig.text(
      0.03,
      0.015,
      f" {share_badge} ",
      fontsize=8.0,
      fontweight="bold",
      color=PALETTE["strategy"],
      ha="left",
      va="bottom",
      bbox=dict(boxstyle="round,pad=0.26", facecolor=PALETTE["accent_blue_bg"], edgecolor="none"),
    )
  fig.text(
    0.97,
    0.015,
    f"本策略由 {eff_author} 基于 MSD 构建",
    fontsize=8.8,
    fontweight="bold",
    color=PALETTE["strategy"],
    ha="right",
    va="bottom",
  )

  fmt = "pdf" if output_path.suffix.lower() == ".pdf" else "png"
  fig.savefig(str(output_path), format=fmt, dpi=180, facecolor=PALETTE["bg"])
  plt.close(fig)


def _render_select_result_card(
  result_dir: Path,
  manifest: dict[str, Any],
  output_path: Path,
  *,
  author: str,
  title: str,
  share_badge: str | None = None,
) -> None:
  _configure_fonts()
  plt.rcParams["pdf.fonttype"] = 42

  summary = manifest.get("summary") or {}
  tables = manifest.get("tables") or {}
  sel_info = tables.get("select_factors") or {}
  pq_path = result_dir / str(sel_info.get("file", "select_factors.parquet"))
  df = pl.read_parquet(pq_path) if pq_path.is_file() else pl.DataFrame({"obj": []})

  select_date = str(summary.get("select_date") or "-")
  selected_cnt = int(summary.get("selected_count") or df.height)
  strat_label = title or str(summary.get("strategy_name") or manifest.get("strategy_name") or "选股结果")
  eff_author = author or "AI Agent"

  fig = plt.figure(figsize=(6.4, 9.6), dpi=200, facecolor=PALETTE["bg"])

  # Header Banner
  _draw_card(fig, (0.035, 0.860, 0.930, 0.110), rounding=0.014, zorder=0)
  fig.text(0.058, 0.952, strat_label[:28], fontsize=15.5, fontweight="bold", color=PALETTE["text_primary"], va="top")
  pills = [
    ("选股结果", PALETTE["accent_blue_bg"], PALETTE["strategy"]),
    (f"日期 {select_date}", PALETTE["badge_bg"], PALETTE["text_secondary"]),
    (f"入选 {selected_cnt} 只", PALETTE["up_bg"], PALETTE["up"]),
  ]
  px = 0.058
  for label, bg_c, fg_c in pills:
    fig.text(
      px,
      0.892,
      f" {label} ",
      fontsize=8.8,
      fontweight="medium",
      color=fg_c,
      va="center",
      bbox=dict(boxstyle="round,pad=0.25", facecolor=bg_c, edgecolor="none"),
    )
    ascii_cnt = sum(1 for ch in label if ord(ch) < 128)
    cjk_cnt = len(label) - ascii_cnt
    px += 0.035 + ascii_cnt * 0.0115 + cjk_cnt * 0.021

  # 3 KPI Cards
  cols = [c for c in df.columns if c != "obj"]
  top_preview = ", ".join(str(x) for x in df["obj"].head(3).to_list()) if "obj" in df.columns and df.height > 0 else "-"
  kpis = [
    ("入选标的数", f"{selected_cnt} 只", "通过全部筛选步骤", PALETTE["strategy"]),
    ("选股基准日", select_date, "无前视截面快照", PALETTE["text_primary"]),
    ("因子列数", f"{len(cols)} 列", f"前排: {top_preview[:18]}", PALETTE["text_primary"]),
  ]
  gap_x = 0.018
  card_w = (0.930 - 2 * gap_x) / 3.0
  card_h = 0.095
  for i, (kt, kv, ks, kc) in enumerate(kpis):
    cx = 0.035 + i * (card_w + gap_x)
    cy = 0.745
    _draw_card(fig, (cx, cy, card_w, card_h), rounding=0.012, zorder=0)
    fig.text(cx + 0.016, cy + card_h - 0.012, kt, fontsize=9.2, fontweight="medium", color=PALETTE["text_secondary"], va="top")
    fig.text(cx + 0.016, cy + card_h * 0.48, kv, fontsize=13.0 if len(kv) <= 10 else 10.5, fontweight="bold", color=kc, va="center")
    fig.text(cx + 0.016, cy + 0.012, ks, fontsize=7.8, color=PALETTE["text_muted"], va="bottom")

  # Table Preview Card
  _draw_card(fig, (0.035, 0.065, 0.930, 0.660), rounding=0.014, zorder=0)
  fig.text(0.058, 0.708, f"入选标的与因子明细（展示前 {min(24, df.height)} / 共 {selected_cnt} 只）", fontsize=10.5, fontweight="bold", color=PALETTE["text_primary"], va="top")

  shown_cols = (["obj"] + cols)[:5] if "obj" in df.columns else df.columns[:5]
  if df.is_empty() or not shown_cols:
    fig.text(0.058, 0.500, "当前选股条件下无入选标的。", fontsize=9.5, color=PALETTE["text_muted"])
  else:
    col_xs = [0.058 + idx * (0.86 / max(1, len(shown_cols))) for idx in range(len(shown_cols))]
    for xc, col_name in zip(col_xs, shown_cols):
      fig.text(xc, 0.672, str(col_name)[:14], fontsize=8.4, fontweight="bold", color=PALETTE["text_muted"], va="top")

    row_y = 0.642
    row_step = 0.0235
    for row in df.head(24).to_dicts():
      for xc, col_name in zip(col_xs, shown_cols):
        raw_v = row.get(col_name)
        if isinstance(raw_v, float):
          txt = f"{raw_v:.4g}"
        elif raw_v is None:
          txt = "-"
        else:
          txt = str(raw_v)[:14]
        fig.text(xc, row_y, txt, fontsize=8.1, color=PALETTE["text_primary"], va="top")
      row_y -= row_step

  if share_badge:
    fig.text(
      0.035,
      0.015,
      f" {share_badge} ",
      fontsize=8.0,
      fontweight="bold",
      color=PALETTE["strategy"],
      ha="left",
      va="bottom",
      bbox=dict(boxstyle="round,pad=0.26", facecolor=PALETTE["accent_blue_bg"], edgecolor="none"),
    )
  fig.text(
    0.965,
    0.015,
    f"本策略由 {eff_author} 基于 MSD 构建",
    fontsize=8.8,
    fontweight="bold",
    color=PALETTE["strategy"],
    ha="right",
    va="bottom",
  )

  fmt = "pdf" if output_path.suffix.lower() == ".pdf" else "png"
  fig.savefig(str(output_path), format=fmt, dpi=200, facecolor=PALETTE["bg"])
  plt.close(fig)


def _render_overview_artifact(
  result_dir: Path,
  run_rec: dict[str, Any],
  strategy_rec: dict[str, Any] | None,
  output_path: Path,
  *,
  share_badge: str | None = None,
) -> None:
  manifest = read_manifest(result_dir)
  spec = _load_run_spec(result_dir, run_rec)
  mode = str(manifest.get("mode") or run_rec.get("mode") or "timing")
  strat_path = spec.get("strategy_path") or (strategy_rec.get("path") if strategy_rec else None)
  src_title, src_doc, src_author = _extract_source_meta(strat_path)
  strat_name = (
    (strategy_rec.get("name") if strategy_rec else None)
    or src_title
    or str(manifest.get("strategy_name") or "量化策略")
  )
  author = src_author or "AI Agent"

  output_path.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp_name = tempfile.mkstemp(
    prefix=".mbt_srv_render_",
    suffix=output_path.suffix or ".png",
    dir=str(output_path.parent),
  )
  os.close(fd)
  tmp_path = Path(tmp_name)

  try:
    with _RENDER_LOCK:
      if mode == "portfolio":
        reports, stub_account, stub_dp = _reconstruct_portfolio_report(result_dir, manifest, spec)
        stub_strategy = SimpleNamespace(M_AUTHOR=author)
        rp = _build_run_params_from_spec(spec, mode)
        stub_req = SimpleNamespace(
          objs=rp.objs if rp else [],
          benchmark=spec.get("benchmark"),
          cash=stub_account.initial_cash,
        )
        render_strategy_overview(
          reports,
          str(tmp_path),
          strategy=stub_strategy,
          account=stub_account,
          dp=stub_dp,
          req=stub_req,
          is_portfolio=True,
          title=strat_name,
          brief=src_doc or None,
          share_badge=share_badge,
        )
      elif mode == "timing":
        reports, universe_ovr = _reconstruct_timing_reports(result_dir, manifest)
        stub_strategy = SimpleNamespace(M_AUTHOR=author)
        rp = _build_run_params_from_spec(spec, mode)
        stub_req = SimpleNamespace(
          objs=rp.objs if rp else [],
          benchmark=spec.get("benchmark"),
          cash=spec.get("cash") or 10000.0,
        )
        render_strategy_overview(
          reports,
          str(tmp_path),
          strategy=stub_strategy,
          req=stub_req,
          is_portfolio=False,
          title=strat_name,
          brief=src_doc or None,
          universe=universe_ovr,
          share_badge=share_badge,
        )
      elif mode == "factor":
        _render_factor_result_card(
          result_dir,
          manifest,
          tmp_path,
          author=author,
          title=strat_name,
          share_badge=share_badge,
        )
      elif mode == "select":
        _render_select_result_card(
          result_dir,
          manifest,
          tmp_path,
          author=author,
          title=strat_name,
          share_badge=share_badge,
        )
      else:
        raise ValueError(f"Unsupported run mode '{mode}' for overview rendering.")

    os.replace(tmp_path, output_path)
  except Exception:
    if tmp_path.exists():
      tmp_path.unlink()
    raise


def ensure_run_overview_image(
  run_rec: dict[str, Any],
  strategy_rec: dict[str, Any] | None = None,
) -> tuple[Path, str]:
  """Return cached or freshly rendered ``overview.png`` for a completed run."""
  if run_rec.get("status") != "completed":
    raise RunNotReadyError(
      f"Run '{run_rec.get('id')}' is '{run_rec.get('status')}', not completed."
    )
  result_dir = Path(str(run_rec["result_dir"]))
  png_path = result_dir / "overview.png"
  if not png_path.is_file():
    _render_overview_artifact(result_dir, run_rec, strategy_rec, png_path, share_badge=None)

  base_name = (strategy_rec.get("name") if strategy_rec else None) or str(run_rec.get("id") or "strategy")
  safe_base = re.sub(r'[\\/:*?"<>|]+', "_", base_name).strip() or "strategy"
  return png_path, f"{safe_base}_overview.png"


def ensure_run_share_pdf(
  run_rec: dict[str, Any],
  strategy_rec: dict[str, Any] | None = None,
) -> tuple[Path, str]:
  """Return cached or freshly rendered Hybrid Strategy PDF for a completed run."""
  if run_rec.get("status") != "completed":
    raise RunNotReadyError(
      f"Run '{run_rec.get('id')}' is '{run_rec.get('status')}', not completed."
    )
  result_dir = Path(str(run_rec["result_dir"]))
  spec = _load_run_spec(result_dir, run_rec)
  strategy_path = spec.get("strategy_path") or (strategy_rec.get("path") if strategy_rec else None)
  if not strategy_path:
    raise FileNotFoundError("Strategy source path is unavailable for this run.")

  src_path = Path(str(strategy_path))
  if not src_path.is_file():
    raise FileNotFoundError(f"Strategy file not found on disk: '{src_path}'")
  if src_path.suffix.lower() != ".py":
    raise ValueError(
      f"Strategy share PDF with embedded source requires a '.py' strategy file, got '{src_path.name}'."
    )

  share_pdf_path = result_dir / "share.pdf"
  src_mtime_ns = src_path.stat().st_mtime_ns
  if share_pdf_path.is_file() and share_pdf_path.stat().st_mtime_ns >= src_mtime_ns:
    return share_pdf_path, f"{src_path.stem}_share.pdf"

  filename = validate_safe_filename(src_path.name)
  source_bytes = src_path.read_bytes()
  source_text = source_bytes.decode("utf-8")
  sha256 = hashlib.sha256(source_bytes).hexdigest()

  manifest_data = read_manifest(result_dir)
  mode = str(manifest_data.get("mode") or run_rec.get("mode") or "timing")
  title, docstring, author = _extract_source_meta(str(src_path))
  strat_name = (
    (strategy_rec.get("name") if strategy_rec else None)
    or title
    or str(manifest_data.get("strategy_name") or src_path.stem)
  )
  classes = [str(manifest_data["strategy_name"])] if manifest_data.get("strategy_name") else []

  share_manifest = ShareManifest(
    filename=filename,
    sha256=sha256,
    size_bytes=len(source_bytes),
    line_count=len(source_text.splitlines()),
    title=strat_name,
    docstring=docstring,
    author=author or "AI Agent",
    mode=mode,
    classes=classes,
    created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    mbt_version=get_mbt_version(),
    run_params=_build_run_params_from_spec(spec, mode),
  )

  badge = f"MBT Strategy PDF · 内嵌可复现源码 · SHA256:{sha256[:8]}"
  with tempfile.TemporaryDirectory(prefix="mbt_srv_share_pdf_") as tmp_dir:
    tmp_pdf = Path(tmp_dir) / "overview.pdf"
    _render_overview_artifact(
      result_dir,
      run_rec,
      strategy_rec,
      tmp_pdf,
      share_badge=badge,
    )
    embed_strategy_into_pdf(tmp_pdf, share_pdf_path, source_bytes, share_manifest)

  return share_pdf_path, f"{src_path.stem}_share.pdf"
