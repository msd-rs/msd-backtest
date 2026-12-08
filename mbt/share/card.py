# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Standalone vector PDF strategy card renderer and pure-AST source inspector."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from mbt.run.overview import PALETTE, _configure_fonts, _draw_card, _extract_short_title
from mbt.shared.inspect_strategy import _extract_ast_author, _inspect_via_ast

_MODE_LABELS = {
  "portfolio": "组合策略",
  "timing": "择时策略",
  "select": "选股器",
  "factor": "因子定义",
  "script": "策略脚本",
}


def _clean_docstring_block(doc: str, max_chars: int = 360) -> str:
  if not doc:
    return ""
  lines = [ln.strip() for ln in doc.strip().splitlines()]
  cleaned = " ".join(ln for ln in lines if ln).strip()
  if len(cleaned) > max_chars:
    cleaned = cleaned[: max_chars - 1].rstrip() + "…"
  return cleaned


def _char_visual_width(ch: str) -> int:
  return 2 if ord(ch) > 127 else 1


def _wrap_visual_text(text: str, max_units: int = 64, max_lines: int = 4) -> str:
  """Wrap mixed CJK/ASCII text by visual width units."""
  if not text:
    return ""
  lines: list[str] = []
  for para in text.splitlines():
    para = para.strip()
    if not para:
      continue
    cur: list[str] = []
    cur_units = 0
    for ch in para:
      w = _char_visual_width(ch)
      if cur_units + w > max_units and cur:
        lines.append("".join(cur).rstrip())
        cur = [ch]
        cur_units = w
      else:
        cur.append(ch)
        cur_units += w
    if cur:
      lines.append("".join(cur).rstrip())

  if len(lines) > max_lines:
    kept = lines[:max_lines]
    last = kept[-1]
    if len(last) > 2:
      kept[-1] = last[:-1].rstrip() + "…"
    else:
      kept[-1] = last + "…"
    return "\n".join(kept)
  return "\n".join(lines)


def inspect_source_ast_only(source: str, filename: str) -> dict[str, Any]:
  """Inspect Python strategy source via pure AST without importing or executing it."""
  tree = ast.parse(source, filename=filename)
  meta = _inspect_via_ast(filename, source)

  if meta is not None:
    classes = [
      name
      for name in (meta.strategy_name, meta.selector_name, meta.factor_name)
      if name
    ]
    params = [
      (p.name, p.type_label or "-", p.default_str or "(必填)")
      for p in meta.params_for_mode(meta.default_mode)
    ]
    mod_doc = ast.get_docstring(tree) or ""
    full_doc = _clean_docstring_block(mod_doc or meta.docstring)
    title = _extract_short_title(meta.docstring or mod_doc) or (classes[0] if classes else Path(filename).stem)
    return {
      "mode": meta.default_mode,
      "classes": classes,
      "params": params,
      "docstring": full_doc,
      "title": title,
      "author": meta.author or "AI Agent",
    }

  mod_doc = ast.get_docstring(tree) or ""
  classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
  author = _extract_ast_author(tree) or "AI Agent"
  full_doc = _clean_docstring_block(mod_doc)
  title = _extract_short_title(mod_doc) or (classes[0] if classes else Path(filename).stem)
  return {
    "mode": "script",
    "classes": classes,
    "params": [],
    "docstring": full_doc,
    "title": title,
    "author": author,
  }


def render_standalone_card(
  output_pdf: str | Path,
  *,
  title: str,
  docstring: str,
  author: str,
  filename: str,
  mode: str,
  classes: list[str],
  params: list[tuple[str, str, str]],
  line_count: int,
  size_bytes: int,
  sha256: str,
  note: str = "",
  reproduce_cmd: str = "",
) -> str:
  """Render a single-page vector PDF strategy card and save it to ``output_pdf``."""
  _configure_fonts()
  plt.rcParams["pdf.fonttype"] = 42

  out_str = str(output_pdf)
  fig = plt.figure(figsize=(6.4, 9.6), dpi=200, facecolor=PALETTE["bg"])

  # 1. Header Banner Card
  _draw_card(fig, (0.035, 0.855, 0.930, 0.115), rounding=0.014, zorder=0)
  fig.text(
    0.058,
    0.950,
    _wrap_visual_text(title or Path(filename).stem, max_units=36, max_lines=1),
    fontsize=16.0,
    fontweight="bold",
    color=PALETTE["text_primary"],
    va="top",
  )

  mode_label = _MODE_LABELS.get(mode, mode or "策略")
  pills = [
    (mode_label, PALETTE["accent_blue_bg"], PALETTE["strategy"]),
    (filename, PALETTE["badge_bg"], PALETTE["text_secondary"]),
    (f"作者 {author or 'AI Agent'}", PALETTE["badge_bg"], PALETTE["text_secondary"]),
  ]
  px = 0.058
  for label, bg_c, fg_c in pills:
    fig.text(
      px,
      0.888,
      f" {label} ",
      fontsize=8.6,
      fontweight="medium",
      color=fg_c,
      va="center",
      bbox=dict(boxstyle="round,pad=0.25", facecolor=bg_c, edgecolor="none"),
    )
    ascii_cnt = sum(1 for ch in label if ord(ch) < 128)
    cjk_cnt = len(label) - ascii_cnt
    px += 0.034 + ascii_cnt * 0.011 + cjk_cnt * 0.0205

  # 2. Brief / Notes Card
  _draw_card(fig, (0.035, 0.675, 0.930, 0.162), rounding=0.014, zorder=0)
  fig.text(
    0.058,
    0.820,
    "策略简介与说明",
    fontsize=10.5,
    fontweight="bold",
    color=PALETTE["text_primary"],
    va="top",
  )
  body_parts: list[str] = []
  if docstring:
    body_parts.append(docstring)
  else:
    body_parts.append("基于 msd-backtest 量化框架编写的 Python 策略模块。")
  if note:
    body_parts.append(f"备注: {note}")
  wrapped_body = _wrap_visual_text("\n".join(body_parts), max_units=66, max_lines=5)
  fig.text(
    0.058,
    0.790,
    wrapped_body,
    fontsize=8.8,
    color=PALETTE["text_secondary"],
    va="top",
    linespacing=1.45,
  )

  # 3. 3-Column Metric Cards
  class_val = " / ".join(classes[:2]) if classes else Path(filename).stem
  if len(classes) > 2:
    class_val += f" +{len(classes) - 2}"
  size_sub = f"{size_bytes / 1024:.1f} KB · UTF-8" if size_bytes >= 1024 else f"{size_bytes} B · UTF-8"
  cards = [
    ("核心组件", _wrap_visual_text(class_val, max_units=18, max_lines=1), f"模式: {mode_label}", PALETTE["strategy"]),
    ("源码规模", f"{line_count} 行", size_sub, PALETTE["text_primary"]),
    ("完整性指纹", f"SHA256:{sha256[:8]}", "100% 字节无损内嵌", PALETTE["down"]),
  ]
  gap_x = 0.018
  card_w = (0.930 - 2 * gap_x) / 3.0
  card_h = 0.095
  for i, (c_title, c_val, c_sub, c_col) in enumerate(cards):
    cx = 0.035 + i * (card_w + gap_x)
    cy = 0.562
    _draw_card(fig, (cx, cy, card_w, card_h), rounding=0.012, zorder=0)
    fig.text(cx + 0.016, cy + card_h - 0.012, c_title, fontsize=9.2, fontweight="medium", color=PALETTE["text_secondary"], va="top")
    val_fs = 10.6 if i == 0 and len(c_val) > 12 else (11.5 if i == 2 else 13.5)
    fig.text(cx + 0.016, cy + card_h * 0.48, c_val, fontsize=val_fs, fontweight="bold", color=c_col, va="center")
    fig.text(cx + 0.016, cy + 0.012, c_sub, fontsize=8.0, color=PALETTE["text_muted"], va="bottom")

  # 4. Parameters Card
  _draw_card(fig, (0.035, 0.235, 0.930, 0.308), rounding=0.014, zorder=0)
  fig.text(
    0.058,
    0.525,
    "可调参数 (-a key=value)",
    fontsize=10.5,
    fontweight="bold",
    color=PALETTE["text_primary"],
    va="top",
  )

  if params:
    shown_params = params[:10]
    fig.text(0.058, 0.492, "参数名", fontsize=8.4, fontweight="bold", color=PALETTE["text_muted"], va="top")
    fig.text(0.420, 0.492, "类型", fontsize=8.4, fontweight="bold", color=PALETTE["text_muted"], va="top")
    fig.text(0.640, 0.492, "默认值", fontsize=8.4, fontweight="bold", color=PALETTE["text_muted"], va="top")

    row_y = 0.464
    row_step = 0.022
    for pname, ptype, pdefault in shown_params:
      fig.text(0.058, row_y, _wrap_visual_text(pname, max_units=24, max_lines=1), fontsize=8.5, color=PALETTE["text_primary"], va="top")
      fig.text(0.420, row_y, _wrap_visual_text(ptype, max_units=14, max_lines=1), fontsize=8.3, color=PALETTE["text_muted"], va="top")
      fig.text(0.640, row_y, _wrap_visual_text(pdefault, max_units=20, max_lines=1), fontsize=8.5, color=PALETTE["strategy"], va="top")
      row_y -= row_step

    if len(params) > 10:
      fig.text(
        0.058,
        0.248,
        f"... 另有 {len(params) - 10} 个参数（完整定义已随源码内嵌）",
        fontsize=8.0,
        color=PALETTE["text_muted"],
        va="bottom",
      )
  else:
    fig.text(
      0.058,
      0.390,
      "该策略未声明自定义 __init__ 可调参数，使用默认配置即可运行。",
      fontsize=8.8,
      color=PALETTE["text_muted"],
      va="center",
    )

  # 5. Usage / Unpack Hint Card
  _draw_card(fig, (0.035, 0.068, 0.930, 0.148), rounding=0.014, zorder=0)
  fig.text(
    0.058,
    0.200,
    "一键解包与复现命令",
    fontsize=10.5,
    fontweight="bold",
    color=PALETTE["text_primary"],
    va="top",
  )
  pdf_name = Path(out_str).name
  cmd_text = reproduce_cmd or f"uv run python -m mbt.run.cli {filename} -S"
  hint_block = (
    f"提取源码: uv run python -m mbt.share unpack {pdf_name}\n"
    f"运行命令: {_wrap_visual_text(cmd_text, max_units=56, max_lines=2)}"
  )
  fig.text(
    0.058,
    0.168,
    hint_block,
    fontsize=8.3,
    color=PALETTE["text_secondary"],
    va="top",
    linespacing=1.45,
  )

  # 6. Footer
  fig.text(
    0.035,
    0.020,
    f" MBT Strategy PDF · 内嵌完整可复现源码 · SHA256:{sha256[:8]} ",
    fontsize=8.2,
    fontweight="bold",
    color=PALETTE["strategy"],
    ha="left",
    va="bottom",
    bbox=dict(boxstyle="round,pad=0.28", facecolor=PALETTE["accent_blue_bg"], edgecolor="none"),
  )
  fig.text(
    0.965,
    0.020,
    f"本策略由 {author or 'AI Agent'} 基于 MSD 构建",
    fontsize=8.8,
    fontweight="bold",
    color=PALETTE["strategy"],
    ha="right",
    va="bottom",
  )

  fig.savefig(out_str, format="pdf", facecolor=PALETTE["bg"])
  plt.close(fig)
  return out_str


def render_image_as_pdf(image_path: str | Path, output_pdf: str | Path) -> str:
  """Wrap an existing PNG/JPEG image into a single-page PDF file."""
  out_str = str(output_pdf)
  with Image.open(image_path) as img:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
      rgba = img.convert("RGBA")
      bg = Image.new("RGB", rgba.size, (255, 255, 255))
      bg.paste(rgba, mask=rgba.split()[3])
      rgb = bg
    elif img.mode != "RGB":
      rgb = img.convert("RGB")
    else:
      rgb = img.copy()
    rgb.save(out_str, format="PDF", resolution=200.0)
  return out_str
