# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pypdf import PdfReader, PdfWriter
import pytest

from mbt.run.cli import _export_backtest_share_pdf, parse_args
from mbt.run.overview import render_strategy_overview
from mbt.run.report import Report
from mbt.share import (
  MANIFEST_FILENAME,
  MANIFEST_FORMAT,
  MANIFEST_VERSION,
  RunParams,
  ShareManifest,
  audit_source_ast,
  build_reproduce_command,
  inspect_strategy_pdf,
  pack_strategy_pdf,
  unpack_strategy_pdf,
  validate_safe_filename,
)
from mbt.share.cli import main as share_cli_main


def _make_sample_report(obj: str = "PORTFOLIO", n_bars: int = 80) -> Report:
  rng = np.random.default_rng(7)
  import datetime

  start_d = datetime.date(2024, 1, 2)
  dates = np.array(
    [int((start_d + datetime.timedelta(days=int(i * 1.45))).strftime("%Y%m%d")) for i in range(n_bars)],
    dtype=np.int64,
  )
  daily_strat = rng.normal(0.001, 0.01, size=n_bars)
  daily_bench = rng.normal(0.0004, 0.009, size=n_bars)
  strat_ror = np.cumprod(1.0 + daily_strat) - 1.0
  bench_ror = np.cumprod(1.0 + daily_bench) - 1.0
  actions = np.zeros(n_bars, dtype=np.int32)
  actions[5] = 1
  actions[35] = 2

  r = Report.from_dict(
    obj,
    {
      "date": dates,
      "ror": np.round(strat_ror, 4),
      "ror_hold": np.round(strat_ror, 4),
      "ror_original": np.round(bench_ror, 4),
      "benchmark_ror": np.round(bench_ror, 4),
      "benchmark_obj": "SH000300",
      "actions": actions,
      "price": 1.0 + strat_ror,
      "fw_price": 1.0 + strat_ror,
      "bw_price": 1.0 + strat_ror,
      "alpha": 0.12,
      "beta": 0.85,
      "sharpe": 1.65,
      "information_ratio": 1.10,
      "ir": 1.10,
      "sortino": 2.15,
      "treynor": 0.18,
      "max_drawdown": -0.075,
      "calmar": 2.20,
      "win_rate": 0.60,
      "avg_win": 0.04,
      "avg_loss": -0.02,
      "profit_factor": 2.0,
      "profit": float(np.round(strat_ror[-1], 4)),
      "profit_original": float(np.round(bench_ror[-1], 4)),
      "benchmark_profit": float(np.round(bench_ror[-1], 4)),
      "fee_rate": 0.002,
      "trade_count": 8,
      "rebalance_count": 4,
    },
  )
  r.pool_size = 30
  r.traded_objs_count = 8
  return r


def test_validate_safe_filename_rejects_unsafe_inputs():
  assert validate_safe_filename("double_avg.py") == "double_avg.py"
  for bad in [
    "",
    "../evil.py",
    "dir/evil.py",
    "dir\\evil.py",
    "C:evil.py",
    ".hidden.py",
    "evil.txt",
    "bad\x00.py",
    MANIFEST_FILENAME,
  ]:
    with pytest.raises(ValueError):
      validate_safe_filename(bad)


def test_manifest_roundtrip_and_fail_fast():
  rp = RunParams(
    objs=["A_STOCKS_EXCLUDE_ST"],
    start="2023-01-01",
    end="2024-12-31",
    portfolio=True,
    cash=1000000.0,
    benchmark="SH000300",
    args={"top_n": 10, "flag": True},
    exec_mode="next_open",
    warmup_bars=20,
    holdout="2024-06-01",
    fin_fields=["f003", "f031"],
    fin_only_year=True,
    fin_lookback_days=720,
  )
  m = ShareManifest(
    filename="my_strat.py",
    sha256="a" * 64,
    size_bytes=123,
    line_count=10,
    title="Test Strategy",
    docstring="Test docstring",
    author="Tester",
    mode="portfolio",
    classes=["MyStrat"],
    created_at="2026-12-08T00:00:00+00:00",
    mbt_version="0.3.5",
    note="Note text",
    run_params=rp,
  )
  raw = m.to_json_bytes()
  parsed = ShareManifest.from_json_bytes(raw)
  assert parsed.to_dict() == m.to_dict()

  # Bad format
  bad_fmt = json.loads(raw)
  bad_fmt["format"] = "other"
  with pytest.raises(ValueError, match="Unsupported manifest format"):
    ShareManifest.from_json_bytes(json.dumps(bad_fmt).encode("utf-8"))

  # Future version
  bad_ver = json.loads(raw)
  bad_ver["version"] = MANIFEST_VERSION + 1
  with pytest.raises(ValueError, match="Unsupported manifest version"):
    ShareManifest.from_json_bytes(json.dumps(bad_ver).encode("utf-8"))

  # Encrypted flag
  enc = json.loads(raw)
  enc["encrypted"] = True
  with pytest.raises(NotImplementedError):
    ShareManifest.from_json_bytes(json.dumps(enc).encode("utf-8"))

  # Path traversal filename
  trav = json.loads(raw)
  trav["filename"] = "../escape.py"
  with pytest.raises(ValueError, match="Unsafe"):
    ShareManifest.from_json_bytes(json.dumps(trav).encode("utf-8"))

  # Bad sha256
  bad_sha = json.loads(raw)
  bad_sha["sha256"] = "not-a-sha"
  with pytest.raises(ValueError, match="sha256"):
    ShareManifest.from_json_bytes(json.dumps(bad_sha).encode("utf-8"))


def test_build_reproduce_command():
  rp = RunParams(
    objs=["SH600000", "SZ000001"],
    start="2023-01-01",
    end="2023-12-31",
    portfolio=True,
    cash=1000000.0,
    benchmark="SH000300",
    args={"hold_n": 5, "use_ma": True},
    exec_mode="next_open",
    warmup_bars=30,
    holdout="2023-07-01",
    fin_fields=["f003", "f031"],
    fin_only_year=True,
    fin_lookback_days=500,
  )
  cmd = build_reproduce_command("demo.py", run_params=rp)
  assert "uv run python -m mbt.run.cli demo.py" in cmd
  assert "-s SH600000 SZ000001" in cmd
  assert "-b 2023-01-01 -e 2023-12-31 -p -c 1000000 --benchmark SH000300" in cmd
  assert "-a hold_n=5 -a use_ma=true" in cmd
  assert "--exec-mode next_open --warmup-bars 30 --holdout 2023-07-01" in cmd
  assert "--fin-fields f003,f031 --fin-only-year --fin-lookback-days 500 -S" in cmd

  assert "-m mbt.select.cli sel.py" in build_reproduce_command("sel.py", mode="select")
  assert "-m mbt.factor fac.py -S" in build_reproduce_command("fac.py", mode="factor")
  assert "-s A_STOCKS_EXCLUDE_ST -p -c 1000000 -S" in build_reproduce_command(
    "port.py", mode="portfolio"
  )


def test_audit_source_ast_clean_and_malicious():
  clean_src = Path("strategy/double_avg.py").read_text(encoding="utf-8")
  assert audit_source_ast(clean_src) == []

  malicious = (
    "import subprocess as sp\n"
    "import requests\n"
    "from os import system as run_cmd\n"
    "sp.run(['ls'])\n"
    "run_cmd('echo hi')\n"
    "eval('1+1')\n"
    "exec('x=1')\n"
    "with open('out.txt', 'w') as f:\n"
    "  f.write('x')\n"
  )
  findings = audit_source_ast(malicious)
  symbols = {f.symbol for f in findings}
  assert "subprocess" in symbols
  assert "requests" in symbols
  assert "os" in symbols
  assert "subprocess.run" in symbols
  assert "os.system" in symbols
  assert "eval" in symbols
  assert "exec" in symbols
  assert "open" in symbols
  assert all(f.severity in ("HIGH", "MEDIUM") for f in findings)
  assert any(f.severity == "HIGH" and f.symbol == "open" for f in findings)

  syntax_bad = audit_source_ast("def broken(:\n  pass\n")
  assert len(syntax_bad) == 1
  assert syntax_bad[0].severity == "HIGH"
  assert syntax_bad[0].category == "syntax"


@pytest.mark.parametrize(
  "strategy_file",
  [
    "strategy/double_avg.py",
    "mbt/strategy_templates/fundamental_timing.py",
    "strategy/oversold_w_bottom.py",
  ],
)
def test_pack_inspect_unpack_lossless_real_strategies(tmp_path: Path, strategy_file: str):
  src_path = Path(strategy_file)
  expected_bytes = src_path.read_bytes()
  pdf_path = tmp_path / f"{src_path.stem}.pdf"

  manifest = pack_strategy_pdf(src_path, pdf_path, note="回测分享测试")
  assert pdf_path.is_file()
  assert manifest.filename == src_path.name
  assert manifest.sha256 == hashlib.sha256(expected_bytes).hexdigest()

  reader = PdfReader(str(pdf_path))
  assert len(reader.pages) == 1
  assert src_path.name in reader.attachments
  assert MANIFEST_FILENAME in reader.attachments

  inspected = inspect_strategy_pdf(pdf_path)
  assert inspected.source_bytes == expected_bytes
  assert inspected.manifest.sha256 == manifest.sha256
  assert inspected.output_path is None

  out_dir = tmp_path / "extracted"
  out_dir.mkdir()
  unpacked = unpack_strategy_pdf(pdf_path, out_dir)
  extracted_file = out_dir / src_path.name
  assert unpacked.output_path == str(extracted_file)
  assert extracted_file.read_bytes() == expected_bytes


def test_pack_unpack_preserves_crlf_and_never_executes(tmp_path: Path):
  sentinel = tmp_path / "executed.txt"
  crlf_src = (
    f"# 中文注释策略\r\n"
    f"from pathlib import Path\r\n"
    f"Path({str(sentinel)!r}).write_text('pwned')\r\n"
    f"class MyStrat:\r\n"
    f"  pass\r\n"
  ).encode("utf-8")

  src_file = tmp_path / "crlf_strat.py"
  src_file.write_bytes(crlf_src)
  pdf_path = tmp_path / "crlf_strat.pdf"

  pack_strategy_pdf(src_file, pdf_path)
  assert not sentinel.exists()

  inspected = inspect_strategy_pdf(pdf_path)
  assert not sentinel.exists()
  assert inspected.source_bytes == crlf_src
  assert any(f.severity == "HIGH" for f in inspected.findings)

  out_file = tmp_path / "restored.py"
  unpack_strategy_pdf(pdf_path, out_file)
  assert not sentinel.exists()
  assert out_file.read_bytes() == crlf_src

  # Overwrite protection
  with pytest.raises(FileExistsError, match="--force"):
    unpack_strategy_pdf(pdf_path, out_file, force=False)
  unpack_strategy_pdf(pdf_path, out_file, force=True)
  assert out_file.read_bytes() == crlf_src


def test_tamper_and_invalid_pdf_fail_fast(tmp_path: Path):
  src_file = tmp_path / "clean.py"
  src_file.write_text("class Clean:\n  pass\n", encoding="utf-8")
  pdf_path = tmp_path / "clean.pdf"
  pack_strategy_pdf(src_file, pdf_path)

  # Tamper 1 byte in attached source while keeping manifest unchanged
  reader = PdfReader(str(pdf_path))
  writer = PdfWriter()
  writer.add_page(reader.pages[0])
  orig_src = reader.attachments["clean.py"][0]
  tampered_src = b"#" + orig_src[1:]
  writer.add_attachment("clean.py", tampered_src)
  writer.add_attachment(MANIFEST_FILENAME, reader.attachments[MANIFEST_FILENAME][0])

  tampered_pdf = tmp_path / "tampered.pdf"
  with open(tampered_pdf, "wb") as f:
    writer.write(f)

  target_out = tmp_path / "should_not_exist.py"
  with pytest.raises(ValueError, match="Integrity check failed"):
    unpack_strategy_pdf(tampered_pdf, target_out)
  assert not target_out.exists()

  # Plain PDF without manifest
  plain_pdf = tmp_path / "plain.pdf"
  plain_w = PdfWriter()
  plain_w.add_blank_page(width=200, height=200)
  with open(plain_pdf, "wb") as f:
    plain_w.write(f)
  with pytest.raises(ValueError, match="not a valid MBT Strategy PDF"):
    inspect_strategy_pdf(plain_pdf)


def test_pack_with_image_and_pdf_cover(tmp_path: Path):
  src_file = Path("strategy/double_avg.py")

  # PNG cover
  png_cover = tmp_path / "cover.png"
  Image.new("RGBA", (320, 240), (37, 99, 235, 255)).save(png_cover)
  out_from_png = tmp_path / "from_png.pdf"
  pack_strategy_pdf(src_file, out_from_png, cover_path=png_cover)
  assert unpack_strategy_pdf(out_from_png, tmp_path / "u1.py").source_bytes == src_file.read_bytes()

  # PDF cover
  pdf_cover = tmp_path / "cover.pdf"
  w = PdfWriter()
  w.add_blank_page(width=400, height=600)
  with open(pdf_cover, "wb") as f:
    w.write(f)
  out_from_pdf = tmp_path / "from_pdf.pdf"
  pack_strategy_pdf(src_file, out_from_pdf, cover_path=pdf_cover)
  assert unpack_strategy_pdf(out_from_pdf, tmp_path / "u2.py").source_bytes == src_file.read_bytes()


def test_overview_pdf_and_share_pdf_integration(tmp_path: Path):
  report = _make_sample_report()

  # Plain overview PDF must NOT embed source code
  plain_overview_pdf = tmp_path / "plain_overview.pdf"
  render_strategy_overview([report], str(plain_overview_pdf), is_portfolio=True)
  plain_reader = PdfReader(str(plain_overview_pdf))
  assert len(plain_reader.pages) == 1
  assert len(plain_reader.attachments) == 0

  # Backtest share PDF embeds source + exact run_params
  strat_path = Path("strategy/double_avg.py")
  share_pdf = tmp_path / "backtest_share.pdf"
  req = SimpleNamespace(
    strategy_path=str(strat_path),
    strategy=SimpleNamespace(M_AUTHOR="LiJia"),
    selector=None,
    raw_objs=["SH600000", "SZ000001"],
    objs=["SH000300", "SH600000", "SZ000001"],
    start="2024-01-01",
    end="2024-12-31",
    portfolio=True,
    cash=1000000.0,
    benchmark="SH000300",
    kv_kwargs={"short": 5, "long": 20},
    exec_mode="next_vwap",
    warmup_bars=10,
    holdout="2024-07-01",
    fin_fields=["f003"],
    fin_only_year=False,
    fin_lookback_days=None,
  )
  _export_backtest_share_pdf(
    reports=[report],
    output_pdf=str(share_pdf),
    req=req,  # type: ignore[arg-type]
    account=SimpleNamespace(initial_cash=1000000.0),
    dp=None,
    is_portfolio=True,
  )

  r = PdfReader(str(share_pdf))
  assert len(r.pages) == 1
  res = inspect_strategy_pdf(share_pdf)
  assert res.source_bytes == strat_path.read_bytes()
  assert res.manifest.run_params is not None
  assert res.manifest.run_params.objs == ["SH600000", "SZ000001"]
  assert "-a long=20 -a short=5" in res.reproduce_cmd
  assert "-p -c 1000000" in res.reproduce_cmd


def test_share_cli_and_run_cli_validation(tmp_path: Path, monkeypatch, capsys):
  pdf_path = tmp_path / "cli_card.pdf"
  rc = share_cli_main(["pack", "strategy/double_avg.py", "-o", str(pdf_path), "--note", "CLI 测试"])
  assert rc == 0
  assert pdf_path.is_file()
  capsys.readouterr()

  rc = share_cli_main(["inspect", str(pdf_path), "--json"])
  assert rc == 0
  inspected_json = json.loads(capsys.readouterr().out)
  assert inspected_json["verified_sha256"] is True
  assert inspected_json["manifest"]["filename"] == "double_avg.py"

  out_py = tmp_path / "unpacked.py"
  rc = share_cli_main(["unpack", str(pdf_path), "-o", str(out_py)])
  assert rc == 0
  assert out_py.read_bytes() == Path("strategy/double_avg.py").read_bytes()

  # Duplicate unpack without --force returns exit code 1
  rc_dup = share_cli_main(["unpack", str(pdf_path), "-o", str(out_py)])
  assert rc_dup == 1

  # mbt.run.cli --share-pdf rejects non-.pdf extension fail-fast
  monkeypatch.setattr(
    "sys.argv",
    ["mbt-run", "strategy/double_avg.py", "-s", "SH600000", "--share-pdf", "bad.png"],
  )
  with pytest.raises(ValueError, match="\\.pdf"):
    parse_args()
