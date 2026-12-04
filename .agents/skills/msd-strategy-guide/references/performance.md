# High-Performance Factor & Strategy Engineering (`performance.md`)

Read this guide whenever writing or optimizing full-market (`A_STOCKS*`) `Factor` classes, multi-factor families, event-driven signals, rolling regressions, or any `compute()` taking > 3 seconds.

---

## Rule 0: Profile First (Never Guess Bottlenecks)

Never tune memory pools or guess which operation is slow before measuring each stage on the real panel.

```python
import time
t0 = time.perf_counter()
# ... stage 1 ...
t1 = time.perf_counter()
print(f"stage1: {t1 - t0:.3f}s")
```

- Optimize only stages taking > 10% of total wall time.
- **Amdahl's Law**: `al.memory_pool` only accelerates large array allocations (`al.*` / NumPy). If Python loops dominate `compute()`, `memory_pool` speedup will be ~1.0x until those loops are vectorized.

---

## Rule 1: Never Loop Over Stocks (`for g in range(n)`) & Avoid the `NaT != NaT` Trap

In NumPy `datetime64`, **`NaT != NaT` evaluates to `True`**. Writing `report_ts[:, 1:] != report_ts[:, :-1]` inside a per-stock loop triggers millions of false iterations on pre-IPO / missing dates.

### ❌ Anti-Pattern
```python
for g in range(n):
  r = report_ts[g]
  for t0 in np.flatnonzero(r[1:] != r[:-1]) + 1:  # NaT != NaT triggers every day!
    val[g, t0] = close[g, max(0, t0 - 250):t0].max()
out = _ffill_rows(val)  # slow hand-rolled maximum.accumulate + take_along_axis
```

### ✅ Vectorized Event Recipe
1. Use `panel.change_points("report_ts")` (handles `NaT != NaT` and `NaN != NaN` automatically).
2. Pre-compute rolling helpers across the panel using `al.Context(groups=n, flags=0)` (use `flags=0` with invalid entries masked to `0.0` for fixed physical bar windows — do **not** use `FLAG_SKIP_NAN`, which stretches the window past NaNs!).
3. Reuse **one** scratch buffer `buf = np.empty((n, t), dtype=np.float64)` across multiple event factors, filling `np.nan`, scattering at `(ev_g, ev_t0)`, and calling `panel.backfill(buf)` (saves ~`4 * 176 MiB` of peak DRAM on full A-shares).

```python
ev_g, ev_t0 = panel.change_points("report_ts")
c_pos = np.isfinite(close) & (close > 0.0)
with al.Context(groups=n, flags=0):
  hhv250 = al.HHV(np.where(c_pos, close, 0.0).reshape(-1), 250).reshape(n, t)
  cnt250 = al.SUM(c_pos.astype(np.float64).reshape(-1), 250).reshape(n, t)

buf = np.full((n, t), np.nan, dtype=np.float64)
ok = (ev_t0 >= 2) & (ev_t0 + 1 < t) & (cnt250[ev_g, ev_t0 - 1] >= 60)
g_ok, t0_ok = ev_g[ok], ev_t0[ok]
buf[g_ok, t0_ok + 1] = close[g_ok, t0_ok + 1] / hhv250[g_ok, t0_ok - 1]
high250_report = panel.backfill(buf)
```

---

## Rule 2: Batch Rolling OLS Without 3-Operand `np.einsum`

3-operand `np.einsum("nt,ti,tj->nij", Vf, X, X)` runs single-threaded C loops and does redundant work on full windows.

### ❌ Anti-Pattern
```python
XtX = np.einsum("nt,ti,tj->nij", Vf, X, X)  # ~1.8s on 5029 x 142M
XtY = np.einsum("nt,ti,nt->ni", Vf, X, Y)
```

### ✅ Fast BLAS Split Recipe (~10x faster)
1. Filter rows down to `good_idx` (`cnt >= min_obs` and output-window valid count `>= min_out_obs`) **before** solving.
2. Split into **full-window stocks** (`cnt_g == n_f`, share one $X^\top X + \lambda I$, solved via one `np.linalg.solve` + `(Yf @ X)`) and **partial-window stocks** (BLAS matrix multiply `Vp @ XX` where `XX = (X[:, :, None] * X[:, None, :]).reshape(n_f, k * k)`).
3. Compute residuals only for the evaluation sub-window (e.g., `X[-12:]`).

```python
full = cnt_g == n_f
beta = np.empty((good_idx.size, k_cols), dtype=np.float64)
if np.any(full):
  beta[full] = np.linalg.solve(X.T @ X + reg_eye, (yw_g[full] @ X).T).T
if not np.all(full):
  part = ~full
  yp = np.where(valid_g[part], yw_g[part], 0.0)
  vp = valid_g[part].astype(np.float64)
  xx = (X[:, :, None] * X[:, None, :]).reshape(n_f, k_cols * k_cols)
  xtx_p = (vp @ xx).reshape(-1, k_cols, k_cols) + reg_eye[None, :, :]
  beta[part] = np.linalg.solve(xtx_p, (yp @ X)[..., None])[..., 0]
```

---

## Rule 3: Low-Frequency Factors (Compute Compact, Backfill Compact, Expand Once)

For monthly/quarterly signals or multi-factor composites:

1. Get indices once via `me = panel.month_end_indices()` (strictly causal on truncated panels).
2. Slice constituent matrices once at `me` (`(K, N, M)` tensor) and compute cross-sectional z-scores vectorially without Python loops.
3. Expand back to daily bars via `panel.expand_bars(mat_m, me)` (which runs `al.BACKFILL` on the tiny `(N, M)` matrix and maps to `(N, T)` via `np.searchsorted`).

---

## Rule 4: Tier-2 Row-Chunked Multithreaded Fusion (When Tier-1 > 3 s)

NumPy ufuncs (`log1p`, `expm1`, `where`, arithmetic) release the GIL but run single-threaded, bottlenecking on DRAM bandwidth across multiple `176 MiB` arrays. On full-market panels (`n * t >= 200_000`):

- Partition rows into `min(12, os.cpu_count() or 4)` chunks (`_row_chunks(n, workers)`), keeping each chunk under L3 cache / glibc `32 MiB` mmap threshold.
- Fuse related ufunc passes (`valid`, `ret1`, `log_on`, `log_id`, `abs(ret1)`, partial market sums/counts) into 2–3 chunked passes via `ThreadPoolExecutor`.
- Automatically fall back to inline single-threaded execution when `n * t < 200_000` (avoids thread overhead on tiny panels & causality probes).

---

## Rule 5: Mandatory Dual-Gate Verification

Whenever optimizing an existing factor or writing a complex multi-factor pipeline, always verify:

1. **Numerical Equivalence** vs reference implementation on the full real panel:
   - `nan_mismatch == 0` for every factor
   - `max_abs_diff <= 1e-10` for every factor
2. **Strict Causality & Edge-Case Safety**:
   - `mbt.factor.check_factor_causality(factor, sub_panel, out, warmup_bars=..., fail_fast=True)` returns `status == "PASS"`
   - Tiny synthetic panels (`2 x 5`, `5 x 30`, `10 x 300`) succeed without slice-bound errors (`t <= window`)
3. **Static Checks**:
   - `uv run pyrefly check` -> 0 errors / 0 warnings
   - `mbt.factor.check_factor_source(...)` -> `[]` and `mbt.factor.check_factor_performance(...)` -> `[]`
