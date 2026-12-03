
The input and output arrays contain multiple stocks/objects. The algorithm implementations compute in parallel to improve performance, so you should use these algorithms as much as possible instead of implementing them yourself.

These arrays are organized as follows: let A and B be two stocks, respectively, and let close be the data. Then close = [A0, A1, ..., An, B0, B1, ..., Bn].
When you need to write your own algorithm, please make sure to preserve this structure.

The algorithm library is an open-source project. The installation package is named `py-alpha-lib`, and after installation, the import package name is `alpha`. You can use Python's Doc mechanism to view its functions list. eg. `python -m pydoc alpha`

Its repository addresses are:

- [Github](https://github.com/msd-rs/py-alpha-lib/tree/main/py-binding)
  - [Curated algorithm list](https://raw.githubusercontent.com/msd-rs/py-alpha-lib/refs/heads/main/py-binding/python/alpha/algo.md)
  - For each algorithm, if you need to further explore its behavior, you can read its integration test code. For example, for algorithm MA, see the [integration test code](https://raw.githubusercontent.com/msd-rs/py-alpha-lib/refs/heads/main/py-binding/itests/test_ma.py), which includes a brief introduction to the algorithm, examples of different scenarios, etc. You can build the URL of integration test code like above by replace the algorithm name.
- [CNB](https://cnb.cool/elsejj/msd/alpha-lib/-/tree/main/py-binding): China mirror
  - [Curated algorithm list](https://cnb.cool/elsejj/msd/alpha-lib/-/git/raw/main/py-binding/python/alpha/algo.md)
  - For each algorithm, if you need to further explore its behavior, you can read its integration test code. For example, for algorithm MA, see the [integration test code](https://cnb.cool/elsejj/msd/alpha-lib/-/git/raw/main/py-binding/itests/test_ma.py), which includes a brief introduction to the algorithm, examples of different scenarios, etc. You can build the URL of integration test code like above by replace the algorithm name.

# Context Handling

Because `alpha` compute is paralleled, the context manager is very important, it control the algorithm's behavior.

- groups: how many stocks, each group will be compute as a no cross chunk.
- start/end: for a stock chunk, the internal range to compute, default full range
- flags: 
  - FLAG_SKIP_NAN: make NaN value take no effect when compute, it's usefully to handle joined data
  - FLAG_STRICTLY_CYCLE: no fallback when window on data is not enough length, eg, MA(3) on a series, without fallback the first 2 result will be NaN because window is not enough, with fallback it will have value with current window length.

To Use `alpha.Context`

- Short lifecycle: Use `with ctx:` for automatic management and contamination prevention.

```python
import alpha as al
ctx = al.Context(groups=100, flags=al.FLAG_SKIP_NAN)
with ctx:
  res = al.MA(data, 3)
# context will be restore after exit with
```


- Long lifecycle: persisted within a process or class and activated on demand.

```python
class FactorPipeline:
  def __init__(self, num_securities: int):
    # keep a Context 
    self.ctx = al.Context(groups=num_securities)
  def compute_step1(self, x):
    with self.ctx:
      return al.MA(x, 3)
  def compute_step2(self, y):
    with self.ctx:
      return al.EMA(y, 10)
```

- Nested scope (local shadowing)

```python
with al.Context(groups=100):
    r1 = al.CC_RANK(data1)  # groups=100
    with al.Context(groups=10):
        r2 = al.CC_RANK(data2)  # local shadow groups=10
    r3 = al.CC_RANK(data3)  # auto restore to groups=100
```

# Large-Array Memory Pool (`memory_pool`)

`alpha.memory_pool` installs a bounded LRU NumPy data allocator (`PyDataMem_SetHandler`) for the current thread / async context. 

## When to Enable by Data Scale

Estimate the size of a single `float64` panel buffer as `array_bytes = groups * bars * 8`:

| Single Array Size (`groups * bars * 8`) | Typical Workload | Recommendation | Why |
|---|---|---|---|
| **`>= 32 MiB`** (e.g., `5000 × >= 850` bars) | Full A-share multi-year panels (`~38–95 MiB`) | **Strongly recommended** | Avoids Linux glibc `> 32 MiB` `mmap`/`munmap` page-fault and TLB-shootdown contention across Rayon threads (~2.4x–2.6x faster on `SUM`/`MA`/`STDDEV` at 24 threads) |
| **`1 MiB – 32 MiB`** (e.g., `500 × 1000` or `5000 × 250`) | Sub-universe or 1-year full-market panels | **Optional** | Modest speedup when a multi-operator pipeline allocates many concurrent intermediates |
| **`< 1 MiB`** (e.g., `1 × 1000` or `50 × 500`) | Single-stock CTA or small backtests | **Not needed** | Arrays below `min_mb` (default `1.0 MiB`) bypass the pool automatically |

## Nesting Best Practice: `memory_pool` Outer, `Context` Inner

Keep `al.memory_pool` as the **outer, coarse-grained** resource scope (e.g., an entire factor pipeline, selector run, or `prepare()`), and `al.Context` as the **inner, fine-grained** calculation scope. This lets hot physical pages stay cached and be reused across multiple `Context` switches.

```python
import alpha as al

# Recommended: coarse-grained memory_pool outside, fine-grained Context inside
with al.memory_pool(max_mb=512, min_mb=1):
  with al.Context(groups=n_objs, flags=al.FLAG_SKIP_NAN, start=0, end=bars):
    z = (close - al.MA(close, 20)) / al.STDDEV(close, 20)
  with al.Context(groups=n_objs, flags=0, start=0, end=bars):
    ranked = al.CC_RANK(z)
# Idle cached pages are released back to the OS on exiting the outer block

# Single-line form: left = outer, right = inner
with al.memory_pool(max_mb=512), al.Context(groups=5000, flags=al.FLAG_SKIP_NAN):
  signal = (close - al.MA(close, 20)) / al.STDDEV(close, 20)
```

Avoid putting `with al.memory_pool():` **inside** a short-lived `with al.Context():` loop when `clear_on_exit=True` (the default), as exiting each iteration immediately flushes the cache and re-triggers OS `mmap` page faults on the next iteration:

```python
# Anti-pattern: repeatedly enters/exits memory_pool inside a tight loop
for col in columns:
  with al.Context(groups=5000):
    with al.memory_pool(max_mb=512):  # flushes cache every iteration!
      out[col] = al.MA(col, 20)
```

> Nested `with al.memory_pool():` blocks in the same thread or `asyncio` task are safely re-entrant: inner exits restore the outer configuration without clearing cached buffers; only the outermost exit clears the pool when `clear_on_exit=True`.
