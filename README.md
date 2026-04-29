# Local optimization problems

Minimal `uv` project exposing three bounded Bayesian-optimization objectives:

- `CosmologicalConstantsProblem`: wraps `data/lrgdr7/lrgdr7_func.py`
- `MapFittingProblem`: wraps the map-fitting simulator from `data/map fitting.ipynb`
- `RoverProblem`: wraps the rover controller objective from `kayween/local-bo-mpd`

```python
import numpy as np

from local_problems import CosmologicalConstantsProblem, MapFittingProblem, RoverProblem

problem = RoverProblem()
x = np.zeros(problem.dim)

print(problem.bounds)      # shape: (2, dim)
print(problem.xmin)        # lower bounds
print(problem.xmax)        # upper bounds
print(problem(x))          # raw minimization objective
print(problem.evaluate(x)) # same as problem(x)
print(problem.as_maximization(x)) # negative objective for BO libraries that maximize
```

Bounds are enforced on every call. By default, out-of-bounds inputs raise
`ValueError`; pass `bounds_mode="clip"` to clip instead.

```python
problem = MapFittingProblem(bounds_mode="clip")
```

The call convention is:

- `problem.evaluate(x)` returns the raw objective to minimize.
- `problem(x)` is the same as `problem.evaluate(x)`.
- `problem.as_maximization(x)` returns `-evaluate(x)`, which is convenient for BO
  libraries that maximize.

Cosmology usage matching the original example:

```python
cc = CosmologicalConstantsProblem()
cc(np.array(cc.xmin))
```

The cosmology wrapper uses platform-specific binaries when available:

- `data/lrgdr7/camb.macos-x86_64`
- `data/lrgdr7/getlrgdr7like.macos-x86_64`
- `data/lrgdr7/camb.linux-x86_64`
- `data/lrgdr7/getlrgdr7like.linux-x86_64`

At call time, the matching pair is copied to the legacy executable names
`camb` and `getlrgdr7like`, because the original `lrgdr7_func.py` expects those
names. The `.linux-x86_64` files were copied from `data/lrgdr7_old`, which is
kept as the untouched original data bundle.

Smoke test:

```bash
uv run python tests/smoke.py
```
