# Ratnet specification (simplified)

Ratnet is a small autograd and neural network library. It is a stripped-down
PyTorch clone. It runs on NumPy first, and on CuPy later through the same
backend seam. The goal is basic ANNs, CNNs, and small GPT experiments. Keep
it small.

## Packaging

- Use a `src/` layout: the package lives in `src/ratnet/`, tests live in
  `tests/`.
- `pyproject.toml` at the root declares everything: name, version, deps,
  optional extras, pytest and ruff config.
- Install for development with `pip install -e ".[dev]"`.
- The package needs `numpy>=2.0` only. CuPy is an optional extra `cuda`.
- Do not import CuPy at module import time. Load it lazily inside
  `ops/_cupy.py`, so `import ratnet` works without an NVIDIA driver.
- `src/ratnet/py.typed` (empty) marks the type hints as real.
- Internal modules start with `_` (`_numpy.py`).

## Root files

- **`pyproject.toml`** — project definition.
- **`README.md`** — what it is, how to install, a short usage example.
- **`LICENSE`** — MIT.
- **`NOTICE`** — attribution for the Adalpha algorithm (Apache-2.0 source).
- **`.gitignore`** — caches, build output, `.venv/`.
- **`specs.md`** — this file.

## Core (`src/ratnet/`)

- **`__init__.py`** — the public front door. Exports `Tensor`, `Module`, and
  the `nn`, `optim`, `utils` packages. No eager CuPy import.
- **`_version.py`** — one `__version__ = "0.1.0"` string.
- **`device.py`** — maps `"cpu"` / `"cuda"` to a backend object, holds the
  default dtype and default device, and exposes `synchronize()`. One place
  answers "which array library am I using".
- **`tensor.py`** — the central class. Holds the raw array, `shape`, `dtype`,
  `device`, `requires_grad`, `grad`. Holds graph links `_parents` and
  `_backward_fn`. Operators (`__add__`, `__matmul__`, `__getitem__`, ...)
  only call into `function.py`. Keep it a thin data container, about 200
  lines at most.
- **`context.py`** — module-level gradient flag. Provides `no_grad()` and
  `enable_grad()` context managers. Also guards against double backward.
- **`autograd.py`** — the engine, about 60 lines. `Tensor.backward()` seeds
  ones, walks the graph in reverse topological order, accumulates into
  `.grad`, and frees the graph. A tensor used twice gets its backward called
  twice; a tensor with two consumers accumulates.
- **`function.py`** — one `Function` subclass per differentiable op. Each has
  `forward(ctx, *inputs)` and `backward(ctx, grad_out)`. Ops: `MatMul`, `Add`,
  `Mul`, `Sum`, `Max`, `Exp`, `Log`, `Reshape`, `Transpose`, `Softmax`,
  `LayerNorm`, `Embedding`, `Conv2d`, `ReLU`, `GELU`, `CrossEntropy`, `Dropout`.
  There is no separate `functional.py`; stateless math lives here.
- **`rng.py`** — one seeded generator, identical for NumPy and CuPy, so CPU
  and GPU runs reproduce.
- **`init.py`** — in-place initializers: `kaiming_uniform`, `normal`,
  `truncated_normal`, `zeros`, `ones`. They use `rng.py`.

## `ops/` — the backend seam

- **`ops/__init__.py`** — the only dispatch surface. Each function calls the
  current backend, for example `def matmul(a, b): return _backend().matmul(a, b)`.
  Around 30 names: `matmul, add, sub, mul, div, pow, exp, log, sqrt, rsqrt,
  sum, mean, max, softmax, reshape, transpose, concat, where, clip, cast,
  zeros, ones, randn, ...`. Nothing above this layer mentions NumPy or CuPy.
- **`ops/_numpy.py`** — the 30 functions in plain NumPy. This is the reference
  implementation.
- **`ops/_cupy.py`** — the same 30 functions in CuPy. Mostly `cupy as cp`, plus
  stream handling where needed. Imported lazily.
- **`ops/kernels/`** — fused CUDA kernels, added later once things work.
  `softmax.py` (mask + scale + max + exp + normalize) and `layernorm.py`
  (mean/var/normalize in one pass). Do not add kernels before the plain
  version is correct.

## `nn/` — stateful modules

- **`module.py`** — base class. Finds parameters and submodules by walking
  `self.__dict__`. Provides `parameters()`, `zero_grad()`, `train()`,
  `eval()`, and `__call__` -> `forward()`.
- **`param.py`** — `class Parameter(Tensor)`: sets `requires_grad=True` by
  default.
- **`linear.py`**, **`embedding.py`**, **`norm.py`**, **`conv.py`** — hold
  weights and mix them with `function.py` ops.
- **`activation.py`**, **`dropout.py`**, **`attention.py`** — stateless or
  light layers. `attention.py` is scaled dot-product attention. `dropout`
  checks the module's train flag.
- **`loss.py`** — `CrossEntropyLoss`, `MSELoss` as module wrappers around the
  `function.py` math.
- No `mlp.py` (use a short list of `Linear` layers) and no `container.py`
  (use a list of modules in a small custom `Module`).

## `optim/`

- **`optimizer.py`** — base class. Owns param groups, `zero_grad()`, and
  declares `step()`. Also provides `observe_loss(loss: float)` as a no-op
  hook, so SGD and AdamW ignore it. Its current starter `step(params, grads)`
  is temporary; rewrite it around params with `.grad`.
- **`sgd.py`** — SGD with optional momentum.
- **`adamw.py`** — AdamW with per-parameter step counts. Weight decay applies
  to the weights directly, not to the gradient.
- **`adalpha.py`** — the Adalpha port. See below.
- No `schedules.py`. Keep the learning rate constant unless a real need
  appears.

## Adalpha

Adalpha is an Adam-based optimizer. Its upstream code is TensorFlow/Keras, so
it cannot be imported into ratnet. Port the algorithm instead. Do not depend
on TensorFlow.

`Adalpha(Optimizer)` keeps Adam's moments `m` and `v` per parameter and adds
two changes:

1. **Loss-driven learning-rate multiplier.** Two moving averages of the loss:
   ```
   a   <- ema_w * a + (1 - ema_w) * L      # slow average
   b   <- (1 - ema_w) * b + ema_w * L      # fast average
   std <- change * a / b
   ```
   The step uses
   `alpha = lr * sqrt(1 - beta2**t) / (1 - beta1**t) * std ** adjustment_exp`.
   The base `Optimizer.observe_loss(loss)` hook receives the scalar loss. The
   training loop order is: forward -> loss -> `backward()` -> `step()` ->
   `observe_loss(loss.item())`. This gives the same one-step lag as the
   upstream callback.
2. **Soft amplifier on moment updates.** Every update to `m` and `v` passes
   through:
   ```
   s = |mean(x)| - std(x)
   q = (x**2 - (0.01 * |s|)**2) / (x**2 + 0.1 * s**2)
   A(x) = x * (2 - q**2)
   ```
   Apply `A` to the increment, not to the accumulated `m`. The code uses
   `2 - q**2`; ignore the docstring that says `1.91`.

Parameters: `lr, beta1=0.9, beta2=0.999, eps=1e-7, ema_w=0.9, change=1.0,
adjustment_exp=1, amsgrad=False, std_clip=(0.5, 2.0)`. Start with `a = b =
std = 1` so step 0 is Adam. Clamp `std` to `std_clip` to avoid noise when the
loss nears zero.

Skip the sparse-gradient branch (`tf.IndexedSlices`) because `Embedding`
produces dense gradients here. Skip `AdalphaBase`.

Only basic array ops are used, so the port runs on NumPy and CuPy without
extra code. Note that `_amplify` needs a full reduction (mean and std) per
tensor. That is slower than plain Adam, but that is acceptable.

`optim/__init__.py` exports `SGD`, `AdamW`, `Adalpha`.

## Small supporting modules

- **`utils/gradcheck.py`** — finite-difference check of any `Function`:
  perturb one input element by +/-eps and compare with the analytic gradient.
- No `utils/bench.py`, no `utils/diagnostics.py`, no `serialization.py`.
  Add them only when needed.

## Tests (`tests/`)

- **`test_ops.py`** — shapes, dtypes, broadcasting.
- **`test_autograd.py`** — hand-derived gradients.
- **`test_gradcheck.py`** — gradcheck over every `Function`.
- **`test_nn.py`** — parameter discovery, a tiny forward pass.
- **`test_optim.py`** — SGD and AdamW reduce a quadratic.
- **`test_adalpha.py`** — with `adjustment_exp=0` the update equals Adam
  without decay; a constant loss keeps `std` at `change`; `std` stays in
  `std_clip`; `observe_loss` timing changes step 2, not step 1.
- **`test_overfit.py`** — a tiny model memorizes one batch.

No `test_backend_parity.py` until the CuPy backend exists.

## Examples and docs

- **`examples/mlp_mnist.py`** — small ANN.
- **`examples/conv_cifar.py`** — small CNN.
- **`examples/gpt_tiny.py`** — tiny transformer.
- **`examples/adalpha_vs_adam.py`** — Adam vs Adalpha on one fixed task.
- **`docs/optimizers.md`** — SGD, AdamW, and the Adalpha algorithm, including
  the one-step loss lag and the "apply `A` to the increment" rule.

## REMOVED (cut for simplicity)

- `reference/` and `adalpha_tf_reference.py` (no TensorFlow dependency)
- `benchmarks/` (all benchmark files)
- `src/ratnet/functional.py`
- `src/ratnet/serialization.py`
- `src/ratnet/nn/mlp.py`, `src/ratnet/nn/container.py`
- `src/ratnet/optim/schedules.py`
- `src/ratnet/ops/kernels/elementwise.py`, `src/ratnet/ops/kernels/optimizer.py`
- `src/ratnet/utils/bench.py`, `src/ratnet/utils/diagnostics.py`
- `tests/test_backend_parity.py`
- `docs/architecture.md`, `docs/devices.md`

## Order of work

1. `ops/__init__.py`, `ops/_numpy.py`, `device.py`
2. `tensor.py`, `context.py`, `function.py`, `autograd.py`
3. `rng.py`, `init.py`, `nn/module.py`, `nn/param.py`, `nn/linear.py`,
   `nn/activation.py`, `nn/loss.py`
4. `optim/optimizer.py` (rewrite), `optim/sgd.py`, `optim/adamw.py`
5. `utils/gradcheck.py` and the core tests
6. `optim/adalpha.py` and `test_adalpha.py`
7. `nn/conv.py`, `nn/embedding.py`, `nn/norm.py`, `nn/attention.py`,
   `nn/dropout.py`
8. `examples/`, then CuPy backend and kernels only when needed
