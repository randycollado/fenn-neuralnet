# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

This is a single-binary Cargo crate. The binary expects `Datasets/IRIS-Flower/IRIS.csv` to be present relative to the working directory (the `Datasets/` directory is gitignored, so the CSV must be supplied locally).

- Build: `cargo build` (debug) or `cargo build --release` (the release profile sets `opt-level = 3`, `lto = true`, `codegen-units = 1`, `panic = "abort"`)
- Run training on IRIS: `cargo run --release`
- Run all tests: `cargo test`
- Run a single test (e.g. one from `matrixlib`): `cargo test multiply_3x3_3x3_3x3` — tests live inline in `src/matrixlib/mod.rs` under `#[cfg(test)] mod tests`. There are no tests in `modellib` yet.

## Architecture

Three sibling modules under `src/`, plus `main.rs` that wires them together for an IRIS classifier:

### `matrixlib` — owned numeric types

`FennMatrix` and `FennVector` are custom types built on a flat `Vec<f64>`; `FennVector` wraps a `FennMatrix` with a single column. Two conventions are critical and easy to get wrong:

- **Public dimension order is `(rows, cols)`**, but the internal `dim` field is stored as `(cols, rows)` for cache-friendly row-major traversal. Constructors like `FennMatrix::new((rows, cols))` swap the tuple before storing. When reading the code, `self.dim.0` is *columns* and `self.dim.1` is *rows*.
- `Index<usize>` on `FennMatrix` returns a row slice (`&[f64]`), so `m[r][c]` is the natural row/col access. `IndexMut` works the same way.

The module defines a wide set of `Add`/`Sub`/`Mul` impls across owned and borrowed `FennMatrix`/`FennVector` combinations, plus scalar-times-matrix/vector. When adding a new arithmetic case, follow the existing pattern of implementing the `&T`/`&T` core and routing owned variants through it. Errors surface as the `Errors` enum (`MatToVecError`, `DimensionMismatchError`).

### `modellib` — model, layers, training loop

`Model` owns `Vec<Layer>` plus a `RefCell<TrainingStats>` for interior-mutable caching during forward passes. The training pipeline is:

1. `predict_and_cache` clears `train_stats.layer_inputs` and `last_activations`, then calls `predict(x, cache_activations: true)`. The cache stores both pre-activation and post-activation values per layer — backprop reads both.
2. `train` iterates epochs; each sample runs predict → `calc_loss` → `backprop`. The loop also guards via the `normalized_float_with_bound!` macro: if a per-sample or per-epoch loss is non-finite or exceeds the bound, it returns `Ok(())` early (silent divergence bail-out — keep this in mind when debugging "training stopped doing anything").
3. `backprop` computes per-layer deltas in `compute_losses_for_epoch` (output-layer delta first, then propagates backward through `next_layer.weights.transpose() * delta` ⊙ activation derivative), then updates weights via outer product `loss ⊗ input` and biases by the loss directly.

Layer construction goes through `LayerDescriptor { layer_size: (rows, cols), weight_init_type, bias_init_type, activation }`. `WeightInitType::Pre(FennMatrix)` lets you inject precomputed weights. Activation derivatives use the upstream `fnn` crate (`activator::{Sigmoid, Tanh, ReLU}`); `Activation::Iden`'s derivative is implemented as identity (no scaling), which is the right choice for a linear output head with MSE.

`LossKind::MSE` returns `0.5 * (y_pred - y_actual)^2` element-wise; `SquareResid` omits the `0.5`. Both return a `FennVector` — callers `.sum()` it to get a scalar.

### `util_lib`

Just `gen_random_vec(size, min, max)` using `rand::ThreadRng` + `Uniform`. Used by `FennMatrix::rand` and `FennVector::rand`.

### `main.rs`

Loads IRIS CSV, normalizes features to [0, 1], one-hot encodes the species, 80/20 splits, and trains a 4 → 8 → 4 → 3 network with `Sig`, `Sig`, `Iden` activations and MSE loss. The "accuracy" metric thresholds on `sample_loss.abs() < 0.1` — it's not a true argmax accuracy.

## Conventions to preserve

- Every module starts with `#![allow(unused)]`. The crate is in active development with many dead-code paths intentionally kept (e.g. `FennVector::cross` is a stub).
- Dimension tuples passed to public constructors are `(rows, cols)`. Don't "fix" the swap in `FennMatrix::new` etc. — downstream code (including `Layer::new` and matrix multiplication) depends on `dim.0 = cols`, `dim.1 = rows`.
- `train_stats` is wrapped in `RefCell` specifically so `predict` can take `&self` while still caching. Don't change `predict` to `&mut self` without also revisiting `predict_and_cache` and the `borrow()`/`borrow_mut()` sites in `compute_losses_for_epoch`.
