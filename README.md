# tiny.ml

A small JAX-style ML framework for OCaml: write numeric code once, then run,
differentiate, batch or compile it.

## Easy to use API

```ocaml
open Tiny

let w = Param.create (Tensor.scalar 1.)
let opt = Optim.sgd ~lr:0.125 ()

let step (x, target) =
  let loss, grads =
    value_and_grad (fun () -> Nn.mse (Tensor.mul x (Param.get w)) target)
  in
  Optim.step opt grads;
  loss
;;
```

## Tracer features

Access the underlying engine through `Tiny.Expert.Tracer`.

- **`Ops`**: float64 n-d arrays, NumPy broadcasting, reductions, shape ops, `dot`, `dot_general`, batched `matmul`.
- **`Ad`**: `jvp`, `deriv`, `jacfwd`, `vjp`, `grad`, `jacrev`, `hessian`.
  Reverse mode is linearize + transpose. Nests.
- **`Vmap`**: `vmap` with per-leaf `in_axes` and `out_axis`.
- **`Tree`**: descriptions of structured inputs and outputs.
- **`Ir`, `Compile`**: trace to a graph (`to_string`, `to_dot`); `jit`
  caches it as one `Call` op ($O(1)$ array-backed replay).
- **`Pass`, `Analysis`**: graph passes (`dce`, `cse`, IEEE-754-safe `simplify`, `optimize`, `Pass.jit`) and static cost/liveness metrics (`flops`, `bytes_moved`, `peak_memory`, `memory_lower_bound`).
- **`Backend`, `Pjrt`**: lower optimized `Ir` to StableHLO text (`Tiny.Expert.Stablehlo`) and compile/run on CPU/GPU via XLA's PJRT C API (`Tiny.Expert.Xla`), with one-time device hoisting for large constants.
- **`Control`**: `cond` and `while_loop` on data (`while_loop`: forward mode only).
- **Errors**: `Tracer.Error`, or a `result` via `Tracer.catch`.
- **`ppx_tracer`** (optional): `let%ops` and `[@@deriving tree]`.
- **`Tracer.Expert`**: new primitives, interpreters and rules from outside
  the library; `Define.unary`/`binary` for elementwise ops in one call.

All transformations compose: `jit`, `grad`, `jvp` and `vmap` nest freely.

**Status:** early. Missing: dtypes beyond float64, `scan`,
`custom_jvp`/`custom_vjp`, device-side PRNG, device-resident arrays.

## Install

```sh
opam pin add tiny_ml git+https://github.com/axis-ml/tiny.ml.git#v0.1.0
opam pin add tiny_ml git+https://github.com/axis-ml/tiny.ml.git#main   # latest
```

Then in your `dune` file:

```
(executable
 (name main)
 (libraries tiny_ml))
```

With dune package management, add the pin to your `dune-project` instead:

```
(pin
 (url "git+https://github.com/axis-ml/tiny.ml.git#v0.1.0")
 (package (name tiny_ml)))
```

## Development

```sh
make setup    # opam dependencies, then the PJRT CPU plugin (about 70 MB)
make test     # includes the XLA tests once the plugin is there
make xla      # the XLA demo
make mnist    # train an MLP on MNIST
make nanogpt  # train a small GPT and generate text
make bench    # run the MNIST benchmark
```

`make` finds the plugin by itself. To run `dune` directly, export
`TINY_ML_PJRT_PLUGIN` as `make pjrt` prints it.

### nanoGPT playground

[This example](examples/nanogpt/nanogpt.ml) trains a byte-level language model
inspired by [nanoGPT](https://github.com/karpathy/nanoGPT). Two causal attention
blocks use four heads, width 32, GELU and a 16-byte context. The input embedding
also serves as the output classifier. Training uses Adam with gradient clipping.

```sh
make nanogpt NANOGPT_ARGS="--steps 1000 --prompt 'ROMEO:' --temperature 0.6"
make nanogpt NANOGPT_ARGS="--input README.md --steps 500 --tokens 100"
```

On first use, `make nanogpt` downloads Tiny Shakespeare to
`data/shakespeare_char/input.txt` and verifies its SHA-256 checksum.
Like [nanoGPT](https://github.com/karpathy/nanoGPT/blob/master/data/shakespeare_char/prepare.py),
the example assigns IDs in sorted character order across all 65 ASCII symbols.
Each run trains from scratch. Passing `--input` skips the download.
For your own text, supply at least 161 bytes and use only
bytes from the corpus in the prompt. The last 10% is held out. The reported
validation loss tracks one fixed batch from that split.

## API docs

Online: <https://axis-ml.github.io/tiny.ml/>. Locally:

```sh
make doc-open     # build with odoc and open in a browser
make doc-serve    # or serve on http://localhost:8000/tiny_ml/
```

## For JAX readers

Code lives in `lib/tracer/`; read the `.mli` files in this order.

| File | Modules | JAX |
| --- | --- | --- |
| `tracer.mli` | public API | `jax` |
| `common.mli` | `Ndarray`, `Aval` | `ShapedArray` |
| `lang.mli` | `Prim`, `Interp`, `Builtin`, `Ops`, `Tree` | primitives, `bind`, trace stack, `lax`/`jnp`, pytrees |
| `autodiff.mli` | `Jvp`, `Partial_eval`, `Transpose`, `Vjp`, `Derivatives`, `Ad` | `ad.py`, `partial_eval.py`, `defjvp` |
| `staging.mli` | `Ir`, `Compile`, `Control` | jaxpr, `pjit`, `lax.cond`/`while_loop` |
| `pass.mli` | `Pass` | DCE, CSE, algebraic/shape simplification |
| `analysis.mli` | `Analysis` | FLOPs, bytes moved, peak memory analysis |
| `batching.mli` | `Batching`, `Vmap` | `batching.py`, `vmap` |
| `../backend/stablehlo.mli` | `Tiny.Expert.Stablehlo` | `mlir.py` (jaxpr → StableHLO) |
| `../backend/xla.mli` | `Tiny.Expert.Xla` | PJRT compilation, cache & constant hoisting |

Then `examples/extending.ml` for a new primitive and interpreter.

## License

MIT. See [LICENSE](LICENSE).
`third_party/xla/pjrt_c_api.h` (downloaded) is from [openxla/xla](https://github.com/openxla/xla), Apache-2.0.
