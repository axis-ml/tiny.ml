# tiny.ml

A small JAX-style ML framework for OCaml: write numeric code once, then run,
differentiate, batch or compile it.

```ocaml
open Tracer

let f x = Ops.(x * sin x + scalar 1.)               (* f x = x sin x + 1 *)
let show label v = Printf.printf "%-20s %s\n" label (Ops.to_string v)

let () =
  let x = Ops.scalar 2. in
  show "f x" (f x);                                  (* 2.8185948536513634 *)
  show "deriv f x" (Ad.deriv f x);                   (* 0.0770037537313969 *)
  show "deriv (deriv f) x" (Ad.deriv (Ad.deriv f) x);
  show "vmap (deriv f)" (Vmap.vmap (Ad.deriv f) (Ops.array [| 0.; 1.; 2. |]));
  show "jit f x" (Compile.compile ~backend:Compile.jit f x);
  print_string (Ir.to_string (Ir.make f x))
```

The last line prints the traced graph:

```
params: %0:f64[]
%3:f64[] = const 1.0
%1:f64[] = sin(%0)
%2:f64[] = mul(%0, %1)
%4:f64[] = add(%2, %3)
outputs: %4
```

With the optional ppx, models are plain records and training is a function.
This fits `y = 3x + 1` with a jitted gradient step:

```ocaml
open Tracer

type layer = { w : value; b : value } [@@deriving tree]

let%ops predict { w; b } x = matmul x w +. b
let%ops loss p (x, y) = predict p x -. y |> square |> mean

let step data p =
  let g = Ad.grad_tree ~wrt:layer_tree (fun p -> loss p data) p in
  Tree.map2 layer_tree [%ops fun p g -> p -. (0.1 *. g)] p g

let () =
  let x = Ops.linspace 0. 1. 8 |> Ops.reshape ~shape:[| 8; 1 |] in
  let data = x, Ops.(scalar 3. * x + scalar 1.) in
  let step =
    Compile.compile_tree ~backend:Compile.jit ~input:layer_tree ~output:layer_tree
      (step data)
  in
  let rec repeat n f x = if n = 0 then x else repeat (n - 1) f (f x) in
  let p = repeat 500 step { w = Ops.zeros [| 1; 1 |]; b = Ops.zeros [| 1 |] } in
  Printf.printf "w = %s, b = %s\n" (Ops.to_string p.w) (Ops.to_string p.b)
  (* w = [[2.999610834258623]], b = [1.0002124655084264] *)
```

See `examples/training.ml` for an MLP fit to `sin x`.

## Features

- **`Ops`**: float64 n-d arrays, NumPy broadcasting, reductions, shape ops, `dot`, `dot_general`, batched `matmul`.
- **`Ad`**: `jvp`, `deriv`, `jacfwd`, `vjp`, `grad`, `jacrev`, `hessian`.
  Reverse mode is linearize + transpose. Nests.
- **`Vmap`**: `vmap` with per-leaf `in_axes` and `out_axis`.
- **`Tree`**: pytrees; every transformation has a `_tree` form.
- **`Ir`, `Compile`**: trace to a graph (`to_string`, `to_dot`); `jit`
  caches it as one `Call` op ($O(1)$ array-backed replay).
- **`Pass`, `Analysis`**: graph passes (`dce`, `cse`, IEEE-754-safe `simplify`, `optimize`, `Pass.jit`) and static cost/liveness metrics (`flops`, `bytes_moved`, `peak_memory`, `memory_lower_bound`).
- **`Backend`, `Pjrt`**: lower optimized `Ir` to StableHLO text (`Backend.Stablehlo`) and compile/run on CPU/GPU via XLA's PJRT C API (`Backend.Xla`), with one-time device hoisting for large constants.
- **`Control`**: `cond` and `while_loop` on data (`while_loop`: forward mode only).
- **Errors**: `Tracer.Error`, or a `result` via `Tracer.catch`.
- **`ppx_tracer`** (optional): `let%ops` and `[@@deriving tree]`.
- **`Tracer.Expert`**: new primitives, interpreters and rules from outside
  the library; `Define.unary`/`binary` for elementwise ops in one call.

All transformations compose: `jit`, `grad`, `jvp` and `vmap` nest freely.

**Status:** early. Missing: dtypes beyond float64, `scan`,
`custom_jvp`/`custom_vjp`, PRNG, device-resident arrays.

## Install

```sh
opam pin add tiny_ml git+https://github.com/axis-ml/tiny.ml.git#v0.1.0
opam pin add tiny_ml git+https://github.com/axis-ml/tiny.ml.git#main   # latest
```

Then in your `dune` file:

```
(executable
 (name main)
 (libraries tiny_ml.tracer)
 (preprocess (pps tiny_ml.ppx_tracer)))   ; optional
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
```

`make` finds the plugin by itself. To run `dune` directly, export
`TINY_ML_PJRT_PLUGIN` as `make pjrt` prints it.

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
| `../backend/stablehlo.mli` | `Backend.Stablehlo` | `mlir.py` (jaxpr → StableHLO) |
| `../backend/xla.mli` | `Backend.Xla` | PJRT compilation, cache & constant hoisting |

Then `examples/extending.ml` for a new primitive and interpreter.

## License

MIT. See [LICENSE](LICENSE).
`third_party/xla/pjrt_c_api.h` (downloaded) is from [openxla/xla](https://github.com/openxla/xla), Apache-2.0.
