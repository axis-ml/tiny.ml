# Changes

## unreleased

First release.

- `tiny_ml.tracer`: float64 n-d arrays (`Ops`), forward and reverse-mode
  autodiff (`Ad`), batching (`Vmap`), pytrees (`Tree`), tracing to a graph
  and `jit` (`Ir`, `Compile`), `cond` and `while_loop` (`Control`), and
  `Tracer.Expert` for new primitives, interpreters and rules.
- `tiny_ml.ppx_tracer`: `let%ops`, `[%ops ...]`, `[@@deriving tree]` and
  `[%tree: ...]`.
- `tiny_ml.pjrt`: bindings to the PJRT C API; the plugin is loaded at runtime.
