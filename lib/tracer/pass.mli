open Staging

(** Graph-to-graph optimization passes on {!Ir.t}. Every pass preserves
    {!Ir.invariant} and recurses into {!Compile.Call}, {!Control.Cond} and
    {!Control.While} sub-graphs.

    {[
      let g =
        Ir.make (Ad.grad (fun x -> Ops.(reduce_sum (exp x * x)))) (Ops.arange 3)
        |> Pass.optimize
    ]} *)

(** Drops equations, constants and captures that no output depends on, and
    compacts variable ids to [0 .. num_vars - 1]. *)
val dce : Ir.t -> Ir.t

(** Deduplicates bit-identical constants and merges pure built-in equations
    with the same primitive and inputs (up to commutativity of [Add], [Mul]
    and [Max]). *)
val cse : Ir.t -> Ir.t

(** Local algebraic and shape rewrites that are exact under IEEE-754 (e.g.
    [x * 1 -> x], [x + (-0.0) -> x], [-(-x) -> x], composing or dropping
    redundant [Reshape]/[Transpose]/[Broadcast]/[Slice]), plus constant
    folding for small arrays ([numel <= 64]). *)
val simplify : Ir.t -> Ir.t

(** Fixed-point pipeline of {!simplify}, {!cse} and {!dce}. *)
val optimize : Ir.t -> Ir.t

(** Like {!Compile.jit}, running {!optimize} on each traced graph before
    caching it as a {!Compile.Call}. *)
val jit : Compile.backend

(** {!jit}, calling [on_trace] on each optimized graph. *)
val jit_with : on_trace:(Ir.t -> unit) -> Compile.backend
