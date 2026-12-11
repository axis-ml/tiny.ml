(** Lowers a traced graph to StableHLO, as MLIR text that a PJRT plugin
    compiles.

    {[
      let g = Ir.make (fun x -> Ops.(sin x * x)) (Ops.scalar 1.) in
      print_string (Backend.Stablehlo.of_ir g)
    ]}

    Like JAX's [mlir.register_lowering], each primitive has a lowering rule
    in a table, next to its [jvp] and [transpose] rules. Every built-in has
    one, and so do [Compile.Call] (inlined), [Control.Cond] ([stablehlo.if])
    and [Control.While] ([stablehlo.while]). Comparisons and [Select] test
    [> 0], like the interpreter.

    Lowering builds the module as data (instructions and regions); printing
    it is a separate, pure step. *)

open Tracer

(** A [func.func @main] taking the graph's params in order and returning its
    outputs. Runs {!Tracer.Pass.optimize} first unless [optimize] is [false].
    Raises [Error (Missing_rule _)] for a primitive with no rule,
    [Error (Type_error _)] if the graph captures tracers. *)
val of_ir : ?optimize:bool -> Ir.t -> string

(** {1 Rules}

    For a primitive of your own, e.g. one made with [Expert.Define]:

    {[
      Backend.Stablehlo.register My_tanh (Backend.Stablehlo.unary "tanh")
    ]} *)

type elt =
  | F64
  | I1 (** predicates, from [stablehlo.compare] *)

(** An SSA name: [%argN], [%N], or result [i] of a multi-result op, [%N#i]. *)
type id =
  | Arg of int
  | Value of int
  | Result of int * int

(** A value in the module being built. *)
type operand = private
  { id : id
  ; shape : int array
  ; elt : elt
  }

(** Hands out names and collects the current region's instructions. *)
type ctx

(** [rule ctx prim operands out_types] emits the ops for one equation and
    returns its results. *)
type rule = ctx -> Expert.Prim.t -> operand list -> Aval.t list -> operand list

(** Replaces any rule already there. *)
val register : Expert.Prim.t -> rule -> unit

(** Elementwise rules for [stablehlo.<name>], e.g. [unary "tanh"]. *)
val unary : string -> rule

val binary : string -> rule

(** [op ctx shape "stablehlo.foo %s : %s" ...] emits [%N = stablehlo.foo ...]
    and returns [%N], of that shape ([elt] defaults to [F64]). *)
val op : ctx -> ?elt:elt -> int array -> ('a, unit, string, operand) format4 -> 'a

(** Inlines a graph on the given operands; returns its outputs. For rules of
    graph-carrying primitives. *)
val lower_graph : ctx -> Ir.t -> operand list -> operand list

(** e.g. ["%3"]. *)
val name : operand -> string

(** e.g. ["tensor<2x3xf64>"]. *)
val tensor_type : operand -> string
