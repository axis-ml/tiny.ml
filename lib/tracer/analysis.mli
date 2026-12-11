open Staging

(** Static cost and memory analysis of an {!Ir.t} graph.

    {[
      let g = Ir.make f x in
      print_endline (Analysis.to_string (Analysis.analyze g))
    ]} *)

type stats =
  { eqns : int
    (** Total primitive equations (including sub-graphs of [Call], [Cond], [While]). *)
  ; flops : int
    (** Estimated floating-point operations (one iteration for [While], max branch for [Cond]). *)
  ; bytes_moved : int (** Total bytes read and written if every equation runs unfused. *)
  ; peak_memory : int
    (** Peak live bytes across the graph's topological order (inputs + live intermediates + outputs). *)
  ; memory_lower_bound : int
    (** Lower bound on peak bytes: at least live inputs, outputs, and the largest single equation footprint. *)
  }

(** Byte size of an abstract value (8 bytes per [F64] element). *)
val aval_bytes : Common.Aval.t -> int

(** Peak live memory (in bytes) when executing [g] sequentially in its equation
    order, freeing each non-output variable immediately after its last use. *)
val peak_memory : Ir.t -> int

(** Theoretical lower bound (in bytes) on peak memory for any topological order
    of [g] without rematerialization. *)
val memory_lower_bound : Ir.t -> int

(** Estimated FLOPs of [g]. *)
val flops : Ir.t -> int

(** Full summary of [g]. *)
val analyze : Ir.t -> stats

(** Human-readable one-line summary of {!stats}. *)
val to_string : stats -> string
