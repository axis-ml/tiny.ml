(** tiny.ml: tensors, autodiff and compilation, torch-style.

    Model weights live in {!Param}s. {!value_and_grad} differentiates with
    respect to every param a function reads, {!Optim} updates them in place,
    and {!jit} compiles a whole training step, param updates included.

    {[
      open Tiny

      let model = Nn.sequential [ Nn.linear 784 128; Nn.relu; Nn.linear 128 10 ]
      let opt = Optim.adam ~lr:1e-3 ()

      let step =
        jit2 (fun x y ->
          let loss, grads =
            value_and_grad (fun () -> Nn.cross_entropy (Nn.forward model x) y)
          in
          Optim.step opt grads;
          loss)
    ]}

    The functional core underneath (pytrees, jvp/vjp, graphs, passes) is
    {!Expert.Tracer}. *)

module Backends := Backend

(** A float64 array, or a tracer standing for one inside a transformation. *)
type tensor = Tracer.value

exception Error of Tracer.error

val error_to_string : Tracer.error -> string

(** NumPy-like ops. Binary ops broadcast; comparisons give 1.0/0.0. Infix
    arithmetic with a local open: [Tensor.(a + (b * c))]. *)
module Tensor : sig
  type t = tensor

  include module type of Tracer.Ops with type value := tensor
end

(** A mutable tensor: a weight, or optimizer state. *)
module Param : sig
  type t

  (** Takes a copy of a concrete tensor. *)
  val create : tensor -> t

  (** The current value. Inside {!value_and_grad} or {!jit}, a tracer. *)
  val get : t -> tensor

  (** Inside {!jit}, the write happens after the compiled call returns. *)
  val set : t -> tensor -> unit

  val shape : t -> int array
end

(** Gradients by param. *)
module Grads : sig
  type t

  (** Raises [Invalid_argument] if the function did not read the param. *)
  val get : t -> Param.t -> tensor

  val find : t -> Param.t -> tensor option
  val to_list : t -> (Param.t * tensor) list
end

(** {1 Transformations} *)

(** [value_and_grad f] is [f ()] and its gradient with respect to each param
    [f] reads. [f] returns a scalar and must not {!Param.set}. *)
val value_and_grad : (unit -> tensor) -> tensor * Grads.t

(** Gradient of a scalar function of one tensor. *)
val grad : (tensor -> tensor) -> tensor -> tensor

(** Maps [f] over axis [in_axis] (default 0) of its input. *)
val vmap : ?in_axis:int -> ?out_axis:int -> (tensor -> tensor) -> tensor -> tensor

(** Where {!jit} runs graphs. *)
module Backend : sig
  type t = Tracer.Compile.backend

  (** XLA if [$TINY_ML_PJRT_PLUGIN] names a PJRT plugin, else {!interpreted}. *)
  val default : unit -> t

  (** No compilation: runs the function each call. *)
  val eager : t

  (** Traces once per input shape, optimizes the graph and interprets it. *)
  val interpreted : t

  (** XLA through the PJRT plugin at this path. *)
  val xla : string -> t
end

(** [jit f] traces [f] once per input shape and compiles it. Params [f]
    reads are inputs of the compiled graph, and params it sets are outputs,
    written back after each call. Keep the result to reuse its cache.
    [backend] defaults to {!Backend.default}. *)
val jit : ?backend:Backend.t -> (tensor -> tensor) -> tensor -> tensor

val jit2
  :  ?backend:Backend.t
  -> (tensor -> tensor -> tensor)
  -> tensor
  -> tensor
  -> tensor

val jit3
  :  ?backend:Backend.t
  -> (tensor -> tensor -> tensor -> tensor)
  -> tensor
  -> tensor
  -> tensor
  -> tensor

(** Any number of inputs and outputs. *)
val jit_list
  :  ?backend:Backend.t
  -> (tensor list -> tensor list)
  -> tensor list
  -> tensor list

(** {1 Models and training} *)

(** One global generator; {!seed} it for reproducible runs. *)
module Random : sig
  val seed : int -> unit
  val uniform : ?low:float -> ?high:float -> int array -> tensor
  val normal : ?mean:float -> ?std:float -> int array -> tensor

  (** A random order of [0 .. n-1]. *)
  val permutation : int -> int array
end

module Nn : sig
  (** A layer: a forward function whose weights are params. *)
  type t

  val of_fn : (tensor -> tensor) -> t
  val forward : t -> tensor -> tensor

  (** [x @ w + b], initialized like torch. *)
  module Linear : sig
    type t

    val create : ?bias:bool -> int -> int -> t
    val forward : t -> tensor -> tensor
  end

  val linear : ?bias:bool -> int -> int -> t
  val relu : t
  val tanh : t
  val sigmoid : t

  (** Applies the layers in order. *)
  val sequential : t list -> t

  (** {2 Functions} *)

  val log_softmax : ?axis:int -> tensor -> tensor
  val softmax : ?axis:int -> tensor -> tensor

  (** Class indices (as floats) of shape [s] to one-hot rows [s @ [classes]]. *)
  val one_hot : classes:int -> tensor -> tensor

  (** Mean over the batch; [labels] are class indices. *)
  val cross_entropy : tensor -> tensor -> tensor

  val mse : tensor -> tensor -> tensor

  (** Fraction of correct predictions. The lowest class index wins ties
      for the largest logit along the last axis. *)
  val accuracy : tensor -> tensor -> tensor
end

module Optim : sig
  type t

  val sgd : ?momentum:float -> lr:float -> unit -> t
  val adam : ?beta1:float -> ?beta2:float -> ?eps:float -> lr:float -> unit -> t

  (** Updates each param in the grads. *)
  val step : t -> Grads.t -> unit
end

module Data : sig
  (** Mini-batches of rows of [(x, y)], in order or shuffled with
      {!Random}. The last batch is smaller unless [drop_last]. *)
  val batches
    :  ?shuffle:bool
    -> ?drop_last:bool
    -> size:int
    -> tensor * tensor
    -> (tensor * tensor) Seq.t
end

module Datasets : sig
  (** [(train, test)]: images [[n; 784]] in [[0, 1]] and labels [[n]], from
      the IDX files in [dir] (default ["data/mnist"]). With [download], fetches
      missing files with curl. *)
  val mnist
    :  ?dir:string
    -> ?download:bool
    -> unit
    -> (tensor * tensor) * (tensor * tensor)
end

(** The layers underneath. *)
module Expert : sig
  (** Functional, JAX-style: pytrees, jvp/vjp, graphs, passes, vmap. *)
  module Tracer = Tracer

  module Stablehlo = Backends.Stablehlo
  module Xla = Backends.Xla
  module Pjrt = Pjrt
end
