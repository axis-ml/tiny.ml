(** Eager tensor operations, automatic differentiation and optional compilation.

    {[
      open Tiny

      let w = Param.create (Tensor.scalar 1.)
      let opt = Optim.sgd ~lr:0.125 ()

      let step (x, target) =
        let loss, grads =
          value_and_grad (fun () -> Loss.mse (Tensor.mul x (Param.get w)) target)
        in
        Optim.step opt grads;
        loss
    ]}

    Calling [step (Tensor.scalar 2., Tensor.scalar 4.)] returns the loss
    [4.] and changes [w] to [2.]. Calling it again returns [0.].
    For explicit tensor arguments see {!Tensor.value_and_grad}. *)

module Backends := Backend
module Tensor = Tensor

type tensor = Tensor.t

(** {1 Errors} *)

type error = Tracer.error =
  | Type_error of string
  | Escaped_tracer of string
  | Concretization_error of string
  | Missing_rule of string

exception Error of error

(** [catch f] returns [Ok (f ())] or [Error e] for [Tiny.Error e].
    Other exceptions, including [Invalid_argument] for invalid layer or
    optimizer settings, propagate unchanged. *)
val catch : (unit -> 'a) -> ('a, error) result

val error_to_string : error -> string

(** {1 Parameters and gradients} *)

(** A mutable tensor: a weight, or optimizer state. *)
module Param : sig
  type t

  (** Takes a copy of a concrete tensor. *)
  val create : tensor -> t

  (** The current value. It may be a tracer during differentiation or compilation. *)
  val get : t -> tensor

  (** Replace the value immediately in eager code. A compiled call buffers
      writes, sees its own writes and commits them on successful return.
      Storing a tracer outside a compiled call raises [Invalid_argument]
      and leaves the parameter unchanged. *)
  val set : t -> tensor -> unit

  val shape : t -> int array

  (** [collect (fun () -> model sample)] traces one forward pass and returns
      the parameters it reads in first-use order. Shared weights occur once.
      Use a representative input for each branch you need. The trace rejects
      writes and leaves the random generator unchanged. *)
  val collect : (unit -> 'a) -> t list
end

(** Gradients by param. *)
module Grads : sig
  type t

  (** Raises [Invalid_argument] if the gradient is absent. *)
  val get : t -> Param.t -> tensor

  val find : t -> Param.t -> tensor option
  val to_list : t -> (Param.t * tensor) list

  (** Rejects duplicate parameters and mismatched shapes. *)
  val of_list : (Param.t * tensor) list -> t

  (** Transform each gradient, preserving its shape. *)
  val map : t -> f:(Param.t -> tensor -> tensor) -> t

  (** Keep only parameters satisfying [f]. Omitted parameters and their
      optimizer state stay unchanged during {!Optim.step}. *)
  val filter : t -> f:(Param.t -> bool) -> t

  (** Sum gradients by parameter identity. Missing gradients count as zero. *)
  val add : t -> t -> t
end

(** {1 Transformations} *)

module Tree = Tracer.Tree

(** Differentiate only the scalar loss and return metrics from the same draw. *)
val value_and_grad_aux : aux:'a Tree.t -> (unit -> tensor * 'a) -> (tensor * 'a) * Grads.t

(** [value_and_grad f] discovers the parameters read by [f] and then
    differentiates its scalar result. Both passes call [f]. Keep it free
    of side effects. {!Param.set} is rejected. The parameters stay unchanged
    until the caller applies an update, for example with {!Optim.step}. *)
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

(** [jit f] discovers parameters before tracing [f] for compilation.
    Both passes execute [f]. Changes to input or parameter shapes can
    trigger rediscovery. Training and evaluation cache separate graphs.
    {!Backend.eager} skips both passes. Params [f]
    reads are inputs of the compiled graph, and params it sets are outputs,
    written back after each call. Keep the result to reuse its cache.
    [backend] defaults to {!Backend.default}. *)
val jit : ?backend:Backend.t -> (tensor -> tensor) -> tensor -> tensor

(** Like {!jit} for structured inputs and outputs. Use [Tree.value] for
    a tensor, [Tree.(pair value value)] for a batch of images and labels,
    or [Tree.(list value)] for a variable number of tensors. Each input
    structure has its own cache entries. *)
val jit_tree
  :  ?backend:Backend.t
  -> input:'a Tree.t
  -> output:'b Tree.t
  -> ('a -> 'b)
  -> 'a
  -> 'b

(** {1 Models and training} *)

(** One global generator. Use {!Random.seed} for reproducible runs. *)
module Random : sig
  (** Seed outside transformations. Under JIT, normal and uniform draws
      are sampled on the host once per call, in a fixed order per trace. *)
  val seed : int -> unit

  val uniform : ?low:float -> ?high:float -> int array -> tensor
  val normal : ?mean:float -> ?std:float -> int array -> tensor
  val normal_like : tensor -> tensor

  (** A random order of [0 .. n-1]. *)
  val permutation : int -> int array
end

(** Scalar training objectives. *)
module Loss : sig
  (** Mean negative log probability of the target classes. Logits have
      shape [s @ [classes]] and labels have shape [s]. Empty logits or
      incompatible shapes raise [Invalid_argument]. Concrete labels must be
      integers in the range 0 to [classes - 1] or [Invalid_argument] is raised.
      Invalid dynamic labels under JIT produce NaN. *)
  val cross_entropy : tensor -> tensor -> tensor

  (** Bernoulli loss from logits. Defaults to the mean over all elements. *)
  val binary_cross_entropy_with_logits
    :  ?reduction:[ `Sum | `Mean ]
    -> tensor
    -> tensor
    -> tensor

  (** Mean squared difference over all elements. Predictions and targets
      must have identical shapes or [Invalid_argument] is raised. *)
  val mse : tensor -> tensor -> tensor
end

module Nn : sig
  (** A layer: a forward function whose weights are params. *)
  type t = tensor -> tensor

  (** [linear input_dim output_dim] allocates a layer once. Both
      dimensions must be positive. The last input axis holds features. *)
  val linear : ?bias:bool -> int -> int -> t

  val relu : t
  val tanh : t
  val sigmoid : t

  (** Applies the layers in order. *)
  val sequential : t list -> t

  (** Layers run in training mode by default. [eval (fun () -> model x)]
      disables dropout for the duration of the call, including nested layers.
      The previous mode is restored even if the call raises. *)
  val eval : (unit -> 'a) -> 'a

  val is_training : unit -> bool

  (** [embedding vocab_size width] learns a table for integer token IDs via one-hot projection
      for small vocabularies. Appends a feature axis. Invalid IDs raise
      [Invalid_argument] when concrete and give NaN when traced. *)
  val embedding : int -> int -> t

  (** Returns the lookup and its [vocab_size; width] parameter. For tied
      output weights use [Tensor.matmul x (Tensor.transpose (Param.get table))]. *)
  val embedding_with_table : int -> int -> t * Param.t

  (** Normalize the last dimension with learned scale and bias. *)
  val layer_norm : ?eps:float -> int -> t

  (** Multi-head self-attention on [batch, time, width]. With [causal],
      each position can see itself and earlier positions only. *)
  val self_attention : ?causal:bool -> heads:int -> int -> t

  (** Inverted dropout during training and identity inside {!eval}. *)
  val dropout : p:float -> t

  (** Pre-normalized attention and ReLU feed-forward layers with residual
      dropout. Can be used directly in {!sequential}. *)
  val transformer_block
    :  ?causal:bool
    -> ?dropout_p:float
    -> heads:int
    -> hidden:int
    -> int
    -> t

  (** {2 Functions} *)

  val log_softmax : ?axis:int -> tensor -> tensor
  val softmax : ?axis:int -> tensor -> tensor

  (** Class indices (as floats) of shape [s] to one-hot rows [s @ [classes]].
      Invalid concrete indices raise [Invalid_argument]. Invalid traced
      indices produce all-zero rows. *)
  val one_hot : classes:int -> tensor -> tensor

  (** Aliases for the functions in {!Loss}. *)
  include module type of Loss

  (** Fraction of correct predictions. The lowest class index wins ties
      for the largest logit along the last axis. Shapes and invalid labels
      follow the same rules as {!cross_entropy}. *)
  val accuracy : tensor -> tensor -> tensor
end

module Optim : sig
  type t

  (** Both optimizers accept [clip_norm], a positive upper bound on the
      combined L2 norm of all gradients before the update. *)
  val sgd : ?clip_norm:float -> ?momentum:float -> lr:float -> unit -> t

  (** [beta1] and [beta2] must be in the range [0 <= beta < 1].
      [eps] must be finite and positive. *)
  val adam
    :  ?clip_norm:float
    -> ?beta1:float
    -> ?beta2:float
    -> ?eps:float
    -> lr:float
    -> unit
    -> t

  (** Change the learning rate between steps without resetting optimizer
      state or recompiling. The rate must be finite and nonnegative. *)
  val set_lr : t -> float -> unit

  (** Apply one update and return the loss computed before the update. *)
  val minimize : t -> (unit -> tensor) -> tensor

  (** Evaluate an objective, update its parameters, and return the loss and
      auxiliary metrics computed before the update. *)
  val minimize_aux : aux:'a Tree.t -> t -> (unit -> tensor * 'a) -> tensor * 'a

  (** Updates each param in the grads. *)
  val step : t -> Grads.t -> unit
end

(** [train opt objective] compiles a step on paired inputs such as
    [(images, labels)]. The objective returns a scalar loss and a metric
    tensor. Each call applies one update using only the loss gradient and
    returns both pre-update values. Keep the step to reuse its cache. *)
val train
  :  ?backend:Backend.t
  -> Optim.t
  -> (tensor * tensor -> tensor * tensor)
  -> tensor * tensor
  -> tensor * tensor

(** Like {!train}, returning named metrics in the order supplied by the
    objective. Names are fixed at trace time. Use an empty list for a
    loss-only step. *)
val train_with_metrics
  :  ?backend:Backend.t
  -> Optim.t
  -> (tensor * tensor -> tensor * (string * tensor) list)
  -> tensor * tensor
  -> tensor * (string * tensor) list

(** Like {!train} with arbitrary batch and metric structures. For example,
    use [~input:Tree.(triple value value value)] for tokens, labels and a
    mask. Use [~metrics:Tree.unit] and return [(loss, ())] for loss alone. *)
val train_tree
  :  ?backend:Backend.t
  -> input:'a Tree.t
  -> metrics:'b Tree.t
  -> Optim.t
  -> ('a -> tensor * 'b)
  -> 'a
  -> tensor * 'b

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
