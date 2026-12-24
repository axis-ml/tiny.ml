(** Float64 tensors. A scalar has shape [[||]]. A matrix with one
    element still has rank two. Arrays passed across this interface
    are copied, including shapes and Bigarrays. *)

type t = Tracer.value

(** {1 Construction} *)

val scalar : float -> t

(** [of_array ~shape data] copies flat row-major data. Dimensions must be
    nonnegative and their product must match the length of [data].
    Shape errors raise [Tiny.Error] and can be handled with [Tiny.catch]. *)
val of_array : shape:int array -> float array -> t

(** Like {!of_array}, defaulting to a vector when [shape] is omitted. *)
val array : ?shape:int array -> float array -> t

val full : int array -> float -> t
val zeros : int array -> t
val ones : int array -> t
val zeros_like : t -> t
val ones_like : t -> t
val arange : int -> t
val linspace : float -> float -> int -> t
val eye : int -> t

(** {1 Inspection}

    Shape, rank, size, dtype and description are available while tracing.
    Reading elements requires concrete data. *)

val shape : t -> int array
val rank : t -> int
val size : t -> int
val dtype : t -> Tracer.Aval.dtype
val describe : t -> string

(** Raises a type error unless the tensor has rank zero. *)
val to_float : t -> float

(** A fresh flat array in row-major order. *)
val to_array : t -> float array

val allclose : ?rtol:float -> ?atol:float -> t -> t -> bool
val to_string : t -> string
val pp : Format.formatter -> t -> unit

(** Both conversions copy. The expert tracer API offers shared storage. *)
val of_ndarray : Tracer.Ndarray.t -> t

val to_ndarray : t -> Tracer.Ndarray.t

(** {1 Differentiation} *)

(** [value_and_grad ~f x] calls [f] once and returns its scalar result
    and a gradient shaped like [x]. Only the argument is differentiated.
    A constant result gives a zero gradient. A non-scalar result raises
    a type error. *)
val value_and_grad : f:(t -> t) -> t -> t * t

(** {1 Arithmetic}

    Binary operations broadcast matching or size-one trailing dimensions.
    Incompatible shapes raise a type error. *)

val add : t -> t -> t
val sub : t -> t -> t
val mul : t -> t -> t
val scale : t -> by:float -> t
val div : t -> t -> t
val maximum : t -> t -> t
val minimum : t -> t -> t
val neg : t -> t
val sin : t -> t
val cos : t -> t
val exp : t -> t

(** Natural log. *)
val log : t -> t

val sqrt : t -> t

(** [x ** n] for an int [n], by repeated multiplication. *)
val integer_pow : exponent:int -> t -> t

(** [x ** p]; uses {!integer_pow} when [p] is a small integer, else
    [exp (p * log x)]. *)
val pow : exponent:float -> t -> t

val square : t -> t
val abs : t -> t

(** [max x 0]. *)
val relu : t -> t

(** Sigmoid: [1 / (1 + exp (-x))]. *)
val logistic : t -> t

val tanh : t -> t
val tan : t -> t
val sinh : t -> t
val cosh : t -> t
val asinh : t -> t
val acosh : t -> t
val atanh : t -> t

(** {1 Comparisons}

    1.0 where true, 0.0 elsewhere. Their derivative is zero. *)

val greater : t -> t -> t
val less : t -> t -> t
val greater_equal : t -> t -> t
val less_equal : t -> t -> t
val equal : t -> t -> t
val not_equal : t -> t -> t

(** [select p a b]: [a] where [p > 0], else [b]. Elementwise [if]. *)
val select : t -> t -> t -> t

(** {1 Reductions}

    [axes] default to all; [keepdims] (default [false]) keeps them as size 1. *)

(** e.g. [reduce_sum ~axes:[0]] sums each column of a matrix. *)
val reduce_sum : ?axes:int list -> ?keepdims:bool -> t -> t

val reduce_max : ?axes:int list -> ?keepdims:bool -> t -> t
val reduce_min : ?axes:int list -> ?keepdims:bool -> t -> t
val mean : ?axes:int list -> ?keepdims:bool -> t -> t

(** {1 Shapes}

    Negative axes count from the end. *)

(** Same data, new shape (same number of elements). *)
val reshape : shape:int array -> t -> t

(** Inserts size-1 dims at [axes]. *)
val expand_dims : axes:int list -> t -> t

(** Removes size-1 dims at [axes] (default: all of them). *)
val squeeze : ?axes:int list -> t -> t

(** [perm] defaults to reversing the dims (matrix transpose). *)
val transpose : ?perm:int array -> t -> t

(** Inserts dims at [axes]. *)
val broadcast : shape:int array -> axes:int list -> t -> t

(** NumPy's [broadcast_to]: pads leading dims and repeats size-1 dims. *)
val broadcast_to : shape:int array -> t -> t

(** Joins along an existing [axis] (default 0). *)
val concatenate : ?axis:int -> t list -> t

(** From [start] to [stop] (exclusive); negative from the end. *)
val slice : ?axis:int -> start:int -> stop:int -> t -> t

(** Joins along a new [axis] (default 0): [n] arrays of shape [s] give
    [n :: s]. *)
val stack : ?axis:int -> t list -> t

(** {1 Linear algebra} *)

(** Rank 1 or 2: vector dot, matrix-vector or matrix-matrix. *)
val dot : t -> t -> t

(** General tensor contraction; negative axes count from the end,
    [batch] defaults to [([], [])]. Output dims are [batch], free [lhs]
    dims, then free [rhs] dims. *)
val dot_general
  :  contracting:int list * int list
  -> ?batch:int list * int list
  -> t
  -> t
  -> t

(** [matmul x w] maps [[m; k]] and [[k; n]] to [[m; n]]. Vectors are
    also accepted. Leading batch dimensions broadcast. Scalar operands
    and incompatible shapes raise a type error naming both shapes. *)
val matmul : t -> t -> t

(** Local arithmetic syntax, e.g. [Tensor.(x * y + z)]. *)
module Infix : sig
  val ( + ) : t -> t -> t
  val ( - ) : t -> t -> t
  val ( * ) : t -> t -> t
  val ( / ) : t -> t -> t
  val ( ~- ) : t -> t
  val ( ** ) : t -> float -> t
  val ( > ) : t -> t -> t
  val ( < ) : t -> t -> t
  val ( >= ) : t -> t -> t
  val ( <= ) : t -> t -> t
end

include module type of Infix
