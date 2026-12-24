module Backends = Backend
module Tensor = Tensor

type tensor = Tensor.t

type error = Tracer.error =
  | Type_error of string
  | Escaped_tracer of string
  | Concretization_error of string
  | Missing_rule of string

exception Error = Tracer.Error

let catch = Tracer.catch
let error_to_string = Tracer.error_to_string

module Param = Param
module Grads = Param.Grads

let value_and_grad = Param.value_and_grad
let value_and_grad_aux = Param.value_and_grad_aux
let grad = Tracer.Ad.grad
let vmap = Tracer.Vmap.vmap

module Backend = struct
  type t = Tracer.Compile.backend

  let default () = Lazy.force Jit.default_backend
  let eager = Tracer.Compile.eager
  let interpreted = Tracer.Pass.jit
  let xla plugin = Backends.Xla.backend (Pjrt.load plugin)
end

module Tree = Tracer.Tree

let jit = Jit.jit
let jit_tree = Jit.jit_tree

module Random = Rng
module Nn = Nn
module Optim = Optim

let train_batch ?backend ~metrics opt objective =
  jit_tree
    ?backend
    ~input:Tree.(pair value value)
    ~output:Tree.(pair value metrics)
    (fun batch -> Optim.minimize_aux ~aux:metrics opt (fun () -> objective batch))
;;

let train ?backend = train_batch ?backend ~metrics:Tree.value

let train_with_metrics ?backend =
  train_batch ?backend ~metrics:Tree.(list (pair static_string value))
;;

module Data = Data
module Datasets = Datasets

module Expert = struct
  module Tracer = Tracer
  module Stablehlo = Backends.Stablehlo
  module Xla = Backends.Xla
  module Pjrt = Pjrt
end
