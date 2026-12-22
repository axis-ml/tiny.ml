module Params = Param
module Backends = Backend

type tensor = Tracer.value

exception Error = Tracer.Error

let error_to_string = Tracer.error_to_string

module Tensor = struct
  type t = tensor

  include Tracer.Ops
end

module Param = struct
  type t = Param.t

  let create = Param.create
  let get = Param.get
  let set = Param.set
  let shape = Param.shape
end

module Grads = Params.Grads

let value_and_grad = Params.value_and_grad
let grad f x = Tracer.Ad.grad f x
let vmap ?in_axis ?out_axis f x = Tracer.Vmap.vmap ?in_axis ?out_axis f x

module Backend = struct
  type t = Tracer.Compile.backend

  let default () = Lazy.force Jit.default_backend
  let eager = Tracer.Compile.eager
  let interpreted = Tracer.Pass.jit
  let xla plugin = Backends.Xla.backend (Pjrt.load plugin)
end

let jit = Jit.jit
let jit2 = Jit.jit2
let jit3 = Jit.jit3
let jit_list = Jit.jit_list

module Random = Rng
module Nn = Nn
module Optim = Optim
module Data = Data
module Datasets = Datasets

module Expert = struct
  module Tracer = Tracer
  module Stablehlo = Backends.Stablehlo
  module Xla = Backends.Xla
  module Pjrt = Pjrt
end
