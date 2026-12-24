type t = Tracer.value

module Ops = Tracer.Ops
include Ops

let of_array ~shape data = Ops.array ~shape data
let scale x ~by = Ops.mul x (Ops.scalar by)
let value_and_grad ~f x = Tracer.Ad.value_and_grad f x

(* Mutable buffers only cross the public boundary by copy. *)

let copy a =
  let open Bigarray in
  let result = Genarray.create float64 c_layout (Genarray.dims a) in
  Genarray.blit a result;
  result
;;

let of_ndarray a = Ops.of_ndarray (copy a)
let to_ndarray x = copy (Ops.to_ndarray x)
let shape x = Array.copy (Ops.shape x)

(* A staged operation may retain its shape or permutation in a cached graph. *)
let reshape ~shape x = Ops.reshape ~shape:(Array.copy shape) x
let transpose ?perm x = Ops.transpose ?perm:(Option.map Array.copy perm) x
let broadcast ~shape ~axes x = Ops.broadcast ~shape:(Array.copy shape) ~axes x
let broadcast_to ~shape x = Ops.broadcast_to ~shape:(Array.copy shape) x
