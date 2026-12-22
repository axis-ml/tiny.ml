(* One global generator, like torch.manual_seed. *)

open Tracer

let state = ref (Stdlib.Random.State.make [| 0 |])
let seed n = state := Stdlib.Random.State.make [| n |]

let uniform ?(low = 0.) ?(high = 1.) shape =
  Ndarray.init shape (fun _ -> low +. Stdlib.Random.State.float !state (high -. low))
  |> Ops.of_ndarray
;;

let normal ?(mean = 0.) ?(std = 1.) shape =
  let sample _ =
    let u1 = Float.max 1e-12 (Stdlib.Random.State.float !state 1.) in
    let u2 = Stdlib.Random.State.float !state 1. in
    mean +. (std *. sqrt (-2. *. log u1) *. cos (2. *. Float.pi *. u2))
  in
  Ndarray.init shape sample |> Ops.of_ndarray
;;

let permutation n =
  let a = Array.init n Fun.id in
  for i = n - 1 downto 1 do
    let j = Stdlib.Random.State.int !state (i + 1) in
    let t = a.(i) in
    a.(i) <- a.(j);
    a.(j) <- t
  done;
  a
;;
