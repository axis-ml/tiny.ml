(* Layers and losses. A layer is a forward function; its params live in
   Param cells, so grad, jit and optimizers find them without being told. *)

open Tracer

type t = { forward : value -> value }

let of_fn forward = { forward }
let forward m x = m.forward x

module Linear = struct
  type t =
    { w : Param.t
    ; b : Param.t option
    }

  (* torch's default init: U(-1/sqrt in_dim, 1/sqrt in_dim). *)
  let create ?(bias = true) in_dim out_dim =
    let bound = 1. /. sqrt (float in_dim) in
    let init shape = Rng.uniform ~low:(-.bound) ~high:bound shape |> Param.create in
    { w = init [| in_dim; out_dim |]
    ; b = (if bias then Some (init [| out_dim |]) else None)
    }
  ;;

  let forward l x =
    let y = Ops.matmul x (Param.get l.w) in
    match l.b with
    | Some b -> Ops.add y (Param.get b)
    | None -> y
  ;;
end

let linear ?bias in_dim out_dim =
  of_fn (Linear.forward (Linear.create ?bias in_dim out_dim))
;;

let relu = of_fn Ops.relu
let tanh = of_fn Ops.tanh
let sigmoid = of_fn Ops.logistic
let sequential layers = of_fn (fun x -> List.fold_left (fun x l -> l.forward x) x layers)

let log_softmax ?(axis = -1) x =
  let shifted = Ops.(x - reduce_max ~axes:[ axis ] ~keepdims:true x) in
  Ops.(shifted - log (reduce_sum ~axes:[ axis ] ~keepdims:true (exp shifted)))
;;

let softmax ?axis x = Ops.exp (log_softmax ?axis x)

let one_hot ~classes labels =
  Ops.equal (Ops.expand_dims ~axes:[ -1 ] labels) (Ops.arange classes)
;;

let classes logits = (Ops.shape logits).(Ops.rank logits - 1)

let cross_entropy logits labels =
  let picked =
    Ops.(
      reduce_sum
        ~axes:[ -1 ]
        (one_hot ~classes:(classes logits) labels * log_softmax logits))
  in
  Ops.neg (Ops.mean picked)
;;

let mse pred target = Ops.(mean (square (pred - target)))

let accuracy logits labels =
  let n = classes logits in
  let open Ops in
  let top = reduce_max ~axes:[ -1 ] ~keepdims:true logits in
  (* Mask non-maxima with an index larger than every valid class. *)
  let indices = select (equal logits top) (arange n) (scalar (float n)) in
  let predicted = reduce_min ~axes:[ -1 ] indices in
  mean (equal predicted labels)
;;
