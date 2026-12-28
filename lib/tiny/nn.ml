(* Layers. A layer is a forward function; its params live in
   Param cells, so grad, jit and optimizers find them without being told. *)

open Tracer

type t = value -> value

let is_training = Mode.is_training
let eval = Mode.eval
let log_softmax = Functional.log_softmax
let softmax = Functional.softmax
let one_hot = Functional.one_hot
let cross_entropy = Loss.cross_entropy
let mse = Loss.mse
let binary_cross_entropy_with_logits = Loss.binary_cross_entropy_with_logits
let accuracy = Functional.accuracy

let linear ?(bias = true) in_dim out_dim =
  if in_dim <= 0 || out_dim <= 0
  then invalid_arg "Nn.linear: expected positive dimensions";
  let bound = 1. /. sqrt (float in_dim) in
  let init shape = Rng.uniform ~low:(-.bound) ~high:bound shape |> Param.create in
  let b = if bias then Some (init [| out_dim |]) else None in
  let w = init [| in_dim; out_dim |] in
  fun x ->
    let y = Ops.matmul x (Param.get w) in
    match b with
    | Some b -> Ops.add y (Param.get b)
    | None -> y
;;

let relu = Ops.relu
let tanh = Ops.tanh
let sigmoid = Ops.logistic
let sequential layers x = List.fold_left (fun x layer -> layer x) x layers

let embedding_with_table vocab width =
  if vocab <= 0 || width <= 0 then invalid_arg "embedding: expected positive dimensions";
  let table = Param.create (Rng.normal ~std:0.02 [| vocab; width |]) in
  let lookup ids =
    let mask = one_hot ~classes:vocab ids in
    let valid = Ops.reduce_max ~axes:[ -1 ] ~keepdims:true mask in
    Ops.select valid (Ops.matmul mask (Param.get table)) (Ops.scalar Float.nan)
  in
  lookup, table
;;

let embedding vocab width = fst (embedding_with_table vocab width)

let layer_norm ?(eps = 1e-5) width =
  if width <= 0 || not (eps > 0.) then invalid_arg "layer_norm: invalid width or epsilon";
  let scale = Param.create (Ops.ones [| width |]) in
  let bias = Param.create (Ops.zeros [| width |]) in
  let average = Ops.mean ~axes:[ -1 ] ~keepdims:true in
  fun x ->
    let open Ops in
    if rank x = 0 || (shape x).(Stdlib.pred (rank x)) <> width
    then invalid_arg "layer_norm: wrong feature dimension";
    let centered = x - average x in
    let normalized = centered / sqrt (average (square centered) + scalar eps) in
    (normalized * Param.get scale) + Param.get bias
;;

let dropout ~p =
  if not (p >= 0. && p < 1.) then invalid_arg "dropout: expected 0 <= p < 1";
  fun x ->
    if p = 0. || not (is_training ())
    then x
    else
      let open Ops in
      let keep = greater_equal (Rng.uniform (shape x)) (scalar p) in
      select keep (x / scalar (1. -. p)) (scalar 0.)
;;

let self_attention ?(causal = false) ~heads width =
  if heads <= 0 || width <= 0 || width mod heads <> 0
  then invalid_arg "self_attention: heads must divide width";
  let depth = width / heads in
  let scale = Ops.scalar (1. /. sqrt (float depth)) in
  let query = linear width width in
  let key = linear width width in
  let value = linear width width in
  let project = linear width width in
  let swap = Ops.transpose ~perm:[| 0; 2; 1; 3 |] in
  fun x ->
    let batch, time =
      match Ops.shape x with
      | [| b; t; d |] when d = width && t > 0 -> b, t
      | _ -> invalid_arg "self_attention: expected [batch; time; width]"
    in
    let split x = swap (Ops.reshape ~shape:[| batch; time; heads; depth |] x) in
    let q = split (query x) in
    let k = Ops.transpose ~perm:[| 0; 1; 3; 2 |] (split (key x)) in
    let scores = Ops.mul (Ops.matmul q k) scale in
    let scores =
      if not causal
      then scores
      else (
        let positions = Ops.arange time in
        let mask = Ops.greater_equal (Ops.expand_dims ~axes:[ 1 ] positions) positions in
        Ops.select mask scores (Ops.scalar neg_infinity))
    in
    let context = Ops.matmul (softmax scores) (split (value x)) in
    project (Ops.reshape ~shape:(Ops.shape x) (swap context))
;;

let transformer_block ?(causal = false) ?(dropout_p = 0.) ~heads ~hidden width =
  if hidden <= 0 then invalid_arg "transformer_block: hidden must be positive";
  let drop = dropout ~p:dropout_p in
  let residual layer =
    let norm = layer_norm width in
    fun x -> Ops.add x (drop (layer (norm x)))
  in
  let attention = residual (self_attention ~causal ~heads width) in
  let feed_forward = sequential [ linear width hidden; relu; linear hidden width ] in
  sequential [ attention; residual feed_forward ]
;;
