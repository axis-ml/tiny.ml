(* Layers and losses. A layer is a forward function; its params live in
   Param cells, so grad, jit and optimizers find them without being told. *)

open Tracer

type t = value -> value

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

let log_softmax ?(axis = -1) x =
  let shifted = Ops.(x - reduce_max ~axes:[ axis ] ~keepdims:true x) in
  Ops.(shifted - log (reduce_sum ~axes:[ axis ] ~keepdims:true (exp shifted)))
;;

let softmax ?axis x = Ops.exp (log_softmax ?axis x)

let one_hot ~classes labels =
  let open Ops in
  let labels = expand_dims ~axes:[ -1 ] labels in
  (* Ops.equal uses two ordered comparisons, both false for NaN. *)
  select
    (less labels (scalar (float classes)))
    (equal labels (arange classes))
    (scalar 0.)
;;

let check_shape name expected actual =
  if expected <> actual
  then
    Printf.ksprintf
      invalid_arg
      "%s: expected shape %s, got %s"
      name
      (Expert.Shape.to_string expected)
      (Expert.Shape.to_string actual)
;;

let classification_targets logits labels =
  let shape = Ops.shape logits in
  let axis = Array.length shape - 1 in
  if axis < 0 || Array.exists (( = ) 0) shape
  then invalid_arg "expected nonempty logits with a final class axis";
  check_shape "classification labels" (Array.sub shape 0 axis) (Ops.shape labels);
  let n = shape.(axis) in
  let mask = one_hot ~classes:n labels in
  (* A label matches exactly one class or none. Keep this check in the graph. *)
  let valid = Ops.reduce_max ~axes:[ -1 ] mask in
  n, mask, valid
;;

let cross_entropy logits labels =
  let _, mask, valid = classification_targets logits labels in
  let open Ops in
  (* Multiplying by a zero mask would turn an ignored -infinity into NaN. *)
  let selected = select mask (log_softmax logits) (scalar 0.) in
  let picked = reduce_sum ~axes:[ -1 ] selected in
  neg (mean (select valid picked (scalar Float.nan)))
;;

let mse pred target =
  check_shape "Nn.mse target" (Ops.shape pred) (Ops.shape target);
  Ops.(mean (square (pred - target)))
;;

let accuracy logits labels =
  let n, _, valid = classification_targets logits labels in
  let open Ops in
  let top = reduce_max ~axes:[ -1 ] ~keepdims:true logits in
  (* Mask non-maxima with an index larger than every valid class. *)
  let indices = select (equal logits top) (arange n) (scalar (float n)) in
  let predicted = reduce_min ~axes:[ -1 ] indices in
  mean (select valid (equal predicted labels) (scalar Float.nan))
;;

let binary_cross_entropy_with_logits ?(reduction = `Mean) logits target =
  let open Ops in
  check_shape "Nn.binary_cross_entropy_with_logits target" (shape logits) (shape target);
  let shift = relu logits in
  let softplus = shift + log (exp (neg shift) + exp (logits - shift)) in
  let loss = softplus - (target * logits) in
  match reduction with
  | `Sum -> reduce_sum loss
  | `Mean -> mean loss
;;

let embedding vocab width =
  if vocab <= 0 || width <= 0 then invalid_arg "embedding: expected positive dimensions";
  let table = Param.create (Rng.normal ~std:0.02 [| vocab; width |]) in
  fun ids ->
    let mask = one_hot ~classes:vocab ids in
    let valid = Ops.reduce_max ~axes:[ -1 ] ~keepdims:true mask in
    Ops.select valid (Ops.matmul mask (Param.get table)) (Ops.scalar Float.nan)
;;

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

let dropout ~training ~p x =
  if not (p >= 0. && p < 1.) then invalid_arg "dropout: expected 0 <= p < 1";
  if (not training) || p = 0.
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
  let norm1 = layer_norm width in
  let attention = self_attention ~causal ~heads width in
  let norm2 = layer_norm width in
  let feed_forward = sequential [ linear width hidden; relu; linear hidden width ] in
  fun ~training x ->
    let residual norm layer x =
      let y = layer (norm x) |> dropout ~training ~p:dropout_p in
      Ops.add x y
    in
    x |> residual norm1 attention |> residual norm2 feed_forward
;;
