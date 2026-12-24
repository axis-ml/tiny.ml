(* Pure 2-layer MLP model, loss, and first-class-module optimizers. *)

open Tracer

let input_dim = 784
let num_classes = 10

type layer =
  { w : value
  ; b : value
  }
[@@deriving tree]

type mlp =
  { l1 : layer
  ; l2 : layer
  }
[@@deriving tree]

type batch =
  { x : value
  ; y : value
  }
[@@deriving tree]

let%ops dense { w; b } x = matmul x w +. b
let%ops predict net x = x |> dense net.l1 |> relu |> dense net.l2

let log_softmax logits =
  let m = Ops.reduce_max ~axes:[ 1 ] ~keepdims:true logits in
  let shifted = Ops.(logits - m) in
  Ops.(shifted - log (reduce_sum ~axes:[ 1 ] ~keepdims:true (exp shifted)))
;;

let%ops cross_entropy net b =
  -.(b.y *. log_softmax (predict net b.x) |> reduce_sum ~axes:[ 1 ] |> mean)
;;

let rand_normal rng =
  let u1 = max 1e-12 (Random.State.float rng 1.0) in
  let u2 = Random.State.float rng 1.0 in
  sqrt (-2.0 *. log u1) *. cos (2.0 *. Float.pi *. u2)
;;

let init_mlp ~rng ~hidden =
  let kaiming fan_in shape =
    let scale = sqrt (2.0 /. float fan_in) in
    Ndarray.init shape (fun _ -> scale *. rand_normal rng) |> Ops.of_ndarray
  in
  { l1 = { w = kaiming input_dim [| input_dim; hidden |]; b = Ops.zeros [| hidden |] }
  ; l2 = { w = kaiming hidden [| hidden; num_classes |]; b = Ops.zeros [| num_classes |] }
  }
;;

module type OPTIMIZER = sig
  type state

  val name : string
  val state_tree : state Tree.t
  val init : mlp -> state
  val params : state -> mlp
  val update : state -> mlp -> state
end

let sgd ~lr : (module OPTIMIZER) =
  (module struct
    type state = mlp

    let name = "sgd"
    let state_tree = mlp_tree
    let init p = p
    let params p = p

    let update p grads =
      let lr_v = Ops.scalar lr in
      Tree.map2 mlp_tree (fun w g -> Ops.(w - (lr_v * g))) p grads
    ;;
  end)
;;

type adam_state =
  { params : mlp
  ; m : mlp
  ; v : mlp
  ; b1t : value
  ; b2t : value
  }
[@@deriving tree]

let adam ?(beta1 = 0.9) ?(beta2 = 0.999) ?(eps = 1e-8) lr : (module OPTIMIZER) =
  (module struct
    type state = adam_state

    let name = "adam"
    let state_tree = adam_state_tree

    let init params =
      let zeros = Tree.map mlp_tree Ops.zeros_like params in
      { params; m = zeros; v = zeros; b1t = Ops.scalar 1.0; b2t = Ops.scalar 1.0 }
    ;;

    let params st = st.params

    let update st grads =
      let b1 = Ops.scalar beta1
      and b2 = Ops.scalar beta2
      and one_m_b1 = Ops.scalar (1.0 -. beta1)
      and one_m_b2 = Ops.scalar (1.0 -. beta2)
      and lr_v = Ops.scalar lr
      and eps_v = Ops.scalar eps
      and one = Ops.scalar 1.0 in
      let b1t = Ops.(st.b1t * b1) in
      let b2t = Ops.(st.b2t * b2) in
      let inv_bc1 = Ops.(one / (one - b1t)) in
      let inv_bc2 = Ops.(one / (one - b2t)) in
      let m =
        Tree.map2 mlp_tree (fun m g -> Ops.((b1 * m) + (one_m_b1 * g))) st.m grads
      in
      let v =
        Tree.map2 mlp_tree (fun v g -> Ops.((b2 * v) + (one_m_b2 * square g))) st.v grads
      in
      let step_delta m v = Ops.(lr_v * (m * inv_bc1) / (sqrt (v * inv_bc2) + eps_v)) in
      let delta = Tree.map2 mlp_tree step_delta m v in
      let params = Tree.map2 mlp_tree Ops.sub st.params delta in
      { params; m; v; b1t; b2t }
    ;;
  end)
;;

let step (type s) (module Opt : OPTIMIZER with type state = s) (st, batch) =
  let loss, grads =
    Ad.value_and_grad_tree ~wrt:mlp_tree (fun p -> cross_entropy p batch) (Opt.params st)
  in
  Opt.update st grads, loss
;;
