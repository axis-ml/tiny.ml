(* Delayed copy. Each query token must recover the preceding digit.
   Every query looks identical, so a token-wise classifier cannot solve it. *)
open Tiny

let () = Random.seed 7
let vocab = 8
let width = 16
let tokens, table = Nn.embedding_with_table (vocab + 1) width
let positions = Nn.embedding 8 width

let encoder =
  Nn.sequential
    [ Nn.transformer_block ~causal:true ~dropout_p:0.1 ~heads:2 ~hidden:64 width
    ; Nn.layer_norm width
    ]
;;

let model ids =
  let shape = Tensor.shape ids in
  let batch, time = shape.(0), shape.(1) in
  let x = Tensor.add (tokens ids) (positions (Tensor.arange time)) in
  (* Each pair is [digit, query]. Score queries against the digit embeddings. *)
  let queries =
    encoder x
    |> Tensor.reshape ~shape:[| batch; time / 2; 2; width |]
    |> Tensor.slice ~axis:2 ~start:1 ~stop:2
    |> Tensor.squeeze ~axes:[ 2 ]
  in
  let digits = Tensor.slice ~start:0 ~stop:vocab (Param.get table) in
  Tensor.matmul queries (Tensor.transpose digits)
;;

let opt = Optim.adam ~clip_norm:1. ~lr:0.01 ()

let step =
  train opt (fun (ids, targets) ->
    let logits = model ids in
    Nn.cross_entropy logits targets, Nn.accuracy logits targets)
;;

let batch () =
  let digits = Array.init 32 (fun _ -> float (Stdlib.Random.int vocab)) in
  let ids =
    Array.init 64 (fun i -> if i mod 2 = 0 then digits.(i / 2) else float vocab)
  in
  Tensor.of_array ~shape:[| 8; 8 |] ids, Tensor.of_array ~shape:[| 8; 4 |] digits
;;

let () =
  Stdlib.Random.init 7;
  for i = 1 to 100 do
    if i = 81 then Optim.set_lr opt 0.001;
    let loss, acc = step (batch ()) in
    if i = 1 || i mod 20 = 0
    then
      Printf.printf
        "step %d  loss %.3f  accuracy %.1f%%\n%!"
        i
        (Tensor.to_float loss)
        (100. *. Tensor.to_float acc)
  done;
  let ids, targets = batch () in
  let logits = Nn.eval (fun () -> model ids) in
  Printf.printf
    "eval accuracy %.1f%%\n"
    (100. *. Tensor.to_float (Nn.accuracy logits targets))
;;
