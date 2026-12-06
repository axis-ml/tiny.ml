open Tracer
open Common

type layer =
  { w : value
  ; b : value
  }
[@@deriving tree]

type mlp =
  { hidden : layer
  ; out : layer
  }
[@@deriving tree]

let%ops dense { w; b } x = matmul x w +. b
let%ops predict net x = x |> dense net.hidden |> tanh |> dense net.out
let%ops loss net (x, y) = predict net x -. y |> square |> mean

let sgd_step data net =
  let grads = Ad.grad_tree ~wrt:mlp_tree (fun net -> loss net data) net in
  Tree.map2 mlp_tree [%ops fun p g -> p -. (0.1 *. g)] net grads
;;

let init ~hidden =
  let rng = Random.State.make [| 42 |] in
  let random shape =
    Ndarray.init shape (fun _ -> Random.State.float rng 2. -. 1.) |> Ops.of_ndarray
  in
  { hidden = { w = random [| 1; hidden |]; b = random [| hidden |] }
  ; out = { w = random [| hidden; 1 |]; b = Ops.zeros [| 1 |] }
  }
;;

(* Few digits: libm differs across platforms by an ulp, and 2000 steps of
   training amplify that into the 4th significant digit. *)
let log_loss ~loss i net =
  Printf.printf
    "  %-30s %.2g\n"
    (Printf.sprintf "loss at step %d" i)
    (Ops.to_float (loss net))
;;

let print_approx label v =
  Ops.to_array v
  |> Array.map (Printf.sprintf "%.3f")
  |> Array.to_list
  |> String.concat " "
  |> Printf.printf "  %-30s [%s]\n" label
;;

let train ~steps ~log_every ~step ~loss net0 =
  Seq.iterate step net0
  |> Seq.take (steps + 1)
  |> Seq.fold_lefti
       (fun _ i net ->
          if i < steps && i mod log_every = 0 then log_loss ~loss i net;
          net)
       net0
;;

let flat v = Ops.reshape ~shape:[| Ops.size v |] v

let run () =
  let x = Ops.linspace (-3.) 3. 32 |> Ops.reshape ~shape:[| 32; 1 |] in
  let data = x, Ops.sin x in
  let step =
    Compile.compile_tree
      ~backend:Compile.jit
      ~input:mlp_tree
      ~output:mlp_tree
      (sgd_step data)
  in
  title "training";
  let net =
    train
      ~steps:2001
      ~log_every:400
      ~step
      ~loss:(fun net -> loss net data)
      (init ~hidden:16)
  in
  title "the network against sin";
  let probe = Ops.array ~shape:[| 4; 1 |] [| -2.; -0.5; 1.; 2.5 |] in
  flat probe |> print "x";
  predict net probe |> print_approx "predict";
  Ops.sin probe |> print_approx "sin x"
;;

let example =
  { name = "training"; summary = "fit an MLP to sin x with grad and jit"; run }
;;
