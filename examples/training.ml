open Tiny
open Common

(* Few digits: libm differs across platforms by an ulp, and 2000 steps of
   training amplify that into the 4th significant digit. *)
let log_loss i loss =
  Printf.printf
    "  %-30s %.2g\n"
    (Printf.sprintf "loss at step %d" i)
    (Tensor.to_float loss)
;;

let print_approx label v =
  Tensor.to_array v
  |> Array.map (Printf.sprintf "%.3f")
  |> Array.to_list
  |> String.concat " "
  |> Printf.printf "  %-30s [%s]\n" label
;;

let flat v = Tensor.reshape ~shape:[| Tensor.size v |] v

let run () =
  Random.seed 42;
  let model = Nn.sequential [ Nn.linear 1 16; Nn.tanh; Nn.linear 16 1 ] in
  let opt = Optim.sgd ~lr:0.1 () in
  let x = Tensor.linspace (-3.) 3. 32 |> Tensor.reshape ~shape:[| 32; 1 |] in
  let y = Tensor.sin x in
  let step = train_with_metrics opt (fun (x, y) -> Nn.mse (model x) y, []) in
  title "training";
  for i = 0 to 2000 do
    let loss, _ = step (x, y) in
    if i mod 400 = 0 then log_loss i loss
  done;
  title "the network against sin";
  let probe = Tensor.array ~shape:[| 4; 1 |] [| -2.; -0.5; 1.; 2.5 |] in
  flat probe |> print "x";
  model probe |> print_approx "predict";
  Tensor.sin probe |> print_approx "sin x"
;;

let example =
  { name = "training"; summary = "fit an MLP to sin x with grad and jit"; run }
;;
