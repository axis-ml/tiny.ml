open Tiny

let failures = ref 0

let check name ok =
  if ok
  then Printf.printf "ok   %s\n" name
  else (
    incr failures;
    Printf.printf "FAIL %s\n" name)
;;

let close ?(tol = 1e-10) name ~expected got =
  check name (Tensor.allclose ~rtol:tol ~atol:tol expected got)
;;

let raises name f =
  check
    name
    (match f () with
     | _ -> false
     | exception Invalid_argument _ -> true)
;;

let counting () =
  let traces = ref 0 in
  Expert.Tracer.Pass.jit_with ~on_trace:(fun _ -> incr traces), traces
;;

(* d/dw sum((x w)^2) = 2 x^T (x w). *)
let () =
  let w = Param.create (Tensor.array ~shape:[| 2; 1 |] [| 0.5; -1. |]) in
  let x = Tensor.array ~shape:[| 3; 2 |] [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  let f () = Tensor.(reduce_sum (square (matmul x (Param.get w)))) in
  let loss, grads = value_and_grad f in
  let xw = Tensor.matmul x (Param.get w) in
  close "value_and_grad: value" ~expected:(f ()) loss;
  close
    "value_and_grad: grad"
    ~expected:Tensor.(scalar 2. * matmul (transpose x) xw)
    (Grads.get grads w);
  let unused = Param.create (Tensor.scalar 1.) in
  check "grads only for params read" (Option.is_none (Grads.find grads unused));
  raises "Param.set inside value_and_grad" (fun () ->
    value_and_grad (fun () ->
      Param.set w (Param.get w);
      f ()))
;;

(* Trains a small model [steps] times; returns its weights and last loss. *)
let train ?backend ~make_opt ~steps () =
  Random.seed 7;
  let l1 = Nn.Linear.create 4 8
  and l2 = Nn.Linear.create 8 3 in
  let model =
    Nn.sequential
      [ Nn.of_fn (Nn.Linear.forward l1); Nn.tanh; Nn.of_fn (Nn.Linear.forward l2) ]
  in
  let opt = make_opt () in
  let step x y =
    let loss, grads =
      value_and_grad (fun () -> Nn.cross_entropy (Nn.forward model x) y)
    in
    Optim.step opt grads;
    loss
  in
  let step = Option.fold backend ~none:step ~some:(fun backend -> jit2 ~backend step) in
  let x = Random.normal [| 16; 4 |] in
  let y = Tensor.array (Array.init 16 (fun i -> float (i mod 3))) in
  let losses = List.init steps (fun _ -> step x y) in
  Nn.forward model x, losses
;;

let () =
  [ ("sgd", fun () -> Optim.sgd ~lr:0.1 ())
  ; ("sgd momentum", fun () -> Optim.sgd ~momentum:0.9 ~lr:0.05 ())
  ; ("adam", fun () -> Optim.adam ~lr:0.01 ())
  ]
  |> List.iter (fun (name, make_opt) ->
    let eager_out, eager_losses = train ~make_opt ~steps:20 () in
    let backend, traces = counting () in
    let jit_out, jit_losses = train ~backend ~make_opt ~steps:20 () in
    close (name ^ ": jit trains like eager") ~expected:eager_out jit_out;
    close
      (name ^ ": same last loss")
      ~expected:(List.nth eager_losses 19)
      (List.nth jit_losses 19);
    check
      (name ^ ": loss goes down")
      (Tensor.to_float (List.nth eager_losses 19) < Tensor.to_float (List.hd eager_losses));
    check (name ^ ": traced once") (!traces = 1))
;;

let () =
  let p = Param.create (Tensor.scalar 1.) in
  let backend, traces = counting () in
  let f = jit ~backend (fun x -> Tensor.(Param.get p * x)) in
  close "jit reads a param" ~expected:(Tensor.scalar 3.) (f (Tensor.scalar 3.));
  Param.set p (Tensor.scalar 2.);
  close "jit sees a set from outside" ~expected:(Tensor.scalar 6.) (f (Tensor.scalar 3.));
  ignore (f (Tensor.array [| 1.; 2. |]));
  check "retraces per input shape only" (!traces = 2)
;;

let () =
  Random.seed 0;
  let x = Tensor.reshape ~shape:[| 10; 2 |] (Tensor.arange 20) in
  let y = Tensor.arange 10 in
  let sizes =
    Data.batches ~size:4 (x, y)
    |> Seq.map (fun (x, _) -> (Tensor.shape x).(0))
    |> List.of_seq
  in
  check "batches" (sizes = [ 4; 4; 2 ]);
  check "batches ~drop_last" (Seq.length (Data.batches ~drop_last:true ~size:4 (x, y)) = 2);
  let xs, ys =
    Data.batches ~shuffle:true ~size:10 (x, y) |> Seq.uncons |> Option.get |> fst
  in
  (* Row i is [2i; 2i + 1] with label i. *)
  close
    "shuffled rows stay paired"
    ~expected:Tensor.((scalar 4. * ys) + scalar 1.)
    (Tensor.reduce_sum ~axes:[ 1 ] xs)
;;

let () =
  let logits = Tensor.array ~shape:[| 2; 3 |] [| 1.; 5.; 2.; 0.; 0.; 9. |] in
  close
    "accuracy"
    ~expected:(Tensor.scalar 0.5)
    (Nn.accuracy logits (Tensor.array [| 1.; 0. |]));
  let p = Nn.softmax logits in
  close
    "softmax rows sum to 1"
    ~expected:(Tensor.ones [| 2 |])
    (Tensor.reduce_sum ~axes:[ 1 ] p)
;;

let () =
  let check_ties name accuracy =
    close
      (name ^ ": uniform logits predict class zero")
      ~expected:(Tensor.scalar 0.5)
      (accuracy (Tensor.zeros [| 2; 2 |]) (Tensor.array [| 0.; 1. |]));
    let logits = Tensor.array ~shape:[| 2; 3 |] [| -3.; -1.; -1.; 5.; 0.; 5. |] in
    close
      (name ^ ": first maximum wins")
      ~expected:(Tensor.scalar 1.)
      (accuracy logits (Tensor.array [| 1.; 0. |]));
    close
      (name ^ ": later maxima lose")
      ~expected:(Tensor.scalar 0.)
      (accuracy logits (Tensor.array [| 2.; 2. |]))
  in
  check_ties "eager" Nn.accuracy;
  check_ties "jit" (jit2 Nn.accuracy)
;;

let () =
  if !failures > 0
  then (
    Printf.printf "%d check(s) failed\n" !failures;
    exit 1)
;;
