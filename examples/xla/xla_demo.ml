(* Trace a function, lower it to StableHLO, run it with XLA, and train a
   small network whose whole update step (grad included) is one XLA call. *)

open Tiny
module Ir = Expert.Tracer.Ir
module Control = Expert.Tracer.Control
module Tree = Expert.Tracer.Tree
module Stablehlo = Expert.Stablehlo
module Xla = Expert.Xla
module Pjrt = Expert.Pjrt

let title t = Printf.printf "\n== %s ==\n" t
let print label v = Printf.printf "  %-26s %s\n" label (Tensor.to_string v)

let indent s =
  String.split_on_char '\n' s
  |> List.filter (( <> ) "")
  |> List.iter (Printf.printf "    %s\n")
;;

let time f =
  let t0 = Unix.gettimeofday () in
  let r = f () in
  r, Unix.gettimeofday () -. t0
;;

(* {1 1. One function, three forms} *)

let f x = Tensor.((x * sin x) + scalar 1.)

let forms client =
  let xla = Option.map Xla.backend client in
  title "f x = x sin x + 1: the traced graph";
  Ir.make f (Tensor.scalar 2.) |> Ir.to_string |> indent;
  title "the same graph as StableHLO";
  Ir.make f (Tensor.scalar 2.) |> Stablehlo.of_ir |> indent;
  title "grad f, lowered: the derivative is just more ops";
  Ir.make (grad f) (Tensor.scalar 2.) |> Stablehlo.of_ir |> indent;
  Option.iter
    (fun xla ->
       title "run it";
       let x = Tensor.array [| 0.; 1.; 2.; 3. |] in
       print "eager f x" (f x);
       print "xla   f x" (jit ~backend:xla f x);
       print "xla   grad f x" (jit ~backend:xla (vmap (grad f)) x))
    xla
;;

(* {1 2. Control flow on the device} *)

(* Newton's method for sqrt a: a while loop whose condition reads data. *)
let newton_sqrt a =
  (* Carry (previous, current) estimates; stop once they agree. *)
  let step (_, x) = x, Tensor.((x + (a / x)) * scalar 0.5) in
  let not_done (prev, x) = Tensor.(reduce_max (abs (x - prev)) - scalar 1e-12) in
  Control.while_loop_tree
    ~carry:Tree.(pair value value)
    ~cond:not_done
    ~body:step
    (Tensor.zeros_like a, Tensor.ones_like a)
  |> snd
;;

let control client =
  let xla = Option.map Xla.backend client in
  title "Newton sqrt: Control.while_loop becomes stablehlo.while";
  Ir.make newton_sqrt (Tensor.array [| 2. |]) |> Stablehlo.of_ir |> indent;
  Option.iter
    (fun xla ->
       let a = Tensor.array [| 2.; 9.; 10.; 1e6 |] in
       print "xla newton_sqrt" (jit ~backend:xla newton_sqrt a);
       print "Tensor.sqrt" (Tensor.sqrt a))
    xla
;;

(* {1 3. Training: jit (grad loss) on XLA} *)

let hidden = 32
let xs = Tensor.(linspace (-3.) 3. 64 |> reshape ~shape:[| 64; 1 |])
let ys = Tensor.sin xs

let train ~steps backend =
  Random.seed 42;
  let model = Nn.sequential [ Nn.linear 1 hidden; Nn.tanh; Nn.linear hidden 1 ] in
  let opt = Optim.sgd ~lr:0.05 () in
  let loss0 = Nn.mse (Nn.forward model xs) ys in
  let step =
    jit2 ~backend (fun x y ->
      let loss, grads = value_and_grad (fun () -> Nn.mse (Nn.forward model x) y) in
      Optim.step opt grads;
      loss)
  in
  for _ = 1 to steps do
    ignore (step xs ys)
  done;
  model, loss0, Nn.mse (Nn.forward model xs) ys
;;

let training client =
  title "training a 1-32-1 tanh network on sin x, 64 points";
  let compiles = ref 0 in
  let on_compile mlir =
    incr compiles;
    Printf.printf
      "  [xla] compiling the step: %d lines of StableHLO\n"
      (List.length (String.split_on_char '\n' mlir))
  in
  let xla = Option.map (Xla.backend ~on_compile) client in
  let steps = 2000 in
  let report name backend =
    let (model, loss0, loss1), secs = time (fun () -> train ~steps backend) in
    Printf.printf
      "  %-12s %d steps in %6.3f s (%7.1f us/step), loss %.2e -> %.2e\n%!"
      name
      steps
      secs
      (secs *. 1e6 /. float steps)
      (Tensor.to_float loss0)
      (Tensor.to_float loss1);
    model
  in
  let eager_model = report "eager" Backend.eager in
  let _jit_model = report "interpreted" Backend.interpreted in
  match xla with
  | None -> ()
  | Some xla ->
    let xla_model = report "xla" xla in
    Printf.printf "  the step was compiled %d time(s) and ran %d times\n" !compiles steps;
    let probe = Tensor.array ~shape:[| 5; 1 |] [| -2.5; -1.; 0.; 1.; 2.5 |] in
    print "x" (Tensor.reshape ~shape:[| 5 |] probe);
    print "sin x" (Tensor.reshape ~shape:[| 5 |] (Tensor.sin probe));
    print "xla network" (Tensor.reshape ~shape:[| 5 |] (Nn.forward xla_model probe));
    Printf.printf
      "  xla and eager predictions agree: %b\n"
      (Tensor.allclose
         ~rtol:1e-6
         ~atol:1e-9
         (Nn.forward xla_model xs)
         (Nn.forward eager_model xs))
;;

let () =
  let plugin =
    match Sys.argv with
    | [| _; path |] -> Some path
    | _ -> Pjrt.plugin_from_env ()
  in
  let client = Option.map Pjrt.load plugin in
  (match client with
   | Some c ->
     let major, minor = Pjrt.api_version c in
     Printf.printf "PJRT plugin: %s, API %d.%d\n" (Pjrt.platform c) major minor
   | None ->
     print_endline
       "No PJRT plugin: showing the StableHLO only.\n\
        Run with: dune exec tiny_ml_xla -- /path/to/libpjrt_cpu.so");
  forms client;
  control client;
  training client
;;
