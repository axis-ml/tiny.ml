(* Trace a function, lower it to StableHLO, run it with XLA, and train a
   small network whose whole update step (grad included) is one XLA call. *)

open Tracer
module Stablehlo = Backend.Stablehlo

let title t = Printf.printf "\n== %s ==\n" t
let print label v = Printf.printf "  %-26s %s\n" label (Ops.to_string v)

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

let f x = Ops.((x * sin x) + scalar 1.)

let forms client =
  let xla = Option.map Backend.Xla.backend client in
  title "f x = x sin x + 1: the traced graph";
  Ir.make f (Ops.scalar 2.) |> Ir.to_string |> indent;
  title "the same graph as StableHLO";
  Ir.make f (Ops.scalar 2.) |> Stablehlo.of_ir |> indent;
  title "grad f, lowered: the derivative is just more ops";
  Ir.make (Ad.grad f) (Ops.scalar 2.) |> Stablehlo.of_ir |> indent;
  Option.iter
    (fun xla ->
       title "run it";
       let x = Ops.array [| 0.; 1.; 2.; 3. |] in
       print "eager f x" (f x);
       print "xla   f x" (Compile.compile ~backend:xla f x);
       print "xla   grad f x" (Compile.compile ~backend:xla (Vmap.vmap (Ad.grad f)) x))
    xla
;;

(* {1 2. Control flow on the device} *)

(* Newton's method for sqrt a: a while loop whose condition reads data. *)
let newton_sqrt a =
  (* Carry (previous, current) estimates; stop once they agree. *)
  let step (_, x) = x, Ops.((x + (a / x)) * scalar 0.5) in
  let not_done (prev, x) = Ops.(reduce_max (abs (x - prev)) - scalar 1e-12) in
  Control.while_loop_tree
    ~carry:Tree.(pair value value)
    ~cond:not_done
    ~body:step
    (Ops.zeros_like a, Ops.ones_like a)
  |> snd
;;

let control client =
  let xla = Option.map Backend.Xla.backend client in
  title "Newton sqrt: Control.while_loop becomes stablehlo.while";
  Ir.make newton_sqrt (Ops.array [| 2. |]) |> Stablehlo.of_ir |> indent;
  Option.iter
    (fun xla ->
       let a = Ops.array [| 2.; 9.; 10.; 1e6 |] in
       print "xla newton_sqrt" (Compile.compile ~backend:xla newton_sqrt a);
       print "Ops.sqrt" (Ops.sqrt a))
    xla
;;

(* {1 3. Training: jit (grad loss) on XLA} *)

type mlp =
  { w1 : value
  ; b1 : value
  ; w2 : value
  ; b2 : value
  }

let mlp_tree =
  Tree.(
    conv
      ~to_tree:(fun { w1; b1; w2; b2 } -> (w1, b1), (w2, b2))
      ~of_tree:(fun ((w1, b1), (w2, b2)) -> { w1; b1; w2; b2 })
      (pair (pair value value) (pair value value)))
;;

let hidden = 32

let init () =
  let wave n scale =
    Ops.array (Array.init n (fun i -> scale *. sin (float ((i * 7) + 1))))
  in
  { w1 = Ops.reshape ~shape:[| 1; hidden |] (wave hidden 1.)
  ; b1 = wave hidden 0.5
  ; w2 = Ops.reshape ~shape:[| hidden; 1 |] (wave hidden 0.1)
  ; b2 = Ops.zeros [| 1 |]
  }
;;

let predict p x = Ops.(matmul (tanh (matmul x p.w1 + p.b1)) p.w2 + p.b2)
let xs = Ops.(linspace (-3.) 3. 64 |> reshape ~shape:[| 64; 1 |])
let ys = Ops.sin xs
let loss p = Ops.(mean (square (predict p xs - ys)))

let step p =
  let g = Ad.grad_tree ~wrt:mlp_tree loss p in
  let sgd w g = Ops.(w - (scalar 0.05 * g)) in
  { w1 = sgd p.w1 g.w1; b1 = sgd p.b1 g.b1; w2 = sgd p.w2 g.w2; b2 = sgd p.b2 g.b2 }
;;

let train ~steps backend =
  let step = Compile.compile_tree ~backend ~input:mlp_tree ~output:mlp_tree step in
  Seq.iterate step (init ()) |> Seq.drop steps |> Seq.uncons |> Option.get |> fst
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
  let xla = Option.map (Backend.Xla.backend ~on_compile) client in
  let steps = 2000 in
  let report name backend =
    let p, secs = time (fun () -> train ~steps backend) in
    Printf.printf
      "  %-8s %d steps in %6.3f s (%7.1f us/step), loss %.2e -> %.2e\n%!"
      name
      steps
      secs
      (secs *. 1e6 /. float steps)
      (Ops.to_float (loss (init ())))
      (Ops.to_float (loss p));
    p
  in
  let eager = report "eager" Compile.eager in
  let _jit = report "jit" Compile.jit in
  match xla with
  | None -> ()
  | Some xla ->
    let p = report "xla" xla in
    Printf.printf "  the step was compiled %d time(s) and ran %d times\n" !compiles steps;
    let probe = Ops.array ~shape:[| 5; 1 |] [| -2.5; -1.; 0.; 1.; 2.5 |] in
    print "x" (Ops.reshape ~shape:[| 5 |] probe);
    print "sin x" (Ops.reshape ~shape:[| 5 |] (Ops.sin probe));
    print "xla network" (Ops.reshape ~shape:[| 5 |] (predict p probe));
    Printf.printf
      "  xla and eager weights agree: %b\n"
      (List.for_all2
         (Ops.allclose ~rtol:1e-6 ~atol:1e-9)
         [ p.w1; p.b1; p.w2; p.b2 ]
         [ eager.w1; eager.b1; eager.w2; eager.b2 ])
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
