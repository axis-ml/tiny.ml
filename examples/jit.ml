open Tiny
open Common
module Ad = Expert.Tracer.Ad
module Ir = Expert.Tracer.Ir
module Control = Expert.Tracer.Control

let%ops f x = (x *. sin x) +. 1.
let%ops leaky x = if to_float x > 0. then x else 0.1 *. x

let staged_leaky x =
  Control.cond
    Tensor.(x > scalar 0.)
    ~then_:Fun.id
    ~else_:Tensor.(fun x -> scalar 0.1 * x)
    x
;;

let graphs () =
  title "the graph of f, for a scalar";
  Ir.make f (Tensor.scalar 0.) |> show_graph;
  title "the graph of grad f: derivatives are ops too";
  Ir.make (grad f) (Tensor.scalar 0.) |> show_graph
;;

let jit_demo () =
  title "jit: traced on the first call for each input type";
  let fast = jit ~backend:noisy_jit f in
  Tensor.scalar 1. |> fast |> print "fast 1";
  Tensor.scalar 2. |> fast |> print "fast 2 (cached)";
  Tensor.array [| 1.; 2. |] |> fast |> print "fast [1 2] (new shape)";
  Tensor.scalar 1. |> Ad.deriv fast |> print "deriv fast 1";
  title "under a transformation, a jitted function stays one call";
  Ir.make (grad fast) (Tensor.scalar 0.) |> show_graph
;;

let branching () =
  title "while tracing there is no data to branch on";
  Tensor.scalar 2. |> leaky |> print "leaky 2, eager";
  (match Expert.Tracer.catch (fun () -> Ir.make leaky (Tensor.scalar 2.)) with
   | Ok _ -> ()
   | Error (Expert.Tracer.Concretization_error msg) ->
     Printf.printf "  Ir.make leaky: %s\n" msg
   | Error e -> failwith @@ error_to_string e);
  title "Control.cond traces both branches, so it stages";
  Ir.make staged_leaky (Tensor.scalar 2.) |> show_graph;
  let fast = jit ~backend:Backend.interpreted staged_leaky in
  Tensor.scalar (-3.) |> fast |> print "fast leaky -3";
  Tensor.scalar (-3.) |> grad fast |> print "grad fast leaky -3"
;;

let run () =
  graphs ();
  jit_demo ();
  branching ()
;;

let example = { name = "jit"; summary = "trace to a graph, compile with jit"; run }
