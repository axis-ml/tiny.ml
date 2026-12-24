open Tiny
open Common
module Tracer = Expert.Tracer
module Define = Tracer.Expert.Define
module Interp = Tracer.Expert.Interp
module Prim = Tracer.Expert.Prim

let softplus =
  Define.unary
    ~name:"softplus"
    ~impl:(fun x -> Float.log1p (Float.exp x))
    ~deriv:(fun x t -> Tensor.(t * logistic x))
;;

let trace_ops f x =
  let logger : unit Interp.t =
    Interp.create ~name:"log" (fun _ prim args ->
      Printf.printf "    %s\n" (Prim.name prim);
      Interp.bind prim args)
  in
  Interp.handle logger (fun () -> f x)
;;

let run () =
  let xs = Tensor.array [| -1.; 0.; 1. |] in
  title "softplus, a new primitive";
  print "softplus xs" (softplus xs);
  print "deriv softplus xs" (Tracer.Ad.deriv softplus xs);
  print "logistic xs (by hand)" (Tensor.logistic xs);
  grad (fun x -> softplus x |> Tensor.reduce_sum) xs |> print "grad (sum (softplus xs))";
  title "the primitives run by deriv softplus";
  trace_ops (Tracer.Ad.deriv softplus) xs |> print "result"
;;

let example =
  { name = "extending"; summary = "a new primitive and a new interpreter"; run }
;;
