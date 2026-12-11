open Tracer

let show title f x =
  Printf.printf "-- %s\n%s\n" title (Backend.Stablehlo.of_ir (Ir.make f x))
;;

let () =
  show "x sin x + 1" (fun x -> Ops.((x * sin x) + scalar 1.)) (Ops.scalar 2.);
  show "grad" (Ad.grad (fun x -> Ops.(reduce_sum (exp x * x)))) (Ops.arange 3);
  show
    "matmul, broadcast, relu, pow"
    (fun x -> Ops.(relu (matmul x (ones [| 3; 2 |]) + array [| 1.; -2. |]) |> square))
    (Ops.zeros [| 4; 3 |]);
  show
    "cond, while"
    (fun x ->
       let y = Control.cond Ops.(reduce_sum x) ~then_:Ops.sin ~else_:Ops.cos x in
       Control.while_loop
         ~cond:(fun v -> Ops.(scalar 100. - reduce_sum v))
         ~body:(fun v -> Ops.((v * scalar 2.) + y))
         x)
    (Ops.ones [| 2 |]);
  show
    "vmap dot -> batched dot_general"
    (Vmap.vmap (fun x -> Ops.dot x (Ops.transpose x)))
    (Ops.zeros [| 4; 2; 3 |])
;;
