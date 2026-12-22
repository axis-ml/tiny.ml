(* Optimizers update params in place from Grads. Their state (Adam's moments,
   the step count) lives in Params too, so a step inside jit compiles. *)

open Tracer

type t = { step : Param.Grads.t -> unit }

let step o grads = o.step grads

let sgd ?(momentum = 0.) ~lr () =
  let velocity = Hashtbl.create 16 in
  let velocity_of (p : Param.t) =
    match Hashtbl.find_opt velocity p.id with
    | Some v -> v
    | None ->
      let v = Param.create (Ops.zeros (Param.shape p)) in
      Hashtbl.add velocity p.id v;
      v
  in
  let update (p, g) =
    let open Ops in
    let d =
      if momentum = 0.
      then g
      else (
        let v = velocity_of p in
        let d = (scalar momentum * Param.get v) + g in
        Param.set v d;
        d)
    in
    Param.set p (Param.get p - (scalar lr * d))
  in
  { step = List.iter update }
;;

let adam ?(beta1 = 0.9) ?(beta2 = 0.999) ?(eps = 1e-8) ~lr () =
  let moments = Hashtbl.create 16 in
  let moments_of (p : Param.t) =
    match Hashtbl.find_opt moments p.id with
    | Some mv -> mv
    | None ->
      let zeros () = Param.create (Ops.zeros (Param.shape p)) in
      let mv = zeros (), zeros () in
      Hashtbl.add moments p.id mv;
      mv
  in
  let count = Param.create (Ops.scalar 0.) in
  let step grads =
    let open Ops in
    let t = Param.get count + scalar 1. in
    Param.set count t;
    (* 1 - beta^t, with t a tensor so the step count stays in the graph. *)
    let correction beta = scalar 1. - exp (t * scalar (Stdlib.log beta)) in
    let c1 = correction beta1
    and c2 = correction beta2 in
    List.iter
      (fun (p, g) ->
         let m, v = moments_of p in
         let m' = (scalar beta1 * Param.get m) + (scalar (1. -. beta1) * g) in
         let v' = (scalar beta2 * Param.get v) + (scalar (1. -. beta2) * square g) in
         Param.set m m';
         Param.set v v';
         let update = scalar lr * (m' / c1) / (sqrt (v' / c2) + scalar eps) in
         Param.set p (Param.get p - update))
      grads
  in
  { step }
;;
