(* Optimizers update params in place from Grads. Their state (Adam's moments,
   the step count) lives in Params too, so a step inside jit compiles. *)

open Tracer

type t =
  { lr : Param.t
  ; clip_norm : float option
  ; update : value -> Param.t * value -> unit
  }

let learning_rate lr =
  if not (Float.is_finite lr && lr >= 0.)
  then invalid_arg "Optim: expected a finite, nonnegative learning rate";
  Ops.scalar lr
;;

let make ~lr ~clip_norm update =
  Option.iter
    (fun limit ->
       if not (Float.is_finite limit && limit > 0.)
       then invalid_arg "Optim: clip_norm must be finite and positive")
    clip_norm;
  { lr = Param.create (learning_rate lr); clip_norm; update }
;;

let set_lr opt lr = Param.set opt.lr (learning_rate lr)

(* Scale once across all gradients, before updating momentum or moments. *)
let clip limit grads =
  let open Ops in
  let sum =
    List.fold_left (fun acc (_, g) -> acc + reduce_sum (square g)) (scalar 0.) grads
  in
  let bound = scalar limit in
  let scale = bound / maximum bound (sqrt sum) in
  List.map (fun (p, g) -> p, g * scale) grads
;;

let step opt grads =
  (* A parameter may have been reshaped since differentiation. *)
  let grads = Param.Grads.checked grads in
  let grads =
    match opt.clip_norm with
    | None -> grads
    | Some limit -> clip limit grads
  in
  List.iter (opt.update (Param.get opt.lr)) grads
;;

let minimize_aux ~aux opt objective =
  let result, grads = Param.value_and_grad_aux ~aux objective in
  step opt grads;
  result
;;

let minimize opt objective =
  fst (minimize_aux ~aux:Tree.unit opt (fun () -> objective (), ()))
;;

(* Allocate optimizer state on the first gradient for each parameter. *)
let state_for init =
  let states = Hashtbl.create 16 in
  fun (p : Param.t) ->
    match Hashtbl.find_opt states p.id with
    | Some state -> state
    | None ->
      let state = init (Param.shape p) in
      Hashtbl.add states p.id state;
      state
;;

let zeros shape = Param.create (Ops.zeros shape)

let sgd ?clip_norm ?(momentum = 0.) ~lr () =
  let velocity_of = state_for zeros in
  let update lr (p, g) =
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
    Param.set p (Param.get p - (lr * d))
  in
  make ~lr ~clip_norm update
;;

let adam ?clip_norm ?(beta1 = 0.9) ?(beta2 = 0.999) ?(eps = 1e-8) ~lr () =
  let check_beta name beta =
    if not (0. <= beta && beta < 1.)
    then invalid_arg ("Optim.adam: " ^ name ^ " must be in [0, 1)")
  in
  check_beta "beta1" beta1;
  check_beta "beta2" beta2;
  if not (Float.is_finite eps && eps > 0.)
  then invalid_arg "Optim.adam: eps must be finite and positive";
  let moments_of = state_for (fun shape -> zeros shape, zeros shape, zeros [||]) in
  (* Each parameter advances only on steps that include its gradient. *)
  let update lr (p, g) =
    let m, v, count = moments_of p in
    let open Ops in
    let t = Param.get count + scalar 1. in
    let correction beta = scalar 1. - exp (t * scalar (Stdlib.log beta)) in
    let m' = (scalar beta1 * Param.get m) + (scalar (1. -. beta1) * g) in
    let v' = (scalar beta2 * Param.get v) + (scalar (1. -. beta2) * square g) in
    let m_hat = m' / correction beta1 in
    let v_hat = v' / correction beta2 in
    Param.set count t;
    Param.set m m';
    Param.set v v';
    Param.set p (Param.get p - (lr * m_hat / (sqrt v_hat + scalar eps)))
  in
  make ~lr ~clip_norm update
;;
