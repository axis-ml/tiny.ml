(* Params are mutable tensors. Transformations find them by watching reads:
   reads and writes go through a stack of frames, innermost first. A frame
   can substitute a param's value (e.g. with a tracer) and buffers writes,
   so nothing is mutated while a function is being traced. *)

open Tracer

type t =
  { id : int
  ; mutable data : value
  }

type frame =
  { subst : (int, value) Hashtbl.t
  ; writes : (int, value) Hashtbl.t
  ; seen : (int, unit) Hashtbl.t
  ; mutable touched : t list (* newest first *)
  ; read_only : bool
  }

let frames : frame list ref = ref []
let next_id = ref 0

let create v =
  let data =
    match Ops.to_ndarray v with
    | a -> Tensor.of_ndarray a
    | exception Error _ -> invalid_arg "Param.create: the initial value must be concrete"
  in
  incr next_id;
  { id = !next_id; data }
;;

let note fr p =
  if not (Hashtbl.mem fr.seen p.id)
  then (
    Hashtbl.add fr.seen p.id ();
    fr.touched <- p :: fr.touched)
;;

let rec read p = function
  | [] -> p.data
  | fr :: outer ->
    (match Hashtbl.find_opt fr.writes p.id with
     | Some v -> v
     | None ->
       note fr p;
       (match Hashtbl.find_opt fr.subst p.id with
        | Some v -> v
        | None -> read p outer))
;;

let get p = read p !frames

let set p v =
  match !frames with
  | [] ->
    if Option.is_none (Expert.Interp.to_ndarray_opt v)
    then invalid_arg "Param.set: the stored value must be concrete";
    p.data <- v
  | fr :: _ ->
    if fr.read_only then invalid_arg "value_and_grad: the function updates a Param";
    note fr p;
    Hashtbl.replace fr.writes p.id v
;;

let shape p = Tensor.shape (get p)

(* Runs [f] in a new frame; returns its result, the params it touched (in
   order) and its writes (in the same order). *)
let with_frame ?(read_only = false) ?(subst = []) f =
  let fr =
    { subst = List.to_seq subst |> Seq.map (fun (p, v) -> p.id, v) |> Hashtbl.of_seq
    ; writes = Hashtbl.create 8
    ; seen = Hashtbl.create 8
    ; touched = []
    ; read_only
    }
  in
  let outer = !frames in
  frames := fr :: outer;
  let r = Fun.protect ~finally:(fun () -> frames := outer) f in
  let touched = List.rev fr.touched in
  let writes =
    List.filter_map
      (fun p -> Hashtbl.find_opt fr.writes p.id |> Option.map (fun v -> p, v))
      touched
  in
  r, touched, writes
;;

(* Parameters touched by a shape-only trace, in first-use order. *)
let discover f avals =
  let trace xs =
    let _, touched, _ = with_frame (fun () -> f xs) in
    [], touched
  in
  snd (Ir.trace_aux trace avals)
;;

module Grads = struct
  type param = t
  type t = (param * value) list

  let find (g : t) (p : param) =
    List.find_map (fun (q, v) -> if q.id = p.id then Some v else None) g
  ;;

  let get g p =
    match find g p with
    | Some v -> v
    | None -> invalid_arg "Grads.get: the function did not read this Param"
  ;;

  let to_list g = g
end

let value_and_grad_aux ~aux f =
  let ps, _ = Rng.collect (fun () -> discover (fun _ -> f ()) []) in
  let result, gs =
    Ad.value_and_grad_aux
      ~aux
      ~wrt:(Tree.list Tree.value)
      (fun vs ->
         let result, _, _ = with_frame ~read_only:true ~subst:(List.combine ps vs) f in
         result)
      (List.map get ps)
  in
  result, List.combine ps gs
;;

let value_and_grad f =
  let (loss, ()), gs = value_and_grad_aux ~aux:Tree.unit (fun () -> f (), ()) in
  loss, gs
;;
