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
    if fr.read_only
    then
      invalid_arg "Param.set: cannot write during parameter collection or differentiation";
    note fr p;
    Hashtbl.replace fr.writes p.id v
;;

let shape p = Tensor.shape (get p)

let by_id pairs =
  let table = Hashtbl.create 16 in
  List.iter (fun (p, v) -> Hashtbl.add table p.id v) pairs;
  table
;;

let with_frame ?(read_only = false) ?(subst = []) f =
  let fr =
    { subst = by_id subst
    ; writes = Hashtbl.create 8
    ; seen = Hashtbl.create 8
    ; touched = []
    ; read_only
    }
  in
  let outer = !frames in
  frames := fr :: outer;
  let result = Fun.protect ~finally:(fun () -> frames := outer) f in
  result, fr
;;

(* Only the compilation pass needs writes. Discovery and differentiation
   can discard the frame without building an update list. *)
let with_updates ~subst f =
  let result, fr = with_frame ~subst f in
  let update writes p =
    if not (Hashtbl.mem fr.subst p.id)
    then invalid_arg "jit: the function read different Params when traced again";
    match Hashtbl.find_opt fr.writes p.id with
    | None -> writes
    | Some v -> (p, v) :: writes
  in
  result, List.fold_left update [] fr.touched
;;

(* Parameters touched by a shape-only trace, in first-use order. *)
let discover ?read_only f avals =
  let trace xs =
    let _, fr = with_frame ?read_only (fun () -> f xs) in
    [], List.rev fr.touched
  in
  snd (Ir.trace_aux trace avals)
;;

let collect f = fst (Rng.collect (fun () -> discover ~read_only:true (fun _ -> f ()) []))

module Grads = struct
  type param = t
  type t = (param * value) list

  let find (g : t) p = List.assq_opt p g

  let get g p =
    match find g p with
    | Some v -> v
    | None -> invalid_arg "Grads.get: missing gradient for parameter"
  ;;

  let to_list g = g

  let checked gs =
    let check (p, g) =
      if shape p <> Ops.shape g
      then invalid_arg "Grads: gradient shape must match parameter shape"
    in
    List.iter check gs;
    gs
  ;;

  let of_list gs =
    let seen = Hashtbl.create 16 in
    List.iter
      (fun (p, _) ->
         if Hashtbl.mem seen p.id then invalid_arg "Grads.of_list: duplicate parameter";
         Hashtbl.add seen p.id ())
      gs;
    checked gs
  ;;

  let map gs ~f = checked (List.map (fun (p, g) -> p, f p g) gs)
  let filter gs ~f = List.filter (fun (p, _) -> f p) gs

  let add a b =
    (* Check both inputs before addition can broadcast a stale gradient. *)
    let extra = by_id (checked b) in
    let sum (p, g) =
      match Hashtbl.find_opt extra p.id with
      | None -> p, g
      | Some h ->
        Hashtbl.remove extra p.id;
        p, Ops.add g h
    in
    let sums = List.map sum (checked a) in
    sums @ filter b ~f:(fun p -> Hashtbl.mem extra p.id)
  ;;
end

let value_and_grad_aux ~aux f =
  let ps = collect f in
  let result, gs =
    Ad.value_and_grad_aux
      ~aux
      ~wrt:(Tree.list Tree.value)
      (fun vs -> fst (with_frame ~read_only:true ~subst:(List.combine ps vs) f))
      (List.map get ps)
  in
  result, List.combine ps gs
;;

let value_and_grad f =
  let (loss, ()), gs = value_and_grad_aux ~aux:Tree.unit (fun () -> f (), ()) in
  loss, gs
;;
