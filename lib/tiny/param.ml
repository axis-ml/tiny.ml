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
  ; read_only : string option (* the transformation's name *)
  }

let frames : frame list ref = ref []
let next_id = ref 0

let create v =
  let data =
    match Ops.to_ndarray v with
    | a -> Ops.of_ndarray a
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
  | [] -> p.data <- v
  | fr :: _ ->
    (match fr.read_only with
     | Some name -> invalid_arg (name ^ ": the function updates a Param")
     | None ->
       note fr p;
       Hashtbl.replace fr.writes p.id v)
;;

let shape p = Ops.shape (get p)

(* Runs [f] in a new frame; returns its result, the params it touched (in
   order) and its writes (in the same order). *)
let with_frame ?read_only ?(subst = []) f =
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

(* The params [f] touches, found by tracing it (types only, no data). *)
let discover f avals =
  Ir.trace_aux
    (fun xs ->
       let _, touched, _ = with_frame (fun () -> f xs) in
       [], touched)
    avals
  |> snd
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

let value_and_grad f =
  let ps = discover (fun _ -> f ()) [] in
  let loss, gs =
    Ad.value_and_grad_tree
      ~wrt:(Tree.list Tree.value)
      (fun vs ->
         let loss, _, _ =
           with_frame ~read_only:"value_and_grad" ~subst:(List.combine ps vs) f
         in
         loss)
      (List.map get ps)
  in
  loss, List.combine ps gs
;;
