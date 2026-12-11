open Common
open Lang
open Staging
module B = Builtin

type stats =
  { eqns : int
  ; flops : int
  ; bytes_moved : int
  ; peak_memory : int
  ; memory_lower_bound : int
  }

let aval_bytes (a : Aval.t) : int =
  let elem_bytes =
    match a.dtype with
    | Aval.F64 -> 8
  in
  Shape.numel a.shape * elem_bytes
;;

let var_bytes (v : Ir.var) : int = aval_bytes v.aval

let rec eqn_flops (e : Ir.eqn) : int =
  let out_elems =
    match e.outputs with
    | v :: _ -> Shape.numel v.aval.shape
    | [] -> 0
  in
  match e.prim with
  | B.Add
  | B.Sub
  | B.Mul
  | B.Div
  | B.Max
  | B.Greater
  | B.Less
  | B.Neg
  | B.Sin
  | B.Cos
  | B.Exp
  | B.Log
  | B.Sqrt
  | B.Select -> out_elems
  | B.Integer_pow n -> if n = 0 || n = 1 then 0 else out_elems * max 1 (abs n - 1)
  | B.Dot ->
    (match e.inputs with
     | [ x; y ] when Array.length x.aval.shape = 2 && Array.length y.aval.shape = 2 ->
       let m = x.aval.shape.(0)
       and k = x.aval.shape.(1)
       and n = y.aval.shape.(1) in
       2 * m * k * n
     | _ -> out_elems)
  | B.Dot_general { contracting = cx, _; _ } ->
    (match e.inputs with
     | x :: _ ->
       if cx = []
       then out_elems
       else (
         let k = List.fold_left (fun acc ax -> acc * x.aval.shape.(ax)) 1 cx in
         2 * out_elems * k)
     | [] -> out_elems)
  | B.Reduce_sum _ | B.Reduce_max _ ->
    (match e.inputs with
     | [ x ] -> max 0 (Shape.numel x.aval.shape - out_elems)
     | _ -> 0)
  | B.Broadcast _ | B.Transpose _ | B.Reshape _ | B.Concatenate _ | B.Slice _ -> 0
  | Compile.Call { graph; _ } -> flops graph
  | Control.Cond { then_; else_ } -> max (flops then_) (flops else_)
  | Control.While { cond; body } -> flops cond + flops body
  | _ -> out_elems

and flops (g : Ir.t) : int = List.fold_left (fun acc e -> acc + eqn_flops e) 0 g.eqns

let rec eqn_count (g : Ir.t) : int =
  List.fold_left
    (fun acc (e : Ir.eqn) ->
       match e.prim with
       | Compile.Call { graph; _ } -> acc + 1 + eqn_count graph
       | Control.Cond { then_; else_ } -> acc + 1 + eqn_count then_ + eqn_count else_
       | Control.While { cond; body } -> acc + 1 + eqn_count cond + eqn_count body
       | _ -> acc + 1)
    0
    g.eqns
;;

let sum_unique_bytes (vars : Ir.var list) : int =
  let seen = Hashtbl.create 16 in
  List.fold_left
    (fun acc (v : Ir.var) ->
       if Hashtbl.mem seen v.id
       then acc
       else (
         Hashtbl.add seen v.id ();
         acc + var_bytes v))
    0
    vars
;;

let rec bytes_moved (g : Ir.t) : int =
  List.fold_left
    (fun acc (e : Ir.eqn) ->
       match e.prim with
       | Compile.Call { graph; _ } -> acc + bytes_moved graph
       | Control.Cond { then_; else_ } ->
         let cond_bytes =
           match e.inputs with
           | v :: _ -> var_bytes v
           | [] -> 0
         in
         acc + cond_bytes + max (bytes_moved then_) (bytes_moved else_)
       | Control.While { cond; body } -> acc + bytes_moved cond + bytes_moved body
       | _ ->
         let in_bytes = sum_unique_bytes e.inputs in
         let out_bytes = sum_unique_bytes e.outputs in
         acc + in_bytes + out_bytes)
    0
    g.eqns
;;

let rec peak_memory (g : Ir.t) : int =
  let sizes = Array.make g.num_vars 0 in
  let set_size (v : Ir.var) = sizes.(v.id) <- var_bytes v in
  List.iter set_size g.params;
  List.iter (fun (v, _) -> set_size v) g.captures;
  List.iter (fun (v, _) -> set_size v) g.consts;
  List.iter
    (fun (e : Ir.eqn) ->
       List.iter set_size e.inputs;
       List.iter set_size e.outputs)
    g.eqns;
  let is_output = Hashtbl.create 16 in
  List.iter (fun (v : Ir.var) -> Hashtbl.add is_output v.id ()) g.outputs;
  let last_use = Array.make g.num_vars 0 in
  let n = List.length g.eqns in
  (* Mark outputs with n + 1 *)
  List.iter (fun (v : Ir.var) -> last_use.(v.id) <- n + 1) g.outputs;
  (* Iterate equations forward to find last use, or definition step if unused *)
  let step_idx = ref 0 in
  List.iter
    (fun (e : Ir.eqn) ->
       incr step_idx;
       let i = !step_idx in
       List.iter
         (fun (v : Ir.var) ->
            if not (Hashtbl.mem is_output v.id)
            then last_use.(v.id) <- max last_use.(v.id) i)
         e.inputs;
       List.iter
         (fun (v : Ir.var) ->
            if not (Hashtbl.mem is_output v.id)
            then
              if last_use.(v.id) = 0
              then last_use.(v.id) <- i (* defined and last used at i if nobody uses it *))
         e.outputs)
    g.eqns;
  (* Initial live vars: params, captures, consts whose last_use > 0 *)
  let initial_vars = ref [] in
  let add_initial (v : Ir.var) =
    if last_use.(v.id) > 0 then initial_vars := v :: !initial_vars
  in
  List.iter add_initial g.params;
  List.iter (fun (v, _) -> add_initial v) g.captures;
  List.iter (fun (v, _) -> add_initial v) g.consts;
  let live = ref (sum_unique_bytes !initial_vars) in
  let peak = ref !live in
  step_idx := 0;
  List.iter
    (fun (e : Ir.eqn) ->
       incr step_idx;
       let i = !step_idx in
       (* Allocate outputs *)
       let out_b = sum_unique_bytes e.outputs in
       live := !live + out_b;
       (* Sub-graph extra workspace *)
       let sub_extra =
         match e.prim with
         | Compile.Call { graph; _ } ->
           max
             0
             (peak_memory graph - sum_unique_bytes e.inputs - sum_unique_bytes e.outputs)
         | Control.Cond { then_; else_ } -> max (peak_memory then_) (peak_memory else_)
         | Control.While { cond; body } -> max (peak_memory cond) (peak_memory body)
         | _ -> 0
       in
       peak := max !peak (!live + sub_extra);
       (* Free vars whose last use is i *)
       for id = 0 to g.num_vars - 1 do
         if last_use.(id) = i then live := !live - sizes.(id)
       done)
    g.eqns;
  !peak
;;

let memory_lower_bound (g : Ir.t) : int =
  let out_bytes = sum_unique_bytes g.outputs in
  let max_eqn_bytes =
    List.fold_left
      (fun m (e : Ir.eqn) ->
         let b = sum_unique_bytes (e.inputs @ e.outputs) in
         max m b)
      0
      g.eqns
  in
  max out_bytes max_eqn_bytes
;;

let analyze (g : Ir.t) : stats =
  { eqns = eqn_count g
  ; flops = flops g
  ; bytes_moved = bytes_moved g
  ; peak_memory = peak_memory g
  ; memory_lower_bound = memory_lower_bound g
  }
;;

let to_string (s : stats) : string =
  Printf.sprintf
    "eqns=%d flops=%d bytes=%d peak=%dB (lb=%dB)"
    s.eqns
    s.flops
    s.bytes_moved
    s.peak_memory
    s.memory_lower_bound
;;
