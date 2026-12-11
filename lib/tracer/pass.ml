open Common
open Lang
open Staging
module B = Builtin

let map_prim_graphs (f : Ir.t -> Ir.t) = function
  | Compile.Call { name; graph } -> Compile.Call { name; graph = f graph }
  | Control.Cond { then_; else_ } -> Control.Cond { then_ = f then_; else_ = f else_ }
  | Control.While { cond; body } -> Control.While { cond = f cond; body = f body }
  | p -> p
;;

let var_ids xs = List.map (fun (v : Ir.var) -> v.id) xs

let compact (g : Ir.t) : Ir.t =
  let ids = Graph.counter () in
  let id_map : (int, Ir.var) Hashtbl.t = Hashtbl.create (max 16 g.num_vars) in
  let alloc (v : Ir.var) =
    let v' = Ir.Unchecked.var ~id:(Graph.fresh ids) v.aval in
    Hashtbl.replace id_map v.id v';
    v'
  in
  let remap (v : Ir.var) =
    match Hashtbl.find_opt id_map v.id with
    | Some v' -> v'
    | None -> Printf.ksprintf failwith "Pass.compact: undefined var %%%d" v.id
  in
  let params = List.map alloc g.params in
  let captures = List.map (fun (v, value) -> alloc v, value) g.captures in
  let consts = List.map (fun (v, arr) -> alloc v, arr) g.consts in
  let eqns =
    List.map
      (fun (e : Ir.eqn) ->
         let inputs = List.map remap e.inputs in
         let outputs = List.map alloc e.outputs in
         Ir.Unchecked.eqn e.prim ~inputs ~outputs)
      g.eqns
  in
  let outputs = List.map remap g.outputs in
  Ir.Unchecked.graph
    ~captures
    ~consts
    ~params
    ~eqns
    ~outputs
    ~num_vars:(Graph.count ids)
    ()
;;

let check_invariant g =
  if !Debug.enabled then Ir.invariant g;
  g
;;

let rec dce (g : Ir.t) : Ir.t =
  let eqns =
    List.map
      (fun (e : Ir.eqn) ->
         let prim = map_prim_graphs dce e.prim in
         Ir.Unchecked.eqn prim ~inputs:e.inputs ~outputs:e.outputs)
      g.eqns
  in
  let live_mask =
    Graph.live
      ~inputs:(fun (e : Ir.eqn) -> var_ids e.inputs)
      ~outputs:(fun (e : Ir.eqn) -> var_ids e.outputs)
      ~roots:(var_ids g.outputs)
      eqns
  in
  let live_eqns = Lists.pick live_mask eqns in
  let used = Hashtbl.create (max 16 g.num_vars) in
  let mark (v : Ir.var) = Hashtbl.replace used v.id () in
  List.iter mark g.outputs;
  List.iter (fun (e : Ir.eqn) -> List.iter mark e.inputs) live_eqns;
  let is_used ((v : Ir.var), _) = Hashtbl.mem used v.id in
  let captures = List.filter is_used g.captures in
  let consts = List.filter is_used g.consts in
  Ir.Unchecked.graph
    ~captures
    ~consts
    ~params:g.params
    ~eqns:live_eqns
    ~outputs:g.outputs
    ~num_vars:g.num_vars
    ()
  |> compact
  |> check_invariant
;;

type prim_key =
  | K_add
  | K_sub
  | K_mul
  | K_div
  | K_max
  | K_greater
  | K_less
  | K_neg
  | K_sin
  | K_cos
  | K_exp
  | K_log
  | K_sqrt
  | K_integer_pow of int
  | K_select
  | K_dot
  | K_dot_general of (int list * int list) * (int list * int list)
  | K_reduce_sum of int list
  | K_reduce_max of int list
  | K_broadcast of int list * int list
  | K_transpose of int list
  | K_reshape of int list
  | K_concatenate of int
  | K_slice of int * int * int

let builtin_key_opt = function
  | B.Add -> Some K_add
  | B.Sub -> Some K_sub
  | B.Mul -> Some K_mul
  | B.Div -> Some K_div
  | B.Max -> Some K_max
  | B.Greater -> Some K_greater
  | B.Less -> Some K_less
  | B.Neg -> Some K_neg
  | B.Sin -> Some K_sin
  | B.Cos -> Some K_cos
  | B.Exp -> Some K_exp
  | B.Log -> Some K_log
  | B.Sqrt -> Some K_sqrt
  | B.Integer_pow n -> Some (K_integer_pow n)
  | B.Select -> Some K_select
  | B.Dot -> Some K_dot
  | B.Dot_general { contracting; batch } -> Some (K_dot_general (contracting, batch))
  | B.Reduce_sum axes -> Some (K_reduce_sum axes)
  | B.Reduce_max axes -> Some (K_reduce_max axes)
  | B.Broadcast { shape; axes } -> Some (K_broadcast (Array.to_list shape, axes))
  | B.Transpose perm -> Some (K_transpose (Array.to_list perm))
  | B.Reshape shape -> Some (K_reshape (Array.to_list shape))
  | B.Concatenate axis -> Some (K_concatenate axis)
  | B.Slice { axis; start; stop } -> Some (K_slice (axis, start, stop))
  | _ -> None
;;

let is_builtin p = Option.is_some (builtin_key_opt p)

let splat_bits (arr : Ndarray.t) : int64 option =
  let n = Ndarray.size arr in
  if n = 0
  then None
  else (
    let fa = Bigarray.reshape_1 arr n in
    let b0 = Int64.bits_of_float (Bigarray.Array1.unsafe_get fa 0) in
    let rec loop i =
      if i = n
      then Some b0
      else if Int64.equal (Int64.bits_of_float (Bigarray.Array1.unsafe_get fa i)) b0
      then loop (i + 1)
      else None
    in
    loop 1)
;;

type const_key =
  | C_splat of Aval.dtype * int list * int64
  | C_small of Aval.dtype * int list * int64 list

let small_const_limit = 64

let const_key_opt (v : Ir.var) (arr : Ndarray.t) : const_key option =
  match splat_bits arr with
  | Some b0 -> Some (C_splat (v.aval.dtype, Array.to_list v.aval.shape, b0))
  | None when Ndarray.size arr <= small_const_limit ->
    let bits = Ndarray.to_array arr |> Array.map Int64.bits_of_float |> Array.to_list in
    Some (C_small (v.aval.dtype, Array.to_list v.aval.shape, bits))
  | None -> None
;;

let make_resolver (subst : (int, Ir.var) Hashtbl.t) =
  let rec resolve (v : Ir.var) =
    match Hashtbl.find_opt subst v.id with
    | Some v' when v'.id <> v.id -> resolve v'
    | _ -> v
  in
  resolve
;;

let rec cse (g : Ir.t) : Ir.t =
  let subst : (int, Ir.var) Hashtbl.t = Hashtbl.create (max 16 g.num_vars) in
  let resolve = make_resolver subst in
  let const_tbl : (const_key, Ir.var) Hashtbl.t = Hashtbl.create 16 in
  let large_consts : (Ndarray.t * Ir.var) list ref = ref [] in
  let dedup_const ((v : Ir.var), (arr : Ndarray.t)) =
    match const_key_opt v arr with
    | Some key ->
      (match Hashtbl.find_opt const_tbl key with
       | Some canon ->
         Hashtbl.replace subst v.id canon;
         None
       | None ->
         Hashtbl.add const_tbl key v;
         Some (v, arr))
    | None ->
      (match List.find_opt (fun (a, _) -> a == arr) !large_consts with
       | Some (_, canon) ->
         Hashtbl.replace subst v.id canon;
         None
       | None ->
         large_consts := (arr, v) :: !large_consts;
         Some (v, arr))
  in
  let consts = List.filter_map dedup_const g.consts in
  let eqn_tbl : (prim_key * int list, Ir.var list) Hashtbl.t = Hashtbl.create 32 in
  let dedup_eqn (e : Ir.eqn) =
    let prim = map_prim_graphs cse e.prim in
    let ins = List.map resolve e.inputs in
    match builtin_key_opt prim with
    | None -> Some (Ir.Unchecked.eqn prim ~inputs:ins ~outputs:e.outputs)
    | Some pk ->
      let key_ins =
        match prim, ins with
        | (B.Add | B.Mul | B.Max), [ a; b ] -> if a.id <= b.id then [ a; b ] else [ b; a ]
        | _ -> ins
      in
      let key = pk, var_ids key_ins in
      (match Hashtbl.find_opt eqn_tbl key with
       | Some prev_outs ->
         List.iter2
           (fun (out : Ir.var) prev -> Hashtbl.replace subst out.id prev)
           e.outputs
           prev_outs;
         None
       | None ->
         Hashtbl.add eqn_tbl key e.outputs;
         Some (Ir.Unchecked.eqn prim ~inputs:ins ~outputs:e.outputs))
  in
  let eqns = List.filter_map dedup_eqn g.eqns in
  let outputs = List.map resolve g.outputs in
  Ir.Unchecked.graph
    ~captures:g.captures
    ~consts
    ~params:g.params
    ~eqns
    ~outputs
    ~num_vars:g.num_vars
    ()
  |> compact
  |> check_invariant
;;

let pos_zero_bits = Int64.bits_of_float 0.0
let neg_zero_bits = Int64.bits_of_float (-0.0)
let pos_one_bits = Int64.bits_of_float 1.0

let is_identity_perm perm =
  let n = Array.length perm in
  let rec loop i = i = n || (perm.(i) = i && loop (i + 1)) in
  loop 0
;;

let rec simplify (g : Ir.t) : Ir.t =
  let subst : (int, Ir.var) Hashtbl.t = Hashtbl.create (max 16 g.num_vars) in
  let resolve = make_resolver subst in
  let const_tbl : (int, Ndarray.t) Hashtbl.t = Hashtbl.create 16 in
  let splat_cache : (int, int64 option) Hashtbl.t = Hashtbl.create 16 in
  let producer_tbl : (int, Ir.eqn) Hashtbl.t = Hashtbl.create (max 16 g.num_vars) in
  let consts_rev = ref [] in
  List.iter
    (fun ((v : Ir.var), arr) ->
       Hashtbl.replace const_tbl v.id arr;
       consts_rev := (v, arr) :: !consts_rev)
    g.consts;
  let rec resolve_id id =
    match Hashtbl.find_opt subst id with
    | Some v' when v'.id <> id -> resolve_id v'.id
    | _ -> id
  in
  let rec splat_value id =
    let id = resolve_id id in
    match Hashtbl.find_opt splat_cache id with
    | Some res -> res
    | None ->
      let res =
        match Hashtbl.find_opt const_tbl id with
        | Some arr -> splat_bits arr
        | None ->
          (match Hashtbl.find_opt producer_tbl id with
           | Some
               { prim = B.Broadcast _ | B.Reshape _ | B.Transpose _
               ; inputs = [ x ]
               ; outputs = [ out ]
               }
             when Shape.numel out.aval.shape > 0 -> splat_value x.id
           | _ -> None)
      in
      Hashtbl.replace splat_cache id res;
      res
  in
  let has_splat id bits =
    match splat_value id with
    | Some b -> Int64.equal b bits
    | None -> false
  in
  let producer_of (v : Ir.var) = Hashtbl.find_opt producer_tbl v.id in
  let eqns_rev = ref [] in
  let emit (e : Ir.eqn) =
    List.iter (fun (out : Ir.var) -> Hashtbl.replace producer_tbl out.id e) e.outputs;
    eqns_rev := e :: !eqns_rev
  in
  let peephole prim (ins : Ir.var list) =
    match prim, ins with
    | B.Add, [ x; y ] when has_splat y.id neg_zero_bits -> `Subst x
    | B.Add, [ x; y ] when has_splat x.id neg_zero_bits -> `Subst y
    | B.Sub, [ x; y ] when has_splat y.id pos_zero_bits -> `Subst x
    | B.Mul, [ x; y ] when has_splat y.id pos_one_bits -> `Subst x
    | B.Mul, [ x; y ] when has_splat x.id pos_one_bits -> `Subst y
    | B.Div, [ x; y ] when has_splat y.id pos_one_bits -> `Subst x
    | B.Integer_pow 1, [ x ] -> `Subst x
    | B.Neg, [ x ] ->
      (match producer_of x with
       | Some { prim = B.Neg; inputs = [ u ]; _ } -> `Subst u
       | _ -> `Keep (prim, ins))
    | B.Reshape target, [ x ] ->
      if x.aval.shape = target
      then `Subst x
      else (
        match producer_of x with
        | Some { prim = B.Reshape _; inputs = [ u ]; _ } ->
          if u.aval.shape = target then `Subst u else `Keep (B.Reshape target, [ u ])
        | _ -> `Keep (prim, ins))
    | B.Transpose perm, [ x ] ->
      if is_identity_perm perm
      then `Subst x
      else (
        match producer_of x with
        | Some { prim = B.Transpose p1; inputs = [ u ]; _ } ->
          let p = Array.map (Array.get p1) perm in
          if is_identity_perm p then `Subst u else `Keep (B.Transpose p, [ u ])
        | _ -> `Keep (prim, ins))
    | B.Broadcast { axes = []; _ }, [ x ] -> `Subst x
    | B.Broadcast { shape = s2; axes = a2 }, [ x ] ->
      (match producer_of x with
       | Some { prim = B.Broadcast { shape = s1; axes = a1 }; inputs = [ u ]; _ } ->
         let r1 = Array.length s1 in
         let r2 = Array.length s2 in
         let kept2 = Shape.kept_dims ~rank:r2 a2 |> Array.of_list in
         let kept1 = Shape.kept_dims ~rank:r1 a1 in
         let u_in_s2 = List.map (Array.get kept2) kept1 in
         let merged_axes = Shape.kept_dims ~rank:r2 u_in_s2 in
         if merged_axes = []
         then `Subst u
         else `Keep (B.Broadcast { shape = s2; axes = merged_axes }, [ u ])
       | _ -> `Keep (prim, ins))
    | B.Slice { axis; start; stop }, [ x ] ->
      if start = 0 && stop = x.aval.shape.(axis)
      then `Subst x
      else (
        match producer_of x with
        | Some { prim = B.Slice { axis = axis0; start = start0; _ }; inputs = [ u ]; _ }
          when axis = axis0 ->
          let start' = start0 + start
          and stop' = start0 + stop in
          if start' = 0 && stop' = u.aval.shape.(axis)
          then `Subst u
          else `Keep (B.Slice { axis; start = start'; stop = stop' }, [ u ])
        | _ -> `Keep (prim, ins))
    | (B.Reduce_sum [] | B.Reduce_max []), [ x ] -> `Subst x
    | _ -> `Keep (prim, ins)
  in
  let simplify_eqn (e : Ir.eqn) =
    let prim = map_prim_graphs simplify e.prim in
    let ins = List.map resolve e.inputs in
    match e.outputs with
    | [ out ] ->
      (match peephole prim ins with
       | `Subst target -> Hashtbl.replace subst out.id target
       | `Keep (prim', ins') ->
         let can_fold =
           match prim', ins' with
           | B.Broadcast _, [ x ] ->
             Option.is_some (splat_value x.id)
             || Shape.numel out.aval.shape <= Shape.numel x.aval.shape
           | _ -> true
         in
         if
           can_fold
           && is_builtin prim'
           && Shape.numel out.aval.shape <= small_const_limit
           && List.for_all (fun (v : Ir.var) -> Hashtbl.mem const_tbl v.id) ins'
         then (
           let args = List.map (fun (v : Ir.var) -> Hashtbl.find const_tbl v.id) ins' in
           match Prim.impl prim' args with
           | [ arr ] ->
             Hashtbl.replace const_tbl out.id arr;
             consts_rev := (out, arr) :: !consts_rev
           | _ -> emit (Ir.Unchecked.eqn prim' ~inputs:ins' ~outputs:[ out ]))
         else emit (Ir.Unchecked.eqn prim' ~inputs:ins' ~outputs:[ out ]))
    | outs -> emit (Ir.Unchecked.eqn prim ~inputs:ins ~outputs:outs)
  in
  List.iter simplify_eqn g.eqns;
  let outputs = List.map resolve g.outputs in
  Ir.Unchecked.graph
    ~captures:g.captures
    ~consts:(List.rev !consts_rev)
    ~params:g.params
    ~eqns:(List.rev !eqns_rev)
    ~outputs
    ~num_vars:g.num_vars
    ()
  |> dce
  |> check_invariant
;;

let var_equal (a : Ir.var) (b : Ir.var) = a.id = b.id && Aval.equal a.aval b.aval

let rec prim_equal p1 p2 =
  match p1, p2 with
  | Compile.Call a, Compile.Call b ->
    String.equal a.name b.name && ir_equal a.graph b.graph
  | Control.Cond a, Control.Cond b -> ir_equal a.then_ b.then_ && ir_equal a.else_ b.else_
  | Control.While a, Control.While b -> ir_equal a.cond b.cond && ir_equal a.body b.body
  | _ ->
    (match builtin_key_opt p1, builtin_key_opt p2 with
     | Some k1, Some k2 -> k1 = k2
     | None, None -> p1 == p2
     | _ -> false)

and eqn_equal (a : Ir.eqn) (b : Ir.eqn) =
  prim_equal a.prim b.prim
  && List.equal var_equal a.inputs b.inputs
  && List.equal var_equal a.outputs b.outputs

and ir_equal (a : Ir.t) (b : Ir.t) =
  a.num_vars = b.num_vars
  && List.equal var_equal a.params b.params
  && List.equal
       (fun (v1, x1) (v2, x2) -> var_equal v1 v2 && x1 == x2)
       a.captures
       b.captures
  && List.equal (fun (v1, a1) (v2, a2) -> var_equal v1 v2 && a1 == a2) a.consts b.consts
  && List.equal eqn_equal a.eqns b.eqns
  && List.equal var_equal a.outputs b.outputs
;;

let optimize (g : Ir.t) : Ir.t =
  let rec loop round g =
    if round >= 4
    then g
    else (
      let g' = g |> simplify |> cse |> dce in
      if ir_equal g g' then g' else loop (round + 1) g')
  in
  loop 0 g |> check_invariant
;;

let jit_with ~on_trace : Compile.backend =
  (module struct
    let name = "jit"

    let compile f =
      let cache = Hashtbl.create 8 in
      let trace avals =
        let g, aux = Ir.trace_aux f avals in
        let closed, captured = Ir.closure_convert g in
        let opt = optimize closed in
        on_trace opt;
        let entry = (opt, captured), aux in
        if g.captures = [] then Hashtbl.add cache avals entry;
        entry
      in
      fun xs ->
        let avals = List.map Interp.aval xs in
        let (opt, captured), aux =
          match Hashtbl.find_opt cache avals with
          | Some entry -> entry
          | None -> trace avals
        in
        Interp.bind (Compile.Call { name = "jit"; graph = opt }) (captured @ xs), aux
    ;;
  end)
;;

let jit = jit_with ~on_trace:ignore
