open Tracer
open Expert
module B = Builtin
module Env = Map.Make (Int)

(* {1 MLIR, as data} *)

type elt =
  | F64
  | I1

type id =
  | Arg of int
  | Value of int
  | Result of int * int

type operand =
  { id : id
  ; shape : int array
  ; elt : elt
  }

type instr =
  | Op of
      { result : operand
      ; rhs : string
      }
  | Region_op of
      { results : operand list
      ; op : string
      ; operands : operand list
      ; regions : region list
      }

and region =
  { args : operand list
  ; body : instr list
  ; return : operand list
  }

let ssa = function
  | Arg i -> Printf.sprintf "%%arg%d" i
  | Value n -> Printf.sprintf "%%%d" n
  | Result (n, i) -> Printf.sprintf "%%%d#%d" n i
;;

let commas f l = List.map f l |> String.concat ", "
let ints l = "[" ^ commas string_of_int l ^ "]"
let i64s l = "array<i64: " ^ commas string_of_int l ^ ">"

(* e.g. [tensor<2x3xf64>]. *)
let type_of ?(elt = F64) shape =
  let dims = Array.to_list shape |> List.map (fun d -> string_of_int d ^ "x") in
  let elt =
    match elt with
    | F64 -> "f64"
    | I1 -> "i1"
  in
  Printf.sprintf "tensor<%s%s>" (String.concat "" dims) elt
;;

let tensor_type o = type_of ~elt:o.elt o.shape
let aval_type (a : Aval.t) = type_of a.shape
let name o = ssa o.id

(* MLIR float literals require a decimal point before any exponent. *)
let ensure_decimal s =
  if String.contains s '.'
  then s
  else (
    match String.index_opt s 'e' with
    | Some i -> String.sub s 0 i ^ ".0" ^ String.sub s i (String.length s - i)
    | None -> s ^ ".0")
;;

(* Exact: finite values round-trip through %.17g, the rest go as raw bits. *)
let float_lit x =
  if Float.is_integer x && Float.abs x < 1e16
  then Printf.sprintf "%.1f" x
  else if Float.is_finite x
  then Printf.sprintf "%.17g" x |> ensure_decimal
  else Printf.sprintf "0x%016LX" (Int64.bits_of_float x)
;;

(* A splat when every element is the same, else nested lists. *)
let dense a =
  let data = Ndarray.to_array a in
  let same x = Int64.equal (Int64.bits_of_float x) (Int64.bits_of_float data.(0)) in
  let rec nest offset = function
    | [] -> float_lit data.(offset)
    | d :: inner ->
      let stride = Shape.numel (Array.of_list inner) in
      "["
      ^ commas (fun i -> nest (offset + (i * stride)) inner) (List.init d Fun.id)
      ^ "]"
  in
  if Array.length data > 0 && Array.for_all same data
  then float_lit data.(0)
  else nest 0 (Array.to_list (Ndarray.shape a))
;;

(* {1 Printing} *)

let rec instr_lines depth instr =
  let pad s = String.make (2 * depth) ' ' ^ s in
  match instr with
  | Op { result; rhs } -> [ pad (Printf.sprintf "%s = %s" (name result) rhs) ]
  | Region_op { results; op; operands; regions } ->
    let lhs =
      match results with
      | [] -> ""
      | [ r ] -> name r ^ " = "
      | { id = Result (n, _); _ } :: _ ->
        Printf.sprintf "%%%d:%d = " n (List.length results)
      | _ -> invalid_arg "Stablehlo: results of a region op must be Result ids"
    in
    let open_ = pad (Printf.sprintf "%s\"%s\"(%s) ({" lhs op (commas name operands)) in
    let close =
      pad
        (Printf.sprintf
           "}) : (%s) -> (%s)"
           (commas tensor_type operands)
           (commas tensor_type results))
    in
    let bodies = List.map (region_lines (depth + 1)) regions in
    (open_
     :: List.concat (List.mapi (fun i b -> if i = 0 then b else pad "}, {" :: b) bodies))
    @ [ close ]

and region_lines depth { args; body; return } =
  let pad s = String.make (2 * depth) ' ' ^ s in
  let header =
    match args with
    | [] -> []
    | _ ->
      [ pad
          (Printf.sprintf
             "^bb0(%s):"
             (commas (fun a -> name a ^ ": " ^ tensor_type a) args))
      ]
  in
  let ret =
    pad
      (Printf.sprintf
         "\"stablehlo.return\"(%s) : (%s) -> ()"
         (commas name return)
         (commas tensor_type return))
  in
  header @ List.concat_map (instr_lines depth) body @ [ ret ]
;;

(* {1 Lowering}

   A [ctx] hands out SSA names, one counter shared by every region so inlined
   graphs never clash, and collects the instructions of the region being
   built, newest first. *)

type ctx =
  { next : int ref
  ; instrs : instr list ref
  }

type rule = ctx -> Prim.t -> operand list -> Aval.t list -> operand list

let fresh_id ctx =
  let n = !(ctx.next) in
  ctx.next := n + 1;
  n
;;

let emit ctx i = ctx.instrs := i :: !(ctx.instrs)

(* Emits [%n = rhs]; [%n] has the given shape and element type. *)
let op ctx ?(elt = F64) shape fmt =
  Printf.ksprintf
    (fun rhs ->
       let result = { id = Value (fresh_id ctx); shape; elt } in
       emit ctx (Op { result; rhs });
       result)
    fmt
;;

let fresh ctx (a : Aval.t) = { id = Value (fresh_id ctx); shape = a.shape; elt = F64 }

(* Names for a region op's results: [%n] for one, [%n#i] for several. *)
let results ctx avals =
  match avals with
  | [] -> []
  | [ a ] -> [ fresh ctx a ]
  | _ ->
    let n = fresh_id ctx in
    List.mapi
      (fun i (a : Aval.t) -> { id = Result (n, i); shape = a.shape; elt = F64 })
      avals
;;

(* A region whose block takes fresh args of types [args]; [f] emits its body
   and returns what the region yields. *)
let region ctx ~args f =
  let args = List.map (fresh ctx) args in
  let inner = { ctx with instrs = ref [] } in
  let return = f inner args in
  { args; body = List.rev !(inner.instrs); return }
;;

let rules : rule Prim.Table.t = Prim.Table.create "stablehlo"
let register = Prim.Table.add rules

let rec lower_graph ctx (g : Ir.t) args =
  (match g.captures with
   | [] -> ()
   | _ -> raise (Error (Type_error "stablehlo: the graph captures tracers")));
  let bind env (v : Ir.var) o = Env.add v.id o env in
  let lookup env (v : Ir.var) = Env.find v.id env in
  let constant env ((v : Ir.var), a) =
    op ctx v.aval.shape "stablehlo.constant dense<%s> : %s" (dense a) (aval_type v.aval)
    |> bind env v
  in
  let eqn env (e : Ir.eqn) =
    let outs = List.map (fun (v : Ir.var) -> v.aval) e.outputs in
    List.map (lookup env) e.inputs
    |> lower_eqn ctx e.prim ~outs
    |> List.fold_left2 bind env e.outputs
  in
  let env = List.fold_left2 bind Env.empty g.params args in
  let env = List.fold_left constant env g.consts in
  let env = List.fold_left eqn env g.eqns in
  List.map (lookup env) g.outputs

and lower_eqn ctx prim ~outs ins = (Prim.Table.find rules prim) ctx prim ins outs

let bad_operands p =
  Printf.ksprintf invalid_arg "stablehlo: unexpected operands for %s" (Prim.name p)
;;

(* {2 Building blocks} *)

let scalar ctx x = op ctx [||] "stablehlo.constant dense<%s> : tensor<f64>" (float_lit x)

(* [x] as an array of [shape]. *)
let splat ctx shape x =
  let s = scalar ctx x in
  match shape with
  | [||] -> s
  | _ ->
    op
      ctx
      shape
      "stablehlo.broadcast_in_dim %s, dims = [] : (tensor<f64>) -> %s"
      (name s)
      (type_of shape)
;;

let greater ctx x y =
  op
    ctx
    ~elt:I1
    x.shape
    "stablehlo.compare GT, %s, %s, FLOAT : (%s, %s) -> %s"
    (name x)
    (name y)
    (tensor_type x)
    (tensor_type y)
    (tensor_type { x with elt = I1 })
;;

(* [x > 0], the interpreter's notion of true. *)
let is_positive ctx x =
  let zero = splat ctx x.shape 0. in
  greater ctx x zero
;;

let to_f64 ctx p =
  op
    ctx
    p.shape
    "stablehlo.convert %s : (%s) -> %s"
    (name p)
    (tensor_type p)
    (tensor_type { p with elt = F64 })
;;

let binary_op ctx op_name x y =
  op ctx x.shape "stablehlo.%s %s, %s : %s" op_name (name x) (name y) (tensor_type x)
;;

(* {2 Rules} *)

let unary op_name : rule =
  fun ctx p ins _ ->
  match ins with
  | [ x ] -> [ op ctx x.shape "stablehlo.%s %s : %s" op_name (name x) (tensor_type x) ]
  | _ -> bad_operands p
;;

let binary op_name : rule =
  fun ctx p ins _ ->
  match ins with
  | [ x; y ] -> [ binary_op ctx op_name x y ]
  | _ -> bad_operands p
;;

let comparison ~flip : rule =
  fun ctx p ins _ ->
  match ins with
  | [ x; y ] ->
    let x, y = if flip then y, x else x, y in
    [ greater ctx x y |> to_f64 ctx ]
  | _ -> bad_operands p
;;

(* Square-and-multiply, like JAX's integer_pow lowering. *)
let integer_pow : rule =
  fun ctx p ins _ ->
  match p, ins with
  | B.Integer_pow n, [ x ] ->
    let rec pow n =
      if n = 1
      then x
      else (
        let half = pow (n / 2) in
        let sq = binary_op ctx "multiply" half half in
        if n mod 2 = 0 then sq else binary_op ctx "multiply" sq x)
    in
    let result =
      if n = 0
      then splat ctx x.shape 1.
      else if n > 0
      then pow n
      else (
        let denominator = pow (-n) in
        let one = splat ctx x.shape 1. in
        binary_op ctx "divide" one denominator)
    in
    [ result ]
  | _ -> bad_operands p
;;

let select : rule =
  fun ctx p ins _ ->
  match ins with
  | [ c; x; y ] ->
    let c = is_positive ctx c in
    [ op
        ctx
        x.shape
        "stablehlo.select %s, %s, %s : %s, %s"
        (name c)
        (name x)
        (name y)
        (tensor_type c)
        (tensor_type x)
    ]
  | _ -> bad_operands p
;;

(* An op whose one result has type [out]. *)
let shaped ctx (out : Aval.t) fmt = op ctx out.shape fmt

let dot : rule =
  fun ctx p ins outs ->
  match ins, outs with
  | [ x; y ], [ out ] ->
    [ shaped
        ctx
        out
        "stablehlo.dot_general %s, %s, contracting_dims = [1] x [0] : (%s, %s) -> %s"
        (name x)
        (name y)
        (tensor_type x)
        (tensor_type y)
        (aval_type out)
    ]
  | _ -> bad_operands p
;;

let dot_general : rule =
  fun ctx p ins outs ->
  match p, ins, outs with
  | B.Dot_general { contracting = cx, cy; batch = bx, by }, [ x; y ], [ out ] ->
    let batch_attr =
      match bx, by with
      | [], [] -> ""
      | _ -> Printf.sprintf "batching_dims = %s x %s, " (ints bx) (ints by)
    in
    [ shaped
        ctx
        out
        "stablehlo.dot_general %s, %s, %scontracting_dims = %s x %s : (%s, %s) -> %s"
        (name x)
        (name y)
        batch_attr
        (ints cx)
        (ints cy)
        (tensor_type x)
        (tensor_type y)
        (aval_type out)
    ]
  | _ -> bad_operands p
;;

let reduce : rule =
  fun ctx p ins outs ->
  match p, ins, outs with
  | (B.Reduce_sum axes | B.Reduce_max axes), [ x ], [ out ] ->
    let fn, init =
      match p with
      | B.Reduce_sum _ -> "add", 0.
      | _ -> "maximum", Float.neg_infinity
    in
    let init = scalar ctx init in
    [ shaped
        ctx
        out
        "stablehlo.reduce(%s init: %s) applies stablehlo.%s across dimensions = %s : \
         (%s, tensor<f64>) -> %s"
        (name x)
        (name init)
        fn
        (ints axes)
        (tensor_type x)
        (aval_type out)
    ]
  | _ -> bad_operands p
;;

let shape_op : rule =
  fun ctx p ins outs ->
  match p, ins, outs with
  | B.Broadcast { shape; axes }, [ x ], [ out ] ->
    let dims = Shape.kept_dims ~rank:(Array.length shape) axes in
    [ shaped
        ctx
        out
        "stablehlo.broadcast_in_dim %s, dims = %s : (%s) -> %s"
        (name x)
        (ints dims)
        (tensor_type x)
        (aval_type out)
    ]
  | B.Transpose perm, [ x ], [ out ] ->
    [ shaped
        ctx
        out
        "stablehlo.transpose %s, dims = %s : (%s) -> %s"
        (name x)
        (ints (Array.to_list perm))
        (tensor_type x)
        (aval_type out)
    ]
  | B.Reshape _, [ x ], [ out ] ->
    [ shaped
        ctx
        out
        "stablehlo.reshape %s : (%s) -> %s"
        (name x)
        (tensor_type x)
        (aval_type out)
    ]
  | B.Concatenate axis, _ :: _, [ out ] ->
    [ shaped
        ctx
        out
        "stablehlo.concatenate %s, dim = %d : (%s) -> %s"
        (commas name ins)
        axis
        (commas tensor_type ins)
        (aval_type out)
    ]
  | B.Slice { axis; start; stop }, [ x ], [ out ] ->
    let on_axis ~at ~elsewhere =
      List.init (Array.length x.shape) (fun d -> if d = axis then at else elsewhere d)
    in
    [ shaped
        ctx
        out
        "\"stablehlo.slice\"(%s) {start_indices = %s, limit_indices = %s, strides = %s} \
         : (%s) -> %s"
        (name x)
        (i64s (on_axis ~at:start ~elsewhere:(fun _ -> 0)))
        (i64s (on_axis ~at:stop ~elsewhere:(Array.get x.shape)))
        (i64s (on_axis ~at:1 ~elsewhere:(fun _ -> 1)))
        (tensor_type x)
        (aval_type out)
    ]
  | _ -> bad_operands p
;;

let call : rule =
  fun ctx p ins _ ->
  match p with
  | Compile.Call { graph; _ } -> lower_graph ctx graph ins
  | _ -> bad_operands p
;;

let cond : rule =
  fun ctx p ins outs ->
  match p, ins with
  | Control.Cond { then_; else_ }, pred :: rest ->
    let c = is_positive ctx pred in
    let results = results ctx outs in
    let then_args, else_args = Util.split_branches then_ rest in
    let branch g args = region ctx ~args:[] (fun ctx _ -> lower_graph ctx g args) in
    let then_region = branch then_ then_args in
    let else_region = branch else_ else_args in
    emit
      ctx
      (Region_op
         { results
         ; op = "stablehlo.if"
         ; operands = [ c ]
         ; regions = [ then_region; else_region ]
         });
    results
  | _ -> bad_operands p
;;

(* Every operand is loop-carried, as in JAX: the body returns the captures
   unchanged and only the carry is a result. *)
let while_ : rule =
  fun ctx p ins _ ->
  match p with
  | Control.While { cond; body } ->
    let avals = List.map (fun o -> Aval.create o.shape) ins in
    let results = results ctx avals in
    let split = Util.split_while cond body in
    let cond_region =
      region ctx ~args:avals (fun ctx args ->
        let cond_captures, _, carry = split args in
        match lower_graph ctx cond (cond_captures @ carry) with
        | [ c ] -> [ is_positive ctx c ]
        | _ -> bad_operands p)
    in
    let body_region =
      region ctx ~args:avals (fun ctx args ->
        let cond_captures, body_captures, carry = split args in
        let carry = lower_graph ctx body (body_captures @ carry) in
        cond_captures @ body_captures @ carry)
    in
    emit
      ctx
      (Region_op
         { results
         ; op = "stablehlo.while"
         ; operands = ins
         ; regions = [ cond_region; body_region ]
         });
    let _, _, carry = split results in
    carry
  | _ -> bad_operands p
;;

let () =
  [ B.Add, "add"
  ; B.Sub, "subtract"
  ; B.Mul, "multiply"
  ; B.Div, "divide"
  ; B.Max, "maximum"
  ]
  |> List.iter (fun (p, op_name) -> register p (binary op_name));
  [ B.Neg, "negate"
  ; B.Sin, "sine"
  ; B.Cos, "cosine"
  ; B.Exp, "exponential"
  ; B.Log, "log"
  ; B.Sqrt, "sqrt"
  ]
  |> List.iter (fun (p, op_name) -> register p (unary op_name));
  [ B.Greater, comparison ~flip:false
  ; B.Less, comparison ~flip:true
  ; B.Integer_pow 0, integer_pow
  ; B.Select, select
  ; B.Dot, dot
  ; B.Dot_general { contracting = [], []; batch = [], [] }, dot_general
  ; B.Reduce_sum [], reduce
  ; B.Reduce_max [], reduce
  ; B.Broadcast { shape = [||]; axes = [] }, shape_op
  ; B.Transpose [||], shape_op
  ; B.Reshape [||], shape_op
  ; B.Concatenate 0, shape_op
  ; B.Slice { axis = 0; start = 0; stop = 0 }, shape_op
  ; Compile.Call { name = ""; graph = Util.empty }, call
  ; Control.Cond { then_ = Util.empty; else_ = Util.empty }, cond
  ; Control.While { cond = Util.empty; body = Util.empty }, while_
  ]
  |> List.iter (fun (p, rule) -> register p rule)
;;

(* {1 Entry point} *)

let of_ir ?(optimize = true) (g : Ir.t) =
  (match g.captures with
   | [] -> ()
   | _ -> raise (Error (Type_error "stablehlo: the graph captures tracers")));
  let g = if optimize then Pass.optimize g else g in
  let params =
    List.mapi
      (fun i (v : Ir.var) -> { id = Arg i; shape = v.aval.shape; elt = F64 })
      g.params
  in
  let main =
    region
      { next = ref 0; instrs = ref [] }
      ~args:[]
      (fun ctx _ -> lower_graph ctx g params)
  in
  let signature = commas (fun a -> name a ^ ": " ^ tensor_type a) params in
  let out_types = commas tensor_type main.return in
  [ [ Printf.sprintf "func.func public @main(%s) -> (%s) {" signature out_types ]
  ; List.concat_map (instr_lines 1) main.body
  ; [ Printf.sprintf "  return %s : %s" (commas name main.return) out_types; "}" ]
  ]
  |> List.concat
  |> List.map (fun l -> l ^ "\n")
  |> String.concat ""
;;
