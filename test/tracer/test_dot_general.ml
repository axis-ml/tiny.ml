open Tracer
open Expert

let () = Random.init 42
let rand = Check.rand
let prim_names (g : Ir.t) = List.map (fun (e : Ir.eqn) -> Prim.name e.prim) g.eqns

let ref_dot_general ~contracting:(cx, cy) ~batch:(bx, by) a b =
  let sa = Ndarray.shape a
  and sb = Ndarray.shape b in
  let ra = Array.length sa
  and rb = Array.length sb in
  let fa = Shape.kept_dims ~rank:ra (bx @ cx)
  and fb = Shape.kept_dims ~rank:rb (by @ cy) in
  let out_shape =
    List.map (Array.get sa) bx @ List.map (Array.get sa) fa @ List.map (Array.get sb) fb
    |> Array.of_list
  in
  let sta = Shape.strides sa
  and stb = Shape.strides sb
  and data_a = Ndarray.to_array a
  and data_b = Ndarray.to_array b in
  let c_dims = List.map (Array.get sa) cx |> Array.of_list in
  let rec loop_c dims ca cb k acc =
    if k = Array.length c_dims
    then acc +. (data_a.(ca) *. data_b.(cb))
    else (
      let sum = ref acc in
      let ax = List.nth cx k
      and ay = List.nth cy k in
      for i = 0 to c_dims.(k) - 1 do
        sum := loop_c dims (ca + (i * sta.(ax))) (cb + (i * stb.(ay))) (k + 1) !sum
      done;
      !sum)
  in
  let st_out = Shape.strides out_shape in
  let nb = List.length bx
  and nfa = List.length fa in
  Ndarray.init out_shape (fun oi ->
    let coords = Array.mapi (fun d st -> oi / st mod out_shape.(d)) st_out in
    let oa = ref 0
    and ob = ref 0 in
    List.iteri
      (fun i ax ->
         let ay = List.nth by i in
         oa := !oa + (coords.(i) * sta.(ax));
         ob := !ob + (coords.(i) * stb.(ay)))
      bx;
    List.iteri (fun i ax -> oa := !oa + (coords.(nb + i) * sta.(ax))) fa;
    List.iteri (fun i ay -> ob := !ob + (coords.(nb + nfa + i) * stb.(ay))) fb;
    if Array.exists (( = ) 0) c_dims then 0. else loop_c c_dims !oa !ob 0 0.)
;;

(* 1. Ndarray.dot_general & Ops.dot_general basic + edge cases *)
let () =
  (* Outer product *)
  let u = Ops.array [| 1.; 2.; 3. |]
  and v = Ops.array [| 4.; 5. |] in
  let outer_expected = Ops.array ~shape:[| 3; 2 |] [| 4.; 5.; 8.; 10.; 12.; 15. |] in
  Check.value
    "outer product 1D"
    ~expected:outer_expected
    (Ops.dot_general ~contracting:([], []) u v);
  (* Batched outer product *)
  let bu = rand [| 2; 3 |]
  and bv = rand [| 2; 4 |] in
  let buv = Ops.dot_general ~contracting:([], []) ~batch:([ 0 ], [ 0 ]) bu bv in
  Check.bool "batched outer shape" (Ops.shape buv = [| 2; 3; 4 |]);
  Check.array
    "batched outer matches ref"
    ~expected:
      (ref_dot_general
         ~contracting:([], [])
         ~batch:([ 0 ], [ 0 ])
         (Ops.to_ndarray bu)
         (Ops.to_ndarray bv))
    (Ops.to_ndarray buv);
  (* Inner product -> scalar *)
  let dot_1d =
    Ops.dot_general ~contracting:([ 0 ], [ 0 ]) u (Ops.array [| 10.; 20.; 30. |])
  in
  Check.bool "inner product rank 0" (Ops.rank dot_1d = 0);
  Check.value "inner product value" ~expected:(Ops.scalar 140.) dot_1d;
  (* Batch-only output (no free axes) *)
  let b1 = rand [| 3; 5 |]
  and b2 = rand [| 3; 5 |] in
  let batch_only =
    Ops.dot_general ~contracting:([ 1 ], [ 1 ]) ~batch:([ 0 ], [ 0 ]) b1 b2
  in
  Check.bool "batch-only shape" (Ops.shape batch_only = [| 3 |]);
  Check.value
    "batch-only matches reduce_sum(b1*b2)"
    ~expected:Ops.(reduce_sum ~axes:[ 1 ] (b1 * b2))
    batch_only;
  (* 2D matmul *)
  let m1 = rand [| 3; 4 |]
  and m2 = rand [| 4; 5 |] in
  Check.value
    "2D dot_general = Ops.dot"
    ~expected:(Ops.dot m1 m2)
    (Ops.dot_general ~contracting:([ 1 ], [ 0 ]) m1 m2);
  (* 3D batched matmul with negative axes *)
  let a3 = rand [| 2; 3; 4 |]
  and b3 = rand [| 2; 4; 5 |] in
  let c3 = Ops.dot_general ~contracting:([ -1 ], [ -2 ]) ~batch:([ 0 ], [ 0 ]) a3 b3 in
  Check.bool "3D batched matmul shape" (Ops.shape c3 = [| 2; 3; 5 |]);
  Check.array
    "3D batched matmul matches ref"
    ~expected:
      (ref_dot_general
         ~contracting:([ 2 ], [ 1 ])
         ~batch:([ 0 ], [ 0 ])
         (Ops.to_ndarray a3)
         (Ops.to_ndarray b3))
    (Ops.to_ndarray c3);
  (* 4D/5D multi-batch, multi-contracting, non-sorted axes *)
  let x5 = rand [| 2; 3; 4; 5; 6 |]
  and y5 = rand [| 4; 2; 6; 7; 3 |] in
  let cx = [ 4; 1 ]
  and cy = [ 2; 4 ]
  and bx = [ 2; 0 ]
  and by = [ 0; 1 ] in
  let z5 = Ops.dot_general ~contracting:(cx, cy) ~batch:(bx, by) x5 y5 in
  Check.bool "5D non-sorted shape" (Ops.shape z5 = [| 4; 2; 5; 7 |]);
  Check.array
    "5D non-sorted matches ref"
    ~expected:
      (ref_dot_general
         ~contracting:(cx, cy)
         ~batch:(bx, by)
         (Ops.to_ndarray x5)
         (Ops.to_ndarray y5))
    (Ops.to_ndarray z5);
  (* Zero-sized contracting dim *)
  let zx = Ops.ones [| 2; 0; 3 |]
  and zy = Ops.ones [| 2; 4; 0 |] in
  let zz = Ops.dot_general ~contracting:([ 1 ], [ 2 ]) ~batch:([ 0 ], [ 0 ]) zx zy in
  Check.value "zero contracting dim gives zeros" ~expected:(Ops.zeros [| 2; 3; 4 |]) zz;
  (* Zero-sized free / batch dims *)
  let ezx = Ops.zeros [| 0; 3; 4 |]
  and ezy = Ops.zeros [| 0; 4; 5 |] in
  let ezz = Ops.dot_general ~contracting:([ 2 ], [ 1 ]) ~batch:([ 0 ], [ 0 ]) ezx ezy in
  Check.bool "zero batch dim shape" (Ops.shape ezz = [| 0; 3; 5 |]);
  let efx = Ops.zeros [| 2; 0; 4 |]
  and efy = Ops.ones [| 2; 4; 5 |] in
  let efz = Ops.dot_general ~contracting:([ 2 ], [ 1 ]) ~batch:([ 0 ], [ 0 ]) efx efy in
  Check.bool "zero free dim shape" (Ops.shape efz = [| 2; 0; 5 |]);
  (* Error cases *)
  let is_invalid_arg = function
    | Invalid_argument _ -> true
    | _ -> false
  in
  let na = Ops.to_ndarray a3
  and nb = Ops.to_ndarray b3 in
  Check.raises ~matches:is_invalid_arg "Ndarray: batch count mismatch" (fun () ->
    Ndarray.dot_general ~contracting:([ 2 ], [ 1 ]) ~batch:([ 0 ], []) na nb);
  Check.raises ~matches:is_invalid_arg "Ndarray: contracting count mismatch" (fun () ->
    Ndarray.dot_general ~contracting:([ 2 ], [ 1; 2 ]) ~batch:([ 0 ], [ 0 ]) na nb);
  Check.raises ~matches:is_invalid_arg "Ndarray: overlap batch/contract" (fun () ->
    Ndarray.dot_general ~contracting:([ 0 ], [ 0 ]) ~batch:([ 0 ], [ 0 ]) na nb);
  Check.raises ~matches:is_invalid_arg "Ndarray: dim mismatch" (fun () ->
    Ndarray.dot_general ~contracting:([ 1 ], [ 1 ]) ~batch:([ 0 ], [ 0 ]) na nb);
  Check.raises ~matches:Check.is_type_error "Ops: batch count mismatch" (fun () ->
    Ops.dot_general ~contracting:([ 2 ], [ 1 ]) ~batch:([ 0 ], []) a3 b3);
  Check.raises ~matches:Check.is_type_error "Ops: overlap batch/contract" (fun () ->
    Ops.dot_general ~contracting:([ 0 ], [ 0 ]) ~batch:([ 0 ], [ 0 ]) a3 b3);
  Check.raises ~matches:Check.is_type_error "Ops: duplicate contracting" (fun () ->
    Ops.dot_general ~contracting:([ 1; 1 ], [ 1; 2 ]) a3 b3);
  Check.raises ~matches:Check.is_type_error "Ops: out of range axis" (fun () ->
    Ops.dot_general ~contracting:([ 5 ], [ 1 ]) a3 b3);
  Check.raises ~matches:Check.is_type_error "Ops: contracting dim mismatch" (fun () ->
    Ops.dot_general ~contracting:([ 1 ], [ 1 ]) ~batch:([ 0 ], [ 0 ]) a3 b3);
  Check.raises ~matches:Check.is_type_error "Ops: batch dim mismatch" (fun () ->
    Ops.dot_general
      ~contracting:([ 2 ], [ 1 ])
      ~batch:([ 0 ], [ 0 ])
      a3
      (rand [| 3; 4; 5 |]))
;;

(* 2. Ops.matmul upgrades *)
let () =
  let x2 = rand [| 3; 4 |]
  and y2 = rand [| 4; 5 |] in
  let g2 = Ir.make (fun x -> Ops.matmul x y2) x2 in
  Check.bool "2D matmul still emits dot" (prim_names g2 = [ "dot" ]);
  let x3 = rand [| 2; 3; 4 |]
  and y3 = rand [| 2; 4; 5 |] in
  Check.value
    "3D matmul = dot_general"
    ~expected:(Ops.dot_general ~contracting:([ 2 ], [ 1 ]) ~batch:([ 0 ], [ 0 ]) x3 y3)
    (Ops.matmul x3 y3);
  (* Broadcasted leading batch dims *)
  let bx = rand [| 2; 1; 3; 4 |]
  and by = rand [| 1; 5; 4; 6 |] in
  let bxy = Ops.matmul bx by in
  Check.bool "broadcasted matmul shape" (Ops.shape bxy = [| 2; 5; 3; 6 |]);
  Check.value
    "broadcasted matmul matches explicit broadcast"
    ~expected:
      (Ops.dot_general
         ~contracting:([ 3 ], [ 2 ])
         ~batch:([ 0; 1 ], [ 0; 1 ])
         (Ops.broadcast_to ~shape:[| 2; 5; 3; 4 |] bx)
         (Ops.broadcast_to ~shape:[| 2; 5; 4; 6 |] by))
    bxy;
  let m2 = rand [| 3; 4 |]
  and b3 = rand [| 2; 4; 5 |] in
  Check.value
    "2D @ 3D matmul"
    ~expected:
      (Ops.dot_general
         ~contracting:([ 2 ], [ 1 ])
         ~batch:([ 0 ], [ 0 ])
         (Ops.broadcast_to ~shape:[| 2; 3; 4 |] m2)
         b3)
    (Ops.matmul m2 b3);
  (* Rank-1 with rank-3 *)
  let v1 = rand [| 4 |] in
  let mv = Ops.matmul v1 b3 in
  Check.bool "1D @ 3D shape" (Ops.shape mv = [| 2; 5 |]);
  Check.value
    "1D @ 3D matches dot_general"
    ~expected:(Ops.dot_general ~contracting:([ 0 ], [ 1 ]) v1 b3)
    mv;
  let vm = Ops.matmul x3 v1 in
  Check.bool "3D @ 1D shape" (Ops.shape vm = [| 2; 3 |]);
  Check.value
    "3D @ 1D matches dot_general"
    ~expected:(Ops.dot_general ~contracting:([ 2 ], [ 0 ]) x3 v1)
    vm
;;

(* 3. Autodiff: JVP finite-difference, grad, jacrev vs jacfwd, hessian *)
let () =
  let u = rand [| 3 |]
  and v = rand [| 4 |] in
  Check.bin "outer product" (Ops.dot_general ~contracting:([], [])) u v;
  Check.bin "inner product" (Ops.dot_general ~contracting:([ 0 ], [ 0 ])) u (rand [| 3 |]);
  let a2 = rand [| 3; 4 |]
  and b2 = rand [| 4; 2 |] in
  Check.bin "2D matmul" (Ops.dot_general ~contracting:([ 1 ], [ 0 ])) a2 b2;
  let a3 = rand [| 2; 3; 4 |]
  and b3 = rand [| 2; 4; 5 |] in
  Check.bin
    "3D batched matmul"
    (Ops.dot_general ~contracting:([ 2 ], [ 1 ]) ~batch:([ 0 ], [ 0 ]))
    a3
    b3;
  Check.bin "Ops.matmul 3D" Ops.matmul a3 b3;
  let bx = rand [| 2; 1; 3; 4 |]
  and by = rand [| 1; 3; 4; 2 |] in
  Check.bin "Ops.matmul broadcasted 4D" Ops.matmul bx by;
  (* Non-sorted multi-batch + multi-contracting *)
  let x4 = rand [| 2; 3; 4; 5 |]
  and y5 = rand [| 4; 5; 2; 3; 7 |] in
  let contract_4d5d x y =
    Ops.dot_general ~contracting:([ 3; 1 ], [ 1; 3 ]) ~batch:([ 2; 0 ], [ 0; 2 ]) x y
  in
  Check.bin "4D/5D non-sorted dot_general" contract_4d5d x4 y5;
  (* grad, jacrev vs jacfwd, hessian *)
  let w = rand [| 4; 5; 2; 3; 7 |] in
  let f x = Ops.(contract_4d5d x w |> sin |> reduce_sum) in
  let jf = Ad.jacfwd (fun x -> contract_4d5d x w) x4 in
  let jr = Ad.jacrev (fun x -> contract_4d5d x w) x4 in
  Check.value
    ~rtol:1e-10
    ~atol:1e-10
    "jacrev = jacfwd on non-sorted dot_general"
    ~expected:jf
    jr;
  let y_grad = Ad.grad f x4 in
  let h = Ad.hessian f x4 in
  Check.bool "grad shape" (Ops.shape y_grad = Ops.shape x4);
  Check.bool "hessian shape" (Ops.shape h = [| 2; 3; 4; 5; 2; 3; 4; 5 |]);
  Check.value
    ~rtol:1e-10
    ~atol:1e-10
    "hessian = jacrev(grad)"
    ~expected:(Ad.jacrev (Ad.grad f) x4)
    h;
  (* grad wrt both args via pair tree *)
  let loss (x, y) = Ops.(contract_4d5d x y |> square |> reduce_sum) in
  let gx, gy = Ad.grad_tree ~wrt:Tree.(pair value value) loss (x4, y5) in
  let dx = rand ~lo:(-1.) ~hi:1. (Ops.shape x4)
  and dy = rand ~lo:(-1.) ~hi:1. (Ops.shape y5) in
  let _, dir_jvp =
    Ad.jvp_tree ~input:Tree.(pair value value) ~output:Tree.value loss (x4, y5) (dx, dy)
  in
  let dir_vjp = Ops.(reduce_sum (gx * dx) + reduce_sum (gy * dy)) in
  Check.value ~rtol:1e-10 ~atol:1e-10 "vjp agrees with jvp" ~expected:dir_jvp dir_vjp;
  (* Zero-sized dim AD *)
  let zx = Ops.zeros [| 2; 0; 3 |]
  and zy = Ops.ones [| 2; 3; 4 |] in
  let zloss x =
    Ops.(dot_general ~contracting:([ 2 ], [ 1 ]) ~batch:([ 0 ], [ 0 ]) x zy |> reduce_sum)
  in
  Check.bool "grad zero free dim shape" (Ops.shape (Ad.grad zloss zx) = [| 2; 0; 3 |])
;;

(* 4. Vmap tests *)
let () =
  let loop ?(axis = 0) ?(out = 0) f x =
    let n = (Ops.shape x).(axis) in
    let at i = Ops.slice ~axis ~start:i ~stop:(i + 1) x |> Ops.squeeze ~axes:[ axis ] in
    List.init n (fun i -> at i |> f) |> Ops.stack ~axis:out
  in
  let same ?(axis = 0) ?(out = 0) name f x =
    Check.value
      ~rtol:1e-10
      ~atol:1e-10
      name
      ~expected:(loop ~axis ~out f x)
      (Vmap.vmap ~in_axis:axis ~out_axis:out f x)
  in
  let n = 5 in
  let x4 = rand [| n; 2; 3; 4; 5 |]
  and y_fixed = rand [| 4; 5; 2; 3; 6 |] in
  let dg x y =
    Ops.dot_general ~contracting:([ 3; 1 ], [ 1; 3 ]) ~batch:([ 2; 0 ], [ 0; 2 ]) x y
  in
  same "vmap left batched axis 0" (fun x -> dg x y_fixed) x4;
  same
    ~axis:2
    ~out:1
    "vmap left batched axis 2 -> out 1"
    (fun x -> dg x y_fixed)
    (rand [| 2; 3; n; 4; 5 |]);
  let x_fixed = rand [| 2; 3; 4; 5 |]
  and y5 = rand [| n; 4; 5; 2; 3; 6 |] in
  same "vmap right batched axis 0" (fun y -> dg x_fixed y) y5;
  same
    ~axis:3
    ~out:(-1)
    "vmap right batched axis 3 -> out -1"
    (fun y -> dg x_fixed y)
    (rand [| 4; 5; 2; n; 3; 6 |]);
  (* Both batched *)
  let p = Tree.(pair value value) in
  let both_batched =
    Vmap.vmap_tree
      ~in_axes:[ Some 1; Some 2 ]
      ~out_axis:0
      ~input:p
      ~output:Tree.value
      (fun (x, y) -> dg x y)
      (rand [| 2; n; 3; 4; 5 |], rand [| 4; 5; n; 2; 3; 6 |])
  in
  let bx_in = rand [| 2; n; 3; 4; 5 |]
  and by_in = rand [| 4; 5; n; 2; 3; 6 |] in
  let expected_both =
    List.init n (fun i ->
      let xi =
        Ops.slice ~axis:1 ~start:i ~stop:(i + 1) bx_in |> Ops.squeeze ~axes:[ 1 ]
      in
      let yi =
        Ops.slice ~axis:2 ~start:i ~stop:(i + 1) by_in |> Ops.squeeze ~axes:[ 2 ]
      in
      dg xi yi)
    |> Ops.stack ~axis:0
  in
  Check.value
    ~rtol:1e-10
    ~atol:1e-10
    "vmap both batched non-sorted"
    ~expected:expected_both
    (Vmap.vmap_tree
       ~in_axes:[ Some 1; Some 2 ]
       ~out_axis:0
       ~input:p
       ~output:Tree.value
       (fun (x, y) -> dg x y)
       (bx_in, by_in));
  ignore both_batched;
  (* Nested vmap + vmap(grad) *)
  let xs = rand [| 3; 4; 2; 3 |] in
  let w = rand [| 2; 3; 5 |] in
  let per_item x = Ops.dot_general ~contracting:([ 0; 1 ], [ 0; 1 ]) x w in
  let nested = Vmap.vmap (Vmap.vmap per_item) xs in
  let expected_nested = Ops.dot_general ~contracting:([ 2; 3 ], [ 0; 1 ]) xs w in
  Check.value
    ~rtol:1e-10
    ~atol:1e-10
    "nested vmap dot_general"
    ~expected:expected_nested
    nested;
  let scalar_loss x = Ops.(per_item x |> sin |> reduce_sum) in
  let x_grad = rand [| 4; 2; 3 |] in
  same "vmap(grad) dot_general" (Ad.grad scalar_loss) x_grad;
  Check.value
    ~rtol:1e-10
    ~atol:1e-10
    "grad(sum(vmap)) dot_general"
    ~expected:(Ad.grad (fun xs -> loop scalar_loss xs |> Ops.reduce_sum) x_grad)
    (Ad.grad (fun xs -> Vmap.vmap scalar_loss xs |> Ops.reduce_sum) x_grad);
  (* Verify Vmap of Ops.dot emits single dot_general eqn *)
  let g_vmap_dot =
    Ir.make_tree
      ~input:p
      ~output:Tree.value
      (fun xy ->
         Vmap.vmap_tree ~input:p ~output:Tree.value (fun (a, b) -> Ops.dot a b) xy)
      (rand [| 4; 2; 3 |], rand [| 4; 3; 5 |])
  in
  Check.bool
    "vmap(dot) emits 1 dot_general eqn"
    (prim_names g_vmap_dot = [ "dot_general" ]);
  (* Verify Batching.missing_rules has no missing rules *)
  let missing = Batching.missing_rules () in
  Check.bool
    "every builtin has a vmap rule"
    (List.map Prim.name Builtin.all |> List.for_all (fun n -> not (List.mem n missing)))
;;

(* 5. Pass.optimize & Analysis.flops *)
let () =
  let x = rand [| 2; 3; 4 |]
  and y = rand [| 2; 4; 5 |] in
  let g_cse =
    Ir.make_tree
      ~input:Tree.(pair value value)
      ~output:Tree.value
      (fun (a, b) ->
         let d1 = Ops.dot_general ~contracting:([ 2 ], [ 1 ]) ~batch:([ 0 ], [ 0 ]) a b in
         let d2 = Ops.dot_general ~contracting:([ 2 ], [ 1 ]) ~batch:([ 0 ], [ 0 ]) a b in
         Ops.(d1 + d2))
      (x, y)
  in
  Check.bool "before cse: 3 eqns" (List.length g_cse.eqns = 3);
  let g_opt = Pass.optimize g_cse in
  Check.bool "after optimize (cse): 2 eqns" (prim_names g_opt = [ "dot_general"; "add" ]);
  Check.value
    "optimized matches"
    ~expected:(Ir.run g_cse [ x; y ] |> List.hd)
    (Ir.run g_opt [ x; y ] |> List.hd);
  (* Constant folding *)
  let c1 = Ops.ones [| 2; 3 |]
  and c2 = Ops.full [| 3; 2 |] 2. in
  let g_const =
    Ir.make
      (fun a -> Ops.(a + dot_general ~contracting:([ 1 ], [ 0 ]) c1 c2))
      (rand [| 2; 2 |])
  in
  let g_const_opt = Pass.optimize g_const in
  Check.bool "constant-folded dot_general" (prim_names g_const_opt = [ "add" ]);
  (* Analysis.flops *)
  let g_batched =
    Ir.make_tree
      ~input:Tree.(pair value value)
      ~output:Tree.value
      (fun (a, b) ->
         Ops.dot_general ~contracting:([ 2 ], [ 1 ]) ~batch:([ 0 ], [ 0 ]) a b)
      (x, y)
  in
  Check.bool
    "flops batched matmul [2;3;4] x [2;4;5] = 2*2*3*5*4 = 240"
    (Analysis.flops g_batched = 240);
  let g_outer =
    Ir.make_tree
      ~input:Tree.(pair value value)
      ~output:Tree.value
      (fun (a, b) -> Ops.dot_general ~contracting:([], []) a b)
      (rand [| 3 |], rand [| 4 |])
  in
  Check.bool "flops outer product [3] x [4] = 12" (Analysis.flops g_outer = 12);
  let g_multi_c =
    Ir.make_tree
      ~input:Tree.(pair value value)
      ~output:Tree.value
      (fun (a, b) -> Ops.dot_general ~contracting:([ 1; 2 ], [ 0; 1 ]) a b)
      (rand [| 2; 3; 4 |], rand [| 3; 4; 5 |])
  in
  Check.bool
    "flops multi-contracting [2;3;4] x [3;4;5] = 2*(2*5)*(3*4) = 240"
    (Analysis.flops g_multi_c = 240)
;;

let () = Check.finish ()
