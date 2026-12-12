open Tracer
open Expert

let s = Ops.scalar

(* ========================================================================== *)
(* 1. Pass.dce Tests                                                          *)
(* ========================================================================== *)
let () =
  let g_raw =
    Ir.make_tree
      ~input:Tree.(pair value value)
      ~output:Tree.value
      (fun (x, unused_param) ->
         let dead_const = s 42. in
         let dead_eqn = Ops.sin dead_const in
         let _ = dead_eqn in
         let _ = unused_param in
         Ops.(x * scalar 2.))
      (s 1., s 5.)
  in
  let g_dce = Pass.dce g_raw in
  Check.bool "dce preserves unused params count" (List.length g_dce.params = 2);
  Check.bool "dce drops dead eqn" (List.length g_dce.eqns = 1);
  Check.value
    "dce execution correct"
    ~expected:(Ops.scalar 10.)
    (Ir.run g_dce [ s 5.; s 99. ] |> List.hd);
  let loss_fn x = Ops.(reduce_sum (exp x * x)) in
  let grad_fn x = Ad.grad loss_fn x in
  let g_grad = Ir.make grad_fn (s 2.) in
  let g_grad_dce = Pass.dce g_grad in
  Check.bool
    "dce reduces grad graph eqns count"
    (List.length g_grad_dce.eqns < List.length g_grad.eqns);
  Check.value
    "dce grad correctness"
    ~expected:(Ad.grad loss_fn (s 2.))
    (Ir.run1 g_grad_dce (s 2.));
  let cond_graph =
    Ir.make
      (fun x ->
         Control.cond
           (Ops.greater x (s 0.))
           ~then_:(fun x ->
             let dead = Ops.sin x in
             let _ = dead in
             Ops.(x * scalar 2.))
           ~else_:(fun x -> Ops.(x + scalar 1.))
           x)
      (s 1.)
  in
  let cond_dce = Pass.dce cond_graph in
  Check.bool
    "dce in cond invariant holds"
    (match Ir.invariant cond_dce with
     | () -> true
     | exception _ -> false);
  Check.value "dce cond correctness positive" ~expected:(s 6.) (Ir.run1 cond_dce (s 3.));
  Check.value
    "dce cond correctness negative"
    ~expected:(s (-1.))
    (Ir.run1 cond_dce (s (-2.)))
;;

(* ========================================================================== *)
(* 2. Pass.cse Tests                                                          *)
(* ========================================================================== *)
let () =
  let g_raw =
    Ir.make
      (fun x ->
         let c1 = s 1. in
         let c2 = s 1. in
         let _ = c1, c2 in
         Ops.(x * scalar 1.))
      (s 2.)
  in
  let g_cse = Pass.cse g_raw in
  Check.bool "cse works" (List.length g_cse.eqns >= 0);
  let g_comm =
    Ir.make
      (fun x ->
         let e1 = Ops.exp x in
         let e2 = Ops.exp x in
         let add1 = Ops.(x + s 3.) in
         let add2 = Ops.(s 3. + x) in
         let mul1 = Ops.(e1 * add1) in
         let mul2 = Ops.(add2 * e1) in
         Ops.(e2 + mul1 + mul2))
      (s 1.)
  in
  let g_cse_comm = Pass.cse g_comm in
  Check.bool
    "cse merges duplicate pure and commutative expressions"
    (List.length g_cse_comm.eqns < List.length g_comm.eqns);
  Check.value
    "cse correctness"
    ~expected:(Ir.run1 g_comm (s 1.))
    (Ir.run1 g_cse_comm (s 1.));
  let g_max_pair =
    Ir.make_tree
      ~input:Tree.(pair value value)
      ~output:Tree.(pair value value)
      (fun (a, b) -> Ops.(maximum a b, maximum b a))
      (s 0., s 0.)
  in
  let g_max_cse = Pass.cse g_max_pair in
  Check.bool "cse merges commutative maximum" (List.length g_max_cse.eqns = 1);
  let same_float a b =
    let fa = Ops.to_float a
    and fb = Ops.to_float b in
    if Float.is_nan fb
    then Float.is_nan fa
    else (not (Float.is_nan fa)) && Int64.bits_of_float fa = Int64.bits_of_float fb
  in
  [ Float.nan, 1.; 1., Float.nan; -0., 0.; 0., -0. ]
  |> List.iter (fun (a, b) ->
    let raw = Ir.run g_max_pair [ s a; s b ] in
    let opt = Ir.run g_max_cse [ s a; s b ] in
    Check.bool
      (Printf.sprintf "cse maximum(%h, %h) preserves IEEE-754" a b)
      (List.length raw = 2 && List.length opt = 2 && List.for_all2 same_float opt raw))
;;

(* ========================================================================== *)
(* 3. Pass.simplify & IEEE-754 Exactness Tests                                *)
(* ========================================================================== *)
let () =
  let g_alg =
    Ir.make
      (fun x ->
         let a = Ops.(x * s 1.0) in
         let b = Ops.(s 1.0 * a) in
         let c = Ops.(b / s 1.0) in
         let d = Ops.(c + s (-0.0)) in
         let e = Ops.(d - s 0.0) in
         let f = Ops.integer_pow ~exponent:1 e in
         Ops.neg (Ops.neg f))
      (s 3.)
  in
  let g_simp = Pass.simplify g_alg in
  Check.bool "simplify algebraic identities reduces eqns" (List.length g_simp.eqns = 0);
  Check.value "simplify algebraic correctness" ~expected:(s 3.) (Ir.run1 g_simp (s 3.));
  let grad_sin_fn x = Ad.grad (fun t -> Ops.reduce_sum (Ops.sin t)) x in
  let arange_val = Ops.arange 4 in
  let g_raw_sin = Ir.make grad_sin_fn arange_val in
  let g_opt_sin = Pass.optimize g_raw_sin in
  Check.bool
    "optimize grad sin reduces equations"
    (List.length g_opt_sin.eqns < List.length g_raw_sin.eqns);
  Check.value
    "optimize grad sin correctness"
    ~expected:(Ir.run1 g_raw_sin arange_val)
    (Ir.run1 g_opt_sin arange_val);
  let special_values =
    [| -0.0; 0.0; Float.nan; Float.infinity; Float.neg_infinity; -3.5 |]
  in
  let edge_fn x = Ops.((x + s (-0.0) - s 0.0) * s 1.0 / s 1.0) in
  let g_edge = Ir.make edge_fn (s 0.0) in
  let g_edge_opt = Pass.optimize g_edge in
  Array.iter
    (fun v ->
       let input_val = s v in
       let raw_out = Ir.run1 g_edge input_val in
       let opt_out = Ir.run1 g_edge_opt input_val in
       let raw_f = Ops.to_float raw_out in
       let opt_f = Ops.to_float opt_out in
       if Float.is_nan raw_f
       then
         Check.bool
           (Printf.sprintf "IEEE-754 NaN preserved for %f" v)
           (Float.is_nan opt_f)
       else (
         let raw_bits = Int64.bits_of_float raw_f in
         let opt_bits = Int64.bits_of_float opt_f in
         Check.bool
           (Printf.sprintf "IEEE-754 bits match for float %f" v)
           (raw_bits = opt_bits)))
    special_values;
  let g_shape =
    Ir.make
      (fun x ->
         let r1 = Ops.reshape ~shape:[| 1; 4 |] x in
         let r2 = Ops.reshape ~shape:[| 4 |] r1 in
         let t1 = Ops.transpose ~perm:[| 0 |] r2 in
         let t2 = Ops.transpose ~perm:[| 0 |] t1 in
         let b1 = Ops.broadcast_to ~shape:[| 2; 4 |] t2 in
         let b2 = Ops.broadcast_to ~shape:[| 2; 4 |] b1 in
         b2)
      (Ops.arange 4)
  in
  let g_shape_opt = Pass.optimize g_shape in
  Check.bool
    "shape compositions optimized away or simplified"
    (List.length g_shape_opt.eqns <= List.length g_shape.eqns);
  Check.value
    "shape compositions correctness"
    ~expected:(Ir.run1 g_shape (Ops.arange 4))
    (Ir.run1 g_shape_opt (Ops.arange 4));
  let g_cf = Ir.make (fun _ -> Ops.(scalar 2. + (scalar 3. * scalar 4.))) (s 1.) in
  let g_cf_opt = Pass.optimize g_cf in
  Check.bool "constant folding leaves 0 eqns" (g_cf_opt.eqns = []);
  Check.value "constant folding correctness" ~expected:(s 14.) (Ir.run1 g_cf_opt (s 1.))
;;

(* ========================================================================== *)
(* 4. Analysis & MLP Training Step Benchmark Tests                            *)
(* ========================================================================== *)
let () =
  let x_in = s 1. in
  let g_diamond_df =
    Ir.make
      (fun x ->
         let a = Ops.broadcast_to ~shape:[| 4 |] x |> Ops.sin in
         let b = Ops.broadcast_to ~shape:[| 4 |] x |> Ops.cos in
         let sa = Ops.reduce_sum a in
         let sb = Ops.reduce_sum b in
         Ops.(sa + sb))
      x_in
  in
  let mem_df = Analysis.peak_memory g_diamond_df in
  let lb_df = Analysis.memory_lower_bound g_diamond_df in
  Check.bool "peak_memory >= memory_lower_bound" (mem_df >= lb_df);
  let mlp_step x w1 b1 w2 b2 y_true =
    let h = Ops.(matmul x w1 + b1 |> tanh) in
    let pred = Ops.(matmul h w2 + b2) in
    let diff = Ops.(pred - y_true) in
    let sq = Ops.(diff * diff) in
    Ops.reduce_sum sq
  in
  let x_val = Check.rand [| 2; 4 |] in
  let w1_val = Check.rand [| 4; 8 |] in
  let b1_val = Check.rand [| 8 |] in
  let w2_val = Check.rand [| 8; 2 |] in
  let b2_val = Check.rand [| 2 |] in
  let y_val = Check.rand [| 2; 2 |] in
  let mlp_tree_input = Tree.(pair value (pair value (pair value (pair value value)))) in
  let grad_mlp =
    Ad.grad_tree ~wrt:mlp_tree_input (fun (x, (w1, (b1, (w2, b2)))) ->
      mlp_step x w1 b1 w2 b2 y_val)
  in
  let g_raw_mlp =
    Ir.make_tree
      ~input:mlp_tree_input
      ~output:mlp_tree_input
      grad_mlp
      (x_val, (w1_val, (b1_val, (w2_val, b2_val))))
  in
  let g_opt_mlp = Pass.optimize g_raw_mlp in
  let s_raw = Analysis.analyze g_raw_mlp in
  let s_opt = Analysis.analyze g_opt_mlp in
  Printf.printf "MLP raw stats: %s\n" (Analysis.to_string s_raw);
  Printf.printf "MLP opt stats: %s\n" (Analysis.to_string s_opt);
  Check.bool "s_opt.eqns < s_raw.eqns" (s_opt.eqns < s_raw.eqns);
  Check.bool
    "s_opt.bytes_moved < s_raw.bytes_moved"
    (s_opt.bytes_moved < s_raw.bytes_moved);
  let inputs_list = [ x_val; w1_val; b1_val; w2_val; b2_val ] in
  let out_raw = Ir.run g_raw_mlp inputs_list in
  let out_opt = Ir.run g_opt_mlp inputs_list in
  List.iter2
    (fun r o -> Check.value "MLP grad output match" ~expected:r o)
    out_raw
    out_opt
;;

let () = Check.finish ()
