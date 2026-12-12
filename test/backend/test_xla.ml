(* Each function runs eagerly and through the XLA backend; results must match. *)

open Tracer

let failures = ref 0

let report name ok detail =
  if ok
  then Printf.printf "ok   %s\n" name
  else (
    incr failures;
    Printf.printf "FAIL %s: %s\n" name detail)
;;

let ieee_equal (got : Ndarray.t) (want : Ndarray.t) =
  Ndarray.shape got = Ndarray.shape want
  &&
  let ga = Ndarray.to_array got
  and wa = Ndarray.to_array want in
  Array.for_all2
    (fun g w ->
       if Float.is_nan w
       then Float.is_nan g
       else (not (Float.is_nan g)) && Int64.bits_of_float g = Int64.bits_of_float w)
    ga
    wa
;;

let check_ieee xla name f x =
  match Ops.to_ndarray (Compile.compile ~backend:xla f x) with
  | got ->
    let want = Ops.to_ndarray (f x) in
    report
      name
      (ieee_equal got want)
      (Printf.sprintf
         "expected %s, got %s"
         (Ops.to_string (Ops.of_ndarray want))
         (Ops.to_string (Ops.of_ndarray got)))
  | exception e -> report name false (Printexc.to_string e)
;;

let check xla name f x =
  match Ops.to_ndarray (Compile.compile ~backend:xla f x) with
  | got ->
    let want = Ops.to_ndarray (f x) in
    report
      name
      (Ndarray.allclose ~rtol:1e-12 ~atol:1e-12 got want)
      (Printf.sprintf
         "expected %s, got %s"
         (Ops.to_string (Ops.of_ndarray want))
         (Ops.to_string (Ops.of_ndarray got)))
  | exception e -> report name false (Printexc.to_string e)
;;

let m = Ops.array ~shape:[| 2; 3 |] [| 0.5; -1.; 2.; 3.; -0.25; 1.5 |]
let v = Ops.array [| -1.5; 0.; 2. |]

let elementwise =
  Ops.
    [ ("add", fun x -> x + x)
    ; ("sub", fun x -> x - scalar 1.)
    ; ("mul", fun x -> x * x)
    ; ("div", fun x -> x / scalar 4.)
    ; ("max", fun x -> maximum x (scalar 0.5))
    ; ("min", fun x -> minimum x (scalar 0.5))
    ; ("greater", fun x -> x > scalar 0.)
    ; ("less", fun x -> x < scalar 0.)
    ; "neg", neg
    ; "sin", sin
    ; "cos", cos
    ; "exp", exp
    ; ("log", fun x -> log (abs x + scalar 1.))
    ; ("sqrt", fun x -> sqrt (abs x))
    ; "integer_pow 5", integer_pow ~exponent:5
    ; "integer_pow 0", integer_pow ~exponent:0
    ; ("integer_pow -2", fun x -> integer_pow ~exponent:(-2) (x + scalar 3.))
    ; ("select", fun x -> select x (sin x) (cos x))
    ; "tanh", tanh
    ; "logistic", logistic
    ]
;;

let structural =
  Ops.
    [ ("matmul", fun x -> matmul x (transpose x))
    ; ( "dot_general batched"
      , fun x ->
          let b = stack [ x; x + scalar 1. ] in
          dot_general ~contracting:([ 2 ], [ 2 ]) ~batch:([ 0 ], [ 0 ]) b b
          |> reduce_sum ~axes:[ 0 ] )
    ; ( "large hoisted const"
      , fun x ->
          let big =
            Ndarray.init [| 3; 32 |] (fun i -> float (Int.mul i 7 mod 13) -. 5.)
            |> of_ndarray
          in
          matmul (matmul x big) (transpose big) )
    ; ("reduce_sum all", fun x -> reduce_sum x)
    ; ("reduce_sum axis 1", fun x -> reduce_sum ~axes:[ 1 ] x)
    ; ("reduce_max axis 0", fun x -> reduce_max ~axes:[ 0 ] x)
    ; "mean keepdims", mean ~axes:[ 1 ] ~keepdims:true
    ; "broadcast_to", broadcast_to ~shape:[| 4; 2; 3 |]
    ; ("broadcast row", fun x -> x + array [| 1.; 2.; 3. |])
    ; ("transpose", fun x -> transpose x)
    ; "reshape", reshape ~shape:[| 3; 2 |]
    ; ("concatenate", fun x -> concatenate ~axis:1 [ x; sin x ])
    ; ("slice", fun x -> slice ~axis:1 ~start:1 ~stop:3 x)
    ; ("stack", fun x -> stack [ x; x ])
    ; ("const array", fun x -> x * array ~shape:[| 1; 3 |] [| 1.; Float.infinity; -0. |])
    ; ( "scientific float const"
      , fun x -> x * array ~shape:[| 1; 3 |] [| 1e-8; -1e-8; 1e20 |] )
    ]
;;

let control =
  [ ("cond then", fun x -> Control.cond Ops.(reduce_sum x) ~then_:Ops.sin ~else_:Ops.cos x)
  ; ( "cond else"
    , fun x -> Control.cond Ops.(neg (reduce_sum x)) ~then_:Ops.sin ~else_:Ops.cos x )
  ; ( "while with captures"
    , fun x ->
        let limit = Ops.(reduce_sum (abs x) * scalar 50.) in
        Control.while_loop
          ~cond:(fun c -> Ops.(limit - reduce_sum (abs c)))
          ~body:(fun c -> Ops.((c * scalar 2.) + x))
          x )
  ; ( "nested jit"
    , fun x ->
        let inner = Compile.compile ~backend:Compile.jit (fun y -> Ops.(sin y * y)) in
        Ops.(inner x + inner (x * scalar 2.)) )
  ]
;;

let ad =
  [ "grad", Ad.grad (fun x -> Ops.(reduce_sum (sin x * x)))
  ; ( "grad of grad"
    , Ad.grad (fun x -> Ops.(reduce_sum (Ad.grad (fun y -> reduce_sum (exp y * y)) x))) )
  ; "vmap of grad", Vmap.vmap (Ad.grad (fun x -> Ops.(reduce_sum (tanh x))))
  ; ( "grad through cond"
    , Ad.grad (fun x ->
        Control.cond
          Ops.(reduce_sum x)
          ~then_:Ops.(fun x -> reduce_sum (sin x))
          ~else_:Ops.reduce_sum
          x) )
  ]
;;

(* jit (grad loss): an MLP step compiled whole; its loss must go down. *)
let training xla =
  let w1 = Ops.(array ~shape:[| 1; 8 |] (Array.init 8 (fun i -> (float i /. 4.) -. 1.)))
  and w2 =
    Ops.(array ~shape:[| 8; 1 |] (Array.init 8 (fun i -> 0.5 -. (float i /. 8.))))
  in
  let x = Ops.(reshape ~shape:[| 16; 1 |] (linspace (-2.) 2. 16)) in
  let y = Ops.sin x in
  let params = Tree.(pair value value) in
  let loss (w1, w2) = Ops.(mean (square (matmul (tanh (matmul x w1)) w2 - y))) in
  let step p =
    let g1, g2 = Ad.grad_tree ~wrt:params loss p in
    let w1, w2 = p in
    Ops.(w1 - (scalar 0.1 * g1), w2 - (scalar 0.1 * g2))
  in
  let run backend =
    let step = Compile.compile_tree ~backend ~input:params ~output:params step in
    let rec go n p = if n = 0 then p else go (n - 1) (step p) in
    go 200 (w1, w2)
  in
  let (a1, a2), (b1, b2) = run xla, run Compile.eager in
  let close a b = Ops.allclose ~rtol:1e-9 ~atol:1e-12 a b in
  report "mlp: 200 jitted steps match eager" (close a1 b1 && close a2 b2) "params differ";
  let l0 = Ops.to_float (loss (w1, w2))
  and l1 = Ops.to_float (loss (a1, a2)) in
  report "mlp: loss goes down" (l1 < l0 /. 2.) (Printf.sprintf "%g -> %g" l0 l1)
;;

let tests xla =
  List.iter (fun (name, f) -> check xla name f v) elementwise;
  List.iter (fun (name, f) -> check xla ("2d " ^ name) f m) elementwise;
  List.iter (fun (name, f) -> check xla name f m) structural;
  List.iter (fun (name, f) -> check xla name f v) control;
  List.iter (fun (name, f) -> check xla name f v) ad;
  (* Under a transformation the backend binds a Call, like jit. *)
  check
    xla
    "grad of xla-compiled"
    (fun x ->
       Ad.grad (fun x -> Ops.reduce_sum (Compile.compile ~backend:xla Ops.sin x)) x)
    v;
  training xla;
  (* IEEE-754 maximum/minimum/relu/reduce_max with NaN and signed zero *)
  let max_lhs = Ops.array [| Float.nan; 1.; -0.; 0. |] in
  let max_rhs = Ops.array [| 1.; Float.nan; 0.; -0. |] in
  check_ieee xla "ieee maximum nan and +-0" (fun x -> Ops.maximum x max_rhs) max_lhs;
  check_ieee xla "ieee minimum nan and +-0" (fun x -> Ops.minimum x max_rhs) max_lhs;
  check_ieee
    xla
    "ieee relu nan and +-0"
    Ops.relu
    (Ops.array [| Float.nan; -1.; -0.; 0.; 1. |]);
  check_ieee
    xla
    "ieee reduce_max [nan; 1]"
    (Ops.reduce_max ~axes:[ 0 ])
    (Ops.array [| Float.nan; 1. |]);
  check_ieee
    xla
    "ieee reduce_max [1; nan]"
    (Ops.reduce_max ~axes:[ 0 ])
    (Ops.array [| 1.; Float.nan |]);
  check_ieee
    xla
    "ieee reduce_max [-0; +0]"
    (Ops.reduce_max ~axes:[ 0 ])
    (Ops.array [| -0.; 0. |]);
  let max_pair =
    Compile.compile_tree
      ~backend:xla
      ~input:Tree.(pair value value)
      ~output:Tree.(pair value value)
      (fun (a, b) -> Ops.(maximum a b, maximum b a))
  in
  [ Float.nan, 1.; 1., Float.nan; -0., 0.; 0., -0. ]
  |> List.iter (fun (a, b) ->
    let va = Ops.scalar a
    and vb = Ops.scalar b in
    let g1, g2 = max_pair (va, vb) in
    let w1, w2 = Ops.(maximum va vb, maximum vb va) in
    report
      (Printf.sprintf "ieee cse maximum(%h, %h)" a b)
      (ieee_equal (Ops.to_ndarray g1) (Ops.to_ndarray w1)
       && ieee_equal (Ops.to_ndarray g2) (Ops.to_ndarray w2))
      (Printf.sprintf
         "got (%s, %s), want (%s, %s)"
         (Ops.to_string g1)
         (Ops.to_string g2)
         (Ops.to_string w1)
         (Ops.to_string w2)))
;;

let () =
  match Backend.Xla.of_env () with
  | None -> print_endline "skip xla tests: TINY_ML_PJRT_PLUGIN is unset"
  | Some xla ->
    tests xla;
    if !failures > 0 then exit 1
;;
