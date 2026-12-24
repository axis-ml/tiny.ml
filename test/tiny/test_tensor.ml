(* Client tests. Use only the public Tiny API. *)
open Tiny

let matrix x = Tensor.of_array ~shape:[| 1; 1 |] [| x |]

let type_error f =
  match catch f with
  | Error (Type_error message) -> message
  | Error e -> failwith (error_to_string e)
  | Ok _ -> failwith "expected a tensor type error"
;;

(* The loss, gradient and update are all exactly representable. *)
let () =
  let x = matrix 2.
  and target = matrix 4. in
  let loss w = Nn.mse (Tensor.matmul x w) target in
  let update w =
    let _, gradient = Tensor.value_and_grad ~f:loss w in
    Tensor.sub w (Tensor.scale gradient ~by:0.125)
  in
  let w = matrix 1. in
  let before, gradient = Tensor.value_and_grad ~f:loss w in
  assert (Tensor.to_float before = 4.);
  assert (Tensor.shape gradient = [| 1; 1 |]);
  assert (Tensor.to_float (Tensor.mean gradient) = -8.);
  let next = update w in
  assert (Tensor.allclose next (matrix 2.));
  assert (Tensor.to_float (loss w) = 4.);
  assert (Tensor.to_float (loss next) = 0.);
  let compiled = jit ~backend:Backend.interpreted update in
  assert (Tensor.allclose next (compiled w));
  assert (Tensor.allclose next (compiled next))
;;

let () =
  let check backend =
    let w = Param.create (matrix 1.) in
    let opt = Optim.sgd ~lr:0.125 () in
    let step (x, target) =
      let loss, grads =
        value_and_grad (fun () -> Nn.mse (Tensor.matmul x (Param.get w)) target)
      in
      Optim.step opt grads;
      loss
    in
    let step = jit_tree ~backend ~input:Tree.(pair value value) ~output:Tree.value step in
    let batch = matrix 2., matrix 4. in
    assert (Tensor.to_float (step batch) = 4.);
    assert (Tensor.allclose (Param.get w) (matrix 2.));
    assert (Tensor.to_float (step batch) = 0.)
  in
  check Backend.eager;
  check Backend.interpreted;
  match Sys.getenv_opt "TINY_ML_PJRT_PLUGIN" with
  | None | Some "" -> ()
  | Some _ -> check (Backend.default ())
;;

let () =
  let w = matrix 3. in
  ignore (type_error (fun () -> Tensor.to_float w));
  ignore (type_error (fun () -> Tensor.value_and_grad ~f:Tensor.square w));
  let calls = ref 0 in
  let f x =
    incr calls;
    Tensor.mean (Tensor.matmul x x)
  in
  for _ = 1 to 2 do
    let loss, g = Tensor.value_and_grad ~f w in
    assert (Tensor.to_float loss = 9.);
    assert (Tensor.allclose g (matrix 6.))
  done;
  assert (!calls = 2);
  let _, g = Tensor.value_and_grad ~f:(fun _ -> Tensor.scalar 7.) w in
  assert (Tensor.allclose g (matrix 0.))
;;

let () =
  let shape = [| 2; 3 |] in
  let data = [| -1.; 0.3; 0.5; 2.; -0.8; 1. |] in
  let input values = Tensor.of_array ~shape values in
  let f x = Tensor.(mean (sin x * square x)) in
  let _, grad = Tensor.value_and_grad ~f (input data) in
  let h = 1e-5 in
  let difference i =
    let eval delta =
      let values = Array.copy data in
      values.(i) <- values.(i) +. delta;
      Tensor.to_float (f (input values))
    in
    (eval h -. eval (-.h)) /. (2. *. h)
  in
  let expected = input (Array.init (Array.length data) difference) in
  assert (Tensor.allclose ~rtol:1e-7 ~atol:1e-9 expected grad)
;;

let () =
  let message =
    type_error (fun () ->
      Tensor.matmul (Tensor.zeros [| 2; 3 |]) (Tensor.zeros [| 4; 1 |]))
  in
  assert (
    message
    = "matmul: shapes f64[2,3] and f64[4,1] require matching inner dimensions, got 3 and \
       4");
  List.iter
    (fun shape -> ignore (type_error (fun () -> Tensor.of_array ~shape [| 1. |])))
    [ [| 2 |]; [| -1; -1 |]; [| max_int; max_int |] ];
  match Nn.mse (Tensor.ones [| 2; 1 |]) (Tensor.ones [| 2 |]) with
  | exception Invalid_argument _ -> ()
  | _ -> failwith "MSE broadcast incompatible targets"
;;

let () =
  let shape = [| 1; 1 |]
  and data = [| 3. |] in
  let x = Tensor.of_array ~shape data in
  data.(0) <- 8.;
  shape.(0) <- 2;
  (Tensor.shape x).(0) <- 3;
  (Tensor.to_array x).(0) <- 4.;
  let buffer = Tensor.to_ndarray x in
  let y = Tensor.of_ndarray buffer in
  Bigarray.Genarray.set buffer [| 0; 0 |] 5.;
  assert (Tensor.shape x = [| 1; 1 |]);
  assert (Tensor.allclose x (matrix 3.));
  assert (Tensor.allclose y (matrix 3.))
;;

let () =
  let target = [| 2; 3 |] in
  let f = jit ~backend:Backend.interpreted (Tensor.reshape ~shape:target) in
  let x = Tensor.arange 6 in
  let first = f x in
  target.(0) <- 3;
  target.(1) <- 2;
  let cached = f x in
  assert (Tensor.shape first = [| 2; 3 |]);
  assert (Tensor.shape cached = [| 2; 3 |])
;;
