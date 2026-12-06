let failures = ref 0

let report name ok detail =
  if ok
  then Printf.printf "ok   %s\n" name
  else (
    incr failures;
    Printf.printf "FAIL %s: %s\n" name detail)
;;

let of_array shape data =
  Bigarray.(reshape (genarray_of_array1 (Array1.of_array Float64 C_layout data)) shape)
;;

let flat (a : Pjrt.f64_array) =
  let n = Array.fold_left ( * ) 1 (Bigarray.Genarray.dims a) in
  Array.init n (fun i -> Bigarray.(Array1.get (reshape_1 a n) i))
;;

let floats name ~expected got =
  let close a b = Float.abs (a -. b) <= 1e-12 +. (1e-12 *. Float.abs b) in
  report
    name
    (Array.length expected = Array.length got && Array.for_all2 close got expected)
    (Printf.sprintf
       "expected [%s], got [%s]"
       (String.concat " " (Array.to_list (Array.map string_of_float expected)))
       (String.concat " " (Array.to_list (Array.map string_of_float got))))
;;

let raises name f =
  match f () with
  | _ -> report name false "no exception"
  | exception Pjrt.Error _ -> report name true ""
;;

let run c mlir xs = Pjrt.execute (Pjrt.compile c mlir) (Array.map (Pjrt.upload c) xs)

let sin_add =
  {|func.func public @main(%a: tensor<3xf64>, %b: tensor<3xf64>) -> tensor<3xf64> {
  %c = stablehlo.add %a, %b : tensor<3xf64>
  %d = stablehlo.sine %c : tensor<3xf64>
  return %d : tensor<3xf64>
}|}
;;

let two_outputs =
  {|func.func public @main(%a: tensor<f64>, %b: tensor<2x0xf64>) -> (tensor<f64>, tensor<2x0xf64>) {
  %c = stablehlo.multiply %a, %a : tensor<f64>
  return %c, %b : tensor<f64>, tensor<2x0xf64>
}|}
;;

let tests c =
  let major, minor = Pjrt.api_version c in
  report "api major is 0" (major = 0) (Printf.sprintf "%d.%d" major minor);
  report "platform" (Pjrt.platform c <> "") "empty";
  let x = [| 0.; 1.; 2. |]
  and y = [| 0.5; 0.5; 0.5 |] in
  let outs = run c sin_add [| of_array [| 3 |] x; of_array [| 3 |] y |] in
  report "one output" (Array.length outs = 1) (string_of_int (Array.length outs));
  report "output dims" (Pjrt.dims outs.(0) = [| 3 |]) "not [3]";
  floats
    "sin (a + b)"
    ~expected:(Array.map2 (fun a b -> sin (a +. b)) x y)
    (flat (Pjrt.download outs.(0)));
  let outs = run c two_outputs [| of_array [||] [| 3. |]; of_array [| 2; 0 |] [||] |] in
  report "two outputs" (Array.length outs = 2) (string_of_int (Array.length outs));
  floats "rank 0" ~expected:[| 9. |] (flat (Pjrt.download outs.(0)));
  report
    "zero-size dims"
    (Bigarray.Genarray.dims (Pjrt.download outs.(1)) = [| 2; 0 |])
    "not [2; 0]";
  raises "bad mlir raises" (fun () -> Pjrt.compile c "not mlir");
  raises "wrong arg count raises" (fun () ->
    Pjrt.execute (Pjrt.compile c sin_add) [| Pjrt.upload c (of_array [| 3 |] x) |]);
  Gc.full_major ()
;;

let () =
  match Pjrt.plugin_from_env () with
  | None -> print_endline "skip pjrt tests: TINY_ML_PJRT_PLUGIN is unset"
  | Some path ->
    tests (Pjrt.load path);
    if !failures > 0 then exit 1
;;
