(* One global generator, like torch.manual_seed. *)

open Tracer

let state = ref (Stdlib.Random.State.make [| 0 |])

(* During discovery, record requests without advancing the generator.
   During compilation, each draw is a hidden tensor input. *)
type request =
  | Normal of float * float * int array
  | Uniform of float * float * int array

let handler = ref None

let with_handler draw f =
  let outer = !handler in
  handler := Some draw;
  Fun.protect f ~finally:(fun () -> handler := outer)
;;

let shape = function
  | Normal (_, _, s) | Uniform (_, _, s) -> s
;;

let collect f =
  let requests = ref [] in
  let record r =
    requests := r :: !requests;
    Ops.zeros (shape r)
  in
  let result = with_handler record f in
  result, List.rev !requests
;;

let replay requests values f =
  let pending = ref (List.combine requests values) in
  let mismatch () = invalid_arg "jit: random draws changed between traces" in
  let next r =
    match !pending with
    | (expected, v) :: rest when expected = r ->
      pending := rest;
      v
    | _ -> mismatch ()
  in
  let result = with_handler next f in
  if !pending <> [] then mismatch ();
  result
;;

let host_only () =
  if Option.is_some !handler
  then invalid_arg "Random: seed and permutation require eager execution"
;;

let seed n =
  host_only ();
  state := Stdlib.Random.State.make [| n |]
;;

let sample_uniform low high shape =
  Ndarray.init shape (fun _ -> low +. Stdlib.Random.State.float !state (high -. low))
  |> Ops.of_ndarray
;;

let sample_normal mean std shape =
  let sample _ =
    let u1 = Float.max 1e-12 (Stdlib.Random.State.float !state 1.) in
    let u2 = Stdlib.Random.State.float !state 1. in
    mean +. (std *. sqrt (-2. *. log u1) *. cos (2. *. Float.pi *. u2))
  in
  Ndarray.init shape sample |> Ops.of_ndarray
;;

let draw r =
  match !handler, r with
  | Some f, _ -> f r
  | None, Normal (mean, std, s) -> sample_normal mean std s
  | None, Uniform (low, high, s) -> sample_uniform low high s
;;

let uniform ?(low = 0.) ?(high = 1.) s = draw (Uniform (low, high, Array.copy s))
let normal ?(mean = 0.) ?(std = 1.) s = draw (Normal (mean, std, Array.copy s))
let normal_like x = normal (Ops.shape x)

let permutation n =
  host_only ();
  let a = Array.init n Fun.id in
  for i = n - 1 downto 1 do
    let j = Stdlib.Random.State.int !state (i + 1) in
    let t = a.(i) in
    a.(i) <- a.(j);
    a.(j) <- t
  done;
  a
;;
