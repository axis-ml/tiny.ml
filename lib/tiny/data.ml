(* Mini-batches of concrete tensors, cut along the first axis. *)

open Tracer

(* Rows [idx.(offset) .. idx.(offset + len - 1)] of [a], as a new tensor. *)
let take a idx ~offset ~len =
  let shape = Ndarray.shape a in
  let row = Ndarray.size a / shape.(0) in
  let src = Bigarray.reshape_1 a (Ndarray.size a) in
  let out_shape = Array.copy shape in
  out_shape.(0) <- len;
  let out = Ndarray.zeros out_shape in
  let dst = Bigarray.reshape_1 out (len * row) in
  for i = 0 to len - 1 do
    Bigarray.Array1.blit
      (Bigarray.Array1.sub src (idx.(offset + i) * row) row)
      (Bigarray.Array1.sub dst (i * row) row)
  done;
  Ops.of_ndarray out
;;

let batches ?(shuffle = false) ?(drop_last = false) ~size (x, y) =
  let x = Ops.to_ndarray x
  and y = Ops.to_ndarray y in
  let n = (Ndarray.shape x).(0) in
  if (Ndarray.shape y).(0) <> n
  then invalid_arg "Data.batches: x and y have different numbers of rows";
  if size <= 0 then invalid_arg "Data.batches: size must be positive";
  let idx = if shuffle then Rng.permutation n else Array.init n Fun.id in
  let count = if drop_last then n / size else (n + size - 1) / size in
  Seq.init count (fun b ->
    let offset = b * size in
    let len = min size (n - offset) in
    take x idx ~offset ~len, take y idx ~offset ~len)
;;
