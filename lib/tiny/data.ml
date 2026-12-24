(* Mini-batches of concrete tensors, cut along the first axis. *)

open Tracer

let take a order ~offset ~len =
  let open Bigarray.Genarray in
  match order with
  | None -> Tensor.of_ndarray (sub_left a offset len)
  | Some idx ->
    let shape = dims a in
    shape.(0) <- len;
    let out = create Bigarray.float64 Bigarray.c_layout shape in
    for i = 0 to len - 1 do
      blit (sub_left a idx.(offset + i) 1) (sub_left out i 1)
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
  let order = if shuffle then Some (Rng.permutation n) else None in
  let count = if drop_last then n / size else (n + size - 1) / size in
  Seq.init count (fun b ->
    let offset = b * size in
    let len = min size (n - offset) in
    take x order ~offset ~len, take y order ~offset ~len)
;;
