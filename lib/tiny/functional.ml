open Tracer

let log_softmax ?(axis = -1) x =
  let shifted = Ops.(x - reduce_max ~axes:[ axis ] ~keepdims:true x) in
  Ops.(shifted - log (reduce_sum ~axes:[ axis ] ~keepdims:true (exp shifted)))
;;

let softmax ?axis x = Ops.exp (log_softmax ?axis x)
let invalid fmt = Printf.ksprintf invalid_arg fmt

let check_labels ~classes a =
  let data = Bigarray.reshape_1 a (Ndarray.size a) in
  for i = 0 to Bigarray.Array1.dim data - 1 do
    let x = data.{i} in
    if not (Float.is_integer x && x >= 0. && x < float classes)
    then
      invalid "invalid label %g at index %d: expected an integer in [0, %d)" x i classes
  done
;;

let one_hot ~classes labels =
  if classes <= 0 then invalid_arg "one_hot: expected a positive class count";
  Option.iter (check_labels ~classes) (Expert.Interp.to_ndarray_opt labels);
  let open Ops in
  let labels = expand_dims ~axes:[ -1 ] labels in
  (* Ops.equal uses two ordered comparisons, both false for NaN. *)
  select
    (less labels (scalar (float classes)))
    (equal labels (arange classes))
    (scalar 0.)
;;

let check_shape name expected actual =
  if expected <> actual
  then
    invalid
      "%s: expected shape %s, got %s"
      name
      (Expert.Shape.to_string expected)
      (Expert.Shape.to_string actual)
;;

let classification_targets logits labels =
  let shape = Ops.shape logits in
  let axis = Array.length shape - 1 in
  if axis < 0 || Array.exists (( = ) 0) shape
  then invalid_arg "expected nonempty logits with a final class axis";
  check_shape "classification labels" (Array.sub shape 0 axis) (Ops.shape labels);
  let n = shape.(axis) in
  let mask = one_hot ~classes:n labels in
  (* A label matches exactly one class or none. Keep this check in the graph. *)
  let valid = Ops.reduce_max ~axes:[ -1 ] mask in
  n, mask, valid
;;

let accuracy logits labels =
  let n, _, valid = classification_targets logits labels in
  let open Ops in
  let top = reduce_max ~axes:[ -1 ] ~keepdims:true logits in
  (* Mask non-maxima with an index larger than every valid class. *)
  let indices = select (equal logits top) (arange n) (scalar (float n)) in
  let predicted = reduce_min ~axes:[ -1 ] indices in
  mean (select valid (equal predicted labels) (scalar Float.nan))
;;
