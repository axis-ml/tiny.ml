open Tracer
open Functional

let cross_entropy logits labels =
  let _, mask, valid = classification_targets logits labels in
  let open Ops in
  (* Multiplying by a zero mask would turn an ignored -infinity into NaN. *)
  let selected = select mask (log_softmax logits) (scalar 0.) in
  let picked = reduce_sum ~axes:[ -1 ] selected in
  neg (mean (select valid picked (scalar Float.nan)))
;;

let mse pred target =
  check_shape "Nn.mse target" (Ops.shape pred) (Ops.shape target);
  Ops.(mean (square (pred - target)))
;;

let binary_cross_entropy_with_logits ?(reduction = `Mean) logits target =
  let open Ops in
  check_shape "Nn.binary_cross_entropy_with_logits target" (shape logits) (shape target);
  let shift = relu logits in
  let softplus = shift + log (exp (neg shift) + exp (logits - shift)) in
  let loss = softplus - (target * logits) in
  match reduction with
  | `Sum -> reduce_sum loss
  | `Mean -> mean loss
;;
