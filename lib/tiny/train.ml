open Tracer

let train_tree ?backend ~input ~metrics opt objective =
  Jit.jit_tree
    ?backend
    ~input
    ~output:Tree.(pair value metrics)
    (fun batch -> Optim.minimize_aux ~aux:metrics opt (fun () -> objective batch))
;;

let batch = Tree.(pair value value)
let named_metrics = Tree.(list (pair static_string value))
let train ?backend = train_tree ?backend ~input:batch ~metrics:Tree.value
let train_with_metrics ?backend = train_tree ?backend ~input:batch ~metrics:named_metrics
