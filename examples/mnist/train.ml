open Tiny

let () = Random.seed 42
let model = Nn.sequential [ Nn.linear 784 128; Nn.relu; Nn.linear 128 10 ]
let opt = Optim.adam ~lr:1e-3 ()

let train_step =
  train opt (fun (x, y) ->
    let logits = model x in
    Nn.cross_entropy logits y, Nn.accuracy logits y)
;;

let predict = jit model

let () =
  let train, (images, labels) = Datasets.mnist ~download:true () in
  for epoch = 1 to 5 do
    Data.batches ~shuffle:true ~size:128 train
    |> Seq.iter (fun batch -> ignore (train_step batch));
    let acc = Tensor.to_float (Nn.accuracy (predict images) labels) in
    Printf.printf "epoch %d  test accuracy %.2f%%\n%!" epoch (100. *. acc)
  done
;;
