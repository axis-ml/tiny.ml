open Tiny

let () = Random.seed 42
let model = Nn.sequential [ Nn.linear 784 128; Nn.relu; Nn.linear 128 10 ]
let opt = Optim.adam ~lr:1e-3 ()

let train_step =
  jit2 (fun x y ->
    let loss, grads =
      value_and_grad (fun () -> Nn.cross_entropy (Nn.forward model x) y)
    in
    Optim.step opt grads;
    loss)
;;

let accuracy = jit2 (fun x y -> Nn.accuracy (Nn.forward model x) y)

let () =
  let train, (test_x, test_y) = Datasets.mnist ~download:true () in
  for epoch = 1 to 5 do
    Data.batches ~shuffle:true ~size:128 train
    |> Seq.iter (fun (x, y) -> ignore (train_step x y));
    let acc = Tensor.to_float (accuracy test_x test_y) in
    Printf.printf "epoch %d  test accuracy %.2f%%\n%!" epoch (100. *. acc)
  done
;;
