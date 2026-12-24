(* MNIST VAE based on github.com/pytorch/examples/tree/main/vae. *)
open Tiny

let () = Random.seed 42
let latent = 20
let encode = Nn.sequential [ Nn.linear 784 400; Nn.relu ]
let mean_head = Nn.linear 400 latent
let logvar_head = Nn.linear 400 latent
let decode = Nn.sequential [ Nn.linear latent 400; Nn.relu; Nn.linear 400 784 ]
let opt = Optim.adam ~lr:1e-3 ()

let objective (x, _) =
  let h = encode x in
  let mu = mean_head h in
  let logvar = logvar_head h in
  let noise = Random.normal_like mu in
  let z = Tensor.(mu + (noise * exp (scale logvar ~by:0.5))) in
  let recon = Nn.binary_cross_entropy_with_logits ~reduction:`Sum (decode z) x in
  let kl =
    Tensor.(scale (reduce_sum (square mu + exp logvar - logvar - scalar 1.)) ~by:0.5)
  in
  Tensor.add recon kl, [ "reconstruction", recon; "KL", kl ]
;;

let step = train_with_metrics opt objective

let () =
  let train_set, test_set = Datasets.mnist ~download:true () in
  let batches = Data.batches ~size:4 in
  batches train_set
  |> Seq.take 3
  |> Seq.iteri (fun i batch ->
    let loss, metrics = step batch in
    Printf.printf "step %d  loss %.3f" (i + 1) (Tensor.to_float loss);
    List.iter
      (fun (name, value) -> Printf.printf "  %s %.3f" name (Tensor.to_float value))
      metrics;
    print_newline ());
  let test_batch, _ = Option.get (Seq.uncons (batches test_set)) in
  Printf.printf "test batch loss %.3f\n" (Tensor.to_float (fst (objective test_batch)));
  let generated = Tensor.logistic (decode (Random.normal [| 4; latent |])) in
  Printf.printf "generated mean pixel %.3f\n" (Tensor.to_float (Tensor.mean generated))
;;
