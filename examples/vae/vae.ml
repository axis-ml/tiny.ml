(* MNIST VAE based on github.com/pytorch/examples/tree/main/vae. *)
open Tiny

let () = Random.seed 42
let latent = 20
let encode = Nn.sequential [ Nn.linear 784 400; Nn.relu ]
let mean_head = Nn.linear 400 latent
let logvar_head = Nn.linear 400 latent
let decode = Nn.sequential [ Nn.linear latent 400; Nn.relu; Nn.linear 400 784 ]
let opt = Optim.adam ~lr:1e-3 ()

let objective x =
  let h = encode x in
  let mu = mean_head h in
  let logvar = logvar_head h in
  let noise = Random.normal_like mu in
  let z = Tensor.(mu + (noise * exp (scale logvar ~by:0.5))) in
  let recon = Nn.binary_cross_entropy_with_logits ~reduction:`Sum (decode z) x in
  let kl =
    Tensor.(scale (reduce_sum (square mu + exp logvar - logvar - scalar 1.)) ~by:0.5)
  in
  Tensor.add recon kl, (recon, kl)
;;

let step = train_tree ~input:Tree.value ~metrics:Tree.(pair value value) opt objective

let () =
  let train_set, test_set = Datasets.mnist ~download:true () in
  let batches = Data.batches ~size:4 in
  batches train_set
  |> Seq.take 3
  |> Seq.iteri (fun i (x, _) ->
    let loss, (recon, kl) = step x in
    Printf.printf
      "step %d  loss %.3f  reconstruction %.3f  KL %.3f\n"
      (i + 1)
      (Tensor.to_float loss)
      (Tensor.to_float recon)
      (Tensor.to_float kl));
  let (test_batch, _), _ = Option.get (Seq.uncons (batches test_set)) in
  Printf.printf "test batch loss %.3f\n" (Tensor.to_float (fst (objective test_batch)));
  let generated = Tensor.logistic (decode (Random.normal [| 4; latent |])) in
  Printf.printf "generated mean pixel %.3f\n" (Tensor.to_float (Tensor.mean generated))
;;
