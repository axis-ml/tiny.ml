open Tiny

let failures = ref 0

let check name ok =
  if ok
  then Printf.printf "ok   %s\n" name
  else (
    incr failures;
    Printf.printf "FAIL %s\n" name)
;;

let close ?(tol = 1e-10) name ~expected got =
  check name (Tensor.allclose ~rtol:tol ~atol:tol expected got)
;;

let raises name f =
  check
    name
    (match f () with
     | _ -> false
     | exception Invalid_argument _ -> true)
;;

let counting () =
  let traces = ref 0 in
  Expert.Tracer.Pass.jit_with ~on_trace:(fun _ -> incr traces), traces
;;

let () =
  let lookup, table = Nn.embedding_with_table 3 2 in
  let bias = Param.create (Tensor.scalar 1.) in
  let model ids =
    let x = lookup ids |> Nn.dropout ~p:0.5 in
    let logits = Tensor.matmul x (Tensor.transpose (Param.get table)) in
    Tensor.add logits (Param.get bias)
  in
  let ids = Tensor.arange 3 in
  Random.seed 5;
  let next_draw = Random.normal [| 2 |] in
  Random.seed 5;
  let ps = Param.collect (fun () -> model ids) in
  check "collect shared weights once in order" (List.equal ( == ) ps [ table; bias ]);
  close "collect preserves RNG" ~expected:next_draw (Random.normal [| 2 |]);
  raises "collect rejects writes" (fun () ->
    Param.collect (fun () -> Param.set bias (Tensor.scalar 0.)));
  raises "invalid token" (fun () -> lookup (Tensor.scalar 3.))
;;

let () =
  let scalar = Tensor.scalar in
  let a = Param.create (scalar 1.) in
  let b = Param.create (scalar 1.) in
  let c = Param.create (scalar 1.) in
  let first = Grads.of_list [ a, scalar 2.; b, scalar 4. ] in
  let second = Grads.of_list [ c, scalar 8.; a, scalar 6. ] in
  let total = Grads.add first second in
  close "accumulate shared gradient" ~expected:(scalar 8.) (Grads.get total a);
  close "keep left gradient" ~expected:(scalar 4.) (Grads.get total b);
  let mean = Grads.map total ~f:(fun _ g -> Tensor.scale g ~by:0.5) in
  let update lr p =
    Optim.step (Optim.sgd ~lr ()) (Grads.filter mean ~f:(fun q -> p == q))
  in
  update 0.5 a;
  update 0.25 c;
  close "first rate" ~expected:(scalar (-1.)) (Param.get a);
  close "frozen weight" ~expected:(scalar 1.) (Param.get b);
  close "second rate" ~expected:(scalar 0.) (Param.get c);
  raises "duplicate gradient" (fun () -> Grads.of_list [ a, scalar 1.; a, scalar 2. ]);
  raises "wrong gradient shape" (fun () ->
    Grads.map first ~f:(fun _ _ -> Tensor.ones [| 1 |]));
  Param.set b (Tensor.ones [| 2 |]);
  let fresh = Grads.of_list [ b, Tensor.ones [| 2 |] ] in
  raises "no broadcasting during accumulation" (fun () -> Grads.add first fresh);
  raises "stale gradient shape" (fun () -> Optim.step (Optim.sgd ~lr:1. ()) first);
  close "no partial step" ~expected:(scalar (-1.)) (Param.get a)
;;

let () =
  let w = Param.create (Tensor.scalar 1.) in
  let opt = Optim.sgd ~lr:0.25 () in
  let microbatch x = snd (value_and_grad (fun () -> Tensor.mul x (Param.get w))) in
  let step =
    jit ~backend:Backend.interpreted (fun x ->
      Grads.add (microbatch x) (microbatch (Tensor.scalar 2.))
      |> Grads.map ~f:(fun _ g -> Tensor.scale g ~by:0.5)
      |> Optim.step opt;
      Param.get w)
  in
  close "compiled accumulation" ~expected:(Tensor.scalar 0.25) (step (Tensor.scalar 4.));
  close "cached accumulation" ~expected:(Tensor.scalar 0.) (step (Tensor.scalar 0.))
;;

(* d/dw sum((x w)^2) = 2 x^T (x w). *)
let () =
  let w = Param.create (Tensor.array ~shape:[| 2; 1 |] [| 0.5; -1. |]) in
  let x = Tensor.array ~shape:[| 3; 2 |] [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  let f () = Tensor.(reduce_sum (square (matmul x (Param.get w)))) in
  let loss, grads = value_and_grad f in
  let xw = Tensor.matmul x (Param.get w) in
  close "value_and_grad: value" ~expected:(f ()) loss;
  close
    "value_and_grad: grad"
    ~expected:Tensor.(scalar 2. * matmul (transpose x) xw)
    (Grads.get grads w);
  let unused = Param.create (Tensor.scalar 1.) in
  check "grads only for params read" (Option.is_none (Grads.find grads unused));
  raises "Param.set inside value_and_grad" (fun () ->
    value_and_grad (fun () ->
      Param.set w (Param.get w);
      f ()))
;;

let () =
  let p = Param.create (Tensor.scalar 1.) in
  let write x =
    Param.set p x;
    x
  in
  let x = Tensor.scalar 2. in
  raises "Param.set under grad" (fun () -> grad write x);
  raises "Param.set under vmap" (fun () -> vmap write (Tensor.array [| 2.; 3. |]));
  let compiled = jit ~backend:Backend.interpreted write in
  raises "jit write under grad" (fun () -> grad compiled x);
  close "failed writes preserve p" ~expected:(Tensor.scalar 1.) (Param.get p);
  ignore (compiled x);
  close "jit commits concrete values" ~expected:x (Param.get p)
;;

let () =
  let unstable =
    jit ~backend:Backend.interpreted (fun x ->
      let p = Param.create (Tensor.scalar 1.) in
      Tensor.add x (Param.get p))
  in
  raises "jit rejects a new parameter on the second trace" (fun () ->
    unstable (Tensor.scalar 0.))
;;

let compile_batch ~backend f =
  let run =
    jit_tree
      ~backend
      ~input:Tree.(pair value value)
      ~output:Tree.value
      (fun (x, y) -> f x y)
  in
  fun x y -> run (x, y)
;;

let train_mlp ~backend make_opt =
  Random.seed 7;
  let model = Nn.sequential [ Nn.linear 4 8; Nn.tanh; Nn.linear 8 3 ] in
  let opt = make_opt () in
  let step x y =
    let loss, grads = value_and_grad (fun () -> Nn.cross_entropy (model x) y) in
    Optim.step opt grads;
    loss
  in
  let step = compile_batch ~backend step in
  let x = Random.normal [| 16; 4 |] in
  let y = Tensor.array (Array.init 16 (fun i -> float (i mod 3))) in
  let losses = List.init 20 (fun _ -> step x y) in
  model x, Tensor.stack losses
;;

let () =
  [ ("sgd", fun () -> Optim.sgd ~lr:0.1 ())
  ; ("sgd momentum", fun () -> Optim.sgd ~momentum:0.9 ~lr:0.05 ())
  ; ("adam", fun () -> Optim.adam ~lr:0.01 ())
  ]
  |> List.iter (fun (name, make_opt) ->
    let eager_out, eager_losses = train_mlp ~backend:Backend.eager make_opt in
    let backend, traces = counting () in
    let jit_out, jit_losses = train_mlp ~backend make_opt in
    close (name ^ ": jit trains like eager") ~expected:eager_out jit_out;
    close (name ^ ": same losses") ~expected:eager_losses jit_losses;
    let losses = Tensor.to_array eager_losses in
    check (name ^ ": loss goes down") (losses.(Array.length losses - 1) < losses.(0));
    check (name ^ ": one backend trace") (!traces = 1))
;;

let () =
  let p = Param.create (Tensor.scalar 1.) in
  let backend, traces = counting () in
  let f = jit ~backend (fun x -> Tensor.(Param.get p * x)) in
  close "jit reads a param" ~expected:(Tensor.scalar 3.) (f (Tensor.scalar 3.));
  Param.set p (Tensor.scalar 2.);
  close "jit sees a set from outside" ~expected:(Tensor.scalar 6.) (f (Tensor.scalar 3.));
  ignore (f (Tensor.array [| 1.; 2. |]));
  check "retraces per input shape only" (!traces = 2)
;;

let () =
  let calls = ref 0 in
  let f =
    jit ~backend:Backend.eager (fun x ->
      incr calls;
      Tensor.scalar (Tensor.to_float x))
  in
  let x = Tensor.scalar 3. in
  close "eager receives concrete inputs" ~expected:x (f x);
  check "eager runs once" (!calls = 1)
;;

let () =
  let p = Param.create (Tensor.scalar 0.) in
  let q = Param.create (Tensor.scalar 2.) in
  let f =
    jit ~backend:Backend.interpreted (fun x ->
      if Param.shape p = [||] then x else Tensor.add x (Param.get q))
  in
  let x = Tensor.scalar 1. in
  close "scalar branch" ~expected:x (f x);
  Param.set p (Tensor.zeros [| 2 |]);
  close "rediscover params after reshape" ~expected:(Tensor.scalar 3.) (f x);
  Param.set q (Tensor.scalar 4.);
  close "new param stays live" ~expected:(Tensor.scalar 5.) (f x)
;;

let () =
  let p = Param.create (Tensor.scalar 0.) in
  let backend, traces = counting () in
  let groups = Tree.(list (list value)) in
  let f =
    jit_tree
      ~backend
      ~input:groups
      ~output:Tree.(pair groups value)
      (fun xs ->
         let old = Param.get p in
         Param.set p Tensor.(old + scalar 1.);
         xs, old)
  in
  let x = Tensor.scalar 3. in
  ignore (f [ [ x ]; [] ]);
  let groups, old = f [ []; [ x ] ] in
  check "jit preserves grouping" (List.map List.length groups = [ 0; 1 ]);
  close "structured output before update" ~expected:(Tensor.scalar 1.) old;
  ignore (f [ [ x ]; [] ]);
  close "cached step writes params" ~expected:(Tensor.scalar 3.) (Param.get p);
  check "one trace per input structure" (!traces = 2)
;;

let () =
  Random.seed 0;
  let x = Tensor.reshape ~shape:[| 10; 2 |] (Tensor.arange 20) in
  let y = Tensor.arange 10 in
  let sizes =
    Data.batches ~size:4 (x, y)
    |> Seq.map (fun (x, _) -> (Tensor.shape x).(0))
    |> List.of_seq
  in
  check "batches" (sizes = [ 4; 4; 2 ]);
  check "batches ~drop_last" (Seq.length (Data.batches ~drop_last:true ~size:4 (x, y)) = 2);
  let xs, ys =
    Data.batches ~shuffle:true ~size:10 (x, y) |> Seq.uncons |> Option.get |> fst
  in
  (* Row i is [2i; 2i + 1] with label i. *)
  close
    "shuffled rows stay paired"
    ~expected:Tensor.((scalar 4. * ys) + scalar 1.)
    (Tensor.reduce_sum ~axes:[ 1 ] xs)
;;

let () =
  let logits = Tensor.array ~shape:[| 2; 3 |] [| 1.; 5.; 2.; 0.; 0.; 9. |] in
  close
    "accuracy"
    ~expected:(Tensor.scalar 0.5)
    (Nn.accuracy logits (Tensor.array [| 1.; 0. |]));
  let p = Nn.softmax logits in
  close
    "softmax rows sum to 1"
    ~expected:(Tensor.ones [| 2 |])
    (Tensor.reduce_sum ~axes:[ 1 ] p)
;;

let () =
  let matrix values = Tensor.array ~shape:[| 2; 2 |] values in
  let logits = Tensor.zeros [| 2; 2 |] in
  let labels = Tensor.array [| 0.; 1. |] in
  let run name backend =
    let compile = compile_batch ~backend in
    let loss = compile Loss.cross_entropy in
    let accuracy = compile Nn.accuracy in
    let gradient = compile (fun x y -> grad (fun z -> Nn.cross_entropy z y) x) in
    List.iter
      (fun (metric, f) ->
         let prefix = name ^ " " ^ metric in
         raises (prefix ^ ": column labels") (fun () ->
           f logits (Tensor.reshape ~shape:[| 2; 1 |] labels));
         raises (prefix ^ ": missing class axis") (fun () ->
           f (Tensor.scalar 1.) (Tensor.scalar 0.));
         List.iter
           (fun bad ->
              let y = Tensor.array [| 0.; bad |] in
              let test = Printf.sprintf "%s: invalid label %g" prefix bad in
              if backend == Backend.eager
              then raises test (fun () -> f logits y)
              else check test (Float.is_nan (Tensor.to_float (f logits y))))
           [ -1.; 2.; 0.5; Float.nan; infinity ])
      [ "loss", loss; "accuracy", accuracy ];
    close
      (name ^ ": uniform logits predict class zero")
      ~expected:(Tensor.scalar 0.5)
      (accuracy logits labels);
    let ties = Tensor.array ~shape:[| 2; 3 |] [| -3.; -1.; -1.; 5.; 0.; 5. |] in
    close
      (name ^ ": first maximum wins")
      ~expected:(Tensor.scalar 1.)
      (accuracy ties (Tensor.array [| 1.; 0. |]));
    close
      (name ^ ": later maxima lose")
      ~expected:(Tensor.scalar 0.)
      (accuracy ties (Tensor.array [| 2.; 2. |]));
    let extreme = matrix [| 0.; neg_infinity; -.max_float; max_float |] in
    close (name ^ ": masked loss") ~expected:(Tensor.scalar 0.) (loss extreme labels);
    close (name ^ ": masked gradient") ~expected:logits (gradient extreme labels);
    close
      (name ^ ": tied gradient")
      ~expected:(matrix [| -0.25; 0.25; 0.25; -0.25 |])
      (gradient logits labels);
    let wrong = matrix [| 0.; 1000.; 1000.; 0. |] in
    close (name ^ ": large loss") ~expected:(Tensor.scalar 1000.) (loss wrong labels);
    close
      (name ^ ": large margin gradient")
      ~expected:(matrix [| -0.5; 0.5; 0.5; -0.5 |])
      (gradient wrong labels)
  in
  run "eager" Backend.eager;
  run "interpreted" Backend.interpreted;
  match Sys.getenv_opt "TINY_ML_PJRT_PLUGIN" with
  | None | Some "" -> ()
  | Some _ -> run "XLA" (Backend.default ())
;;

type metrics =
  { sample : tensor
  ; diagnostic : tensor
  }

let metrics_tree =
  Tree.conv
    ~to_tree:(fun m -> m.sample, m.diagnostic)
    ~of_tree:(fun (sample, diagnostic) -> { sample; diagnostic })
    Tree.(pair value value)
;;

let () =
  let p = Param.create (Tensor.scalar 2.) in
  let opt = Optim.sgd ~lr:0.25 () in
  let fit =
    train opt (fun _ ->
      let w = Param.get p in
      Loss.mse w (Tensor.scalar 0.), w)
  in
  let loss, before = fit (Tensor.scalar 3., Tensor.scalar 0.) in
  close "train returns original loss" ~expected:(Tensor.scalar 4.) loss;
  close "train returns pre-update weight" ~expected:(Tensor.scalar 2.) before;
  close "train applies one step" ~expected:(Tensor.scalar 1.) (Param.get p)
;;

let () =
  let w = Param.create (Tensor.scalar 1.) in
  let step =
    train_tree
      ~input:Tree.(triple value value value)
      ~metrics:Tree.unit
      (Optim.sgd ~lr:0.125 ())
      (fun (x, y, mask) ->
         Tensor.(reduce_sum (mask * square ((x * Param.get w) - y))), ())
  in
  let loss, () =
    step (Tensor.array [| 2.; 10. |], Tensor.array [| 4.; 0. |], Tensor.array [| 1.; 0. |])
  in
  close "masked batch loss" ~expected:(Tensor.scalar 4.) loss;
  close "masked batch update" ~expected:(Tensor.scalar 2.) (Param.get w)
;;

let stochastic =
  let weight = Param.create (Tensor.scalar 0.) in
  jit_tree
    ~input:Tree.value
    ~output:Tree.(pair value metrics_tree)
    (fun x ->
       let (loss, metrics), gs =
         value_and_grad_aux ~aux:metrics_tree (fun () ->
           let w = Param.get weight in
           let sample = Random.normal_like x in
           let loss = Tensor.(w * reduce_sum sample) in
           loss, { sample; diagnostic = Tensor.sqrt w })
       in
       (* sqrt has an undefined derivative at zero and must not affect the loss. *)
       Tensor.add loss (Grads.get gs weight), metrics)
;;

let () =
  let shapes = [ [| 4 |]; [| 4 |]; [| 2 |]; [| 4 |] ] in
  Random.seed 42;
  let expected = List.map (fun shape -> Random.normal shape) shapes in
  Random.seed 42;
  List.iter2
    (fun shape draw ->
       let g, { sample; diagnostic } = stochastic (Tensor.zeros shape) in
       close "JIT draws once across cache hits and retracing" ~expected:draw sample;
       close "gradient uses the same draw" ~expected:(Tensor.reduce_sum draw) g;
       close "metric primal" ~expected:(Tensor.scalar 0.) diagnostic)
    shapes
    expected;
  Random.seed 42;
  let _, m = stochastic (Tensor.zeros [| 4 |]) in
  close "seed replays a cached call" ~expected:(List.hd expected) m.sample
;;

let () =
  let x = Tensor.array [| -1000.; 0.; 1000. |] in
  let y = Tensor.array [| 0.; 1.; 1. |] in
  let f x = Loss.binary_cross_entropy_with_logits ~reduction:`Sum x y in
  close "stable Bernoulli loss" ~expected:(Tensor.scalar (log 2.)) (f x);
  close "Bernoulli gradient" ~expected:(Tensor.array [| 0.; -0.5; 0. |]) (grad f x);
  close
    "Bernoulli mean"
    ~expected:(Tensor.scalar (log 2. /. 3.))
    (Nn.binary_cross_entropy_with_logits x y)
;;

let () =
  Random.seed 11;
  let x = Random.normal [| 2; 4; 8 |] in
  let prefix = Tensor.slice ~axis:1 ~start:0 ~stop:3 in
  let attn = Nn.self_attention ~causal:true ~heads:2 8 in
  let compiled = jit ~backend:Backend.interpreted attn in
  close
    "causal attention ignores future tokens"
    ~expected:(attn (prefix x))
    (prefix (compiled x));
  raises "incompatible head count" (fun () -> Nn.self_attention ~heads:3 8 x);
  let norm = Nn.layer_norm 8 in
  close
    "layer norm centers features"
    ~expected:(Tensor.zeros [| 2; 4 |])
    (Tensor.mean ~axes:[ -1 ] (norm x));
  raises "invalid dropout at construction" (fun () -> Nn.dropout ~p:1.);
  let dropout = Nn.dropout ~p:0.5 in
  let backend, traces = counting () in
  let compiled = jit ~backend dropout in
  Random.seed 10;
  let expected = List.init 2 (fun _ -> dropout x) in
  Random.seed 10;
  List.iter
    (fun expected -> close "dropout matches eager" ~expected (compiled x))
    expected;
  close "cached dropout in eval" ~expected:x (Nn.eval (fun () -> compiled x));
  raises "nested eval exception" (fun () ->
    Nn.eval (fun () ->
      Nn.eval ignore;
      check "outer eval preserved" (not (Nn.is_training ()));
      invalid_arg "stop"));
  check "training restored" (Nn.is_training ());
  Random.seed 10;
  close "back to training" ~expected:(List.hd expected) (compiled x);
  check "one trace per mode" (!traces = 2)
;;

let () =
  let train_transformer backend =
    Random.seed 13;
    let embed = Nn.embedding 4 8 in
    let block = Nn.transformer_block ~causal:true ~heads:2 ~dropout_p:0.1 ~hidden:16 8 in
    let head = Nn.linear 8 4 in
    let model = Nn.sequential [ embed; block; head ] in
    let opt = Optim.adam ~lr:0.01 () in
    let step =
      train ~backend opt (fun (ids, targets) ->
        let logits = model ids in
        Nn.cross_entropy logits targets, Nn.accuracy logits targets)
    in
    let ids = Tensor.array ~shape:[| 2; 3 |] [| 0.; 1.; 2.; 3.; 1.; 0. |] in
    List.init 5 (fun _ -> step (ids, ids))
  in
  let eager = train_transformer Backend.eager in
  let compiled = train_transformer Backend.interpreted in
  List.iter2
    (fun (loss, acc) (l, a) ->
       close "Transformer loss" ~expected:loss l;
       close "Transformer accuracy" ~expected:acc a)
    eager
    compiled;
  check
    "Transformer learns"
    (Tensor.to_float (fst (List.nth compiled 4))
     < Tensor.to_float (fst (List.hd compiled)))
;;

let () =
  let initial = Tensor.scalar 1. in
  let p = Param.create initial in
  Bigarray.Genarray.set (Expert.Tracer.Ops.to_ndarray initial) [||] 3.;
  close "Param.create owns its storage" ~expected:(Tensor.scalar 1.) (Param.get p)
;;

let () =
  let adam = Optim.adam ~lr:0.01 in
  List.iter
    (fun beta ->
       raises (Printf.sprintf "Adam beta1=%g" beta) (fun () -> adam ~beta1:beta ());
       raises (Printf.sprintf "Adam beta2=%g" beta) (fun () -> adam ~beta2:beta ()))
    [ -0.1; 1.; Float.nan; infinity ];
  List.iter
    (fun eps -> raises (Printf.sprintf "Adam eps=%g" eps) (fun () -> adam ~eps ()))
    [ -1.; 0.; Float.nan; infinity ];
  ignore (adam ~beta1:0. ~beta2:0. ())
;;

let () =
  let check_adam backend =
    let opt = Optim.adam ~lr:0.01 () in
    let a = Param.create (Tensor.scalar 1.) in
    let b = Param.create (Tensor.scalar 1.) in
    let update p =
      jit ~backend (fun x -> Optim.minimize opt (fun () -> Tensor.mul (Param.get p) x))
    in
    let first = update a
    and second = update b in
    List.iter (fun step -> ignore (step (Tensor.scalar 1.))) [ first; first; second ];
    close
      "Adam counts only updates to this parameter"
      ~expected:(Tensor.scalar 0.9900000001)
      (Param.get b)
  in
  check_adam Backend.eager;
  check_adam Backend.interpreted
;;

let () =
  let run backend =
    Random.seed 9;
    let w = Param.create (Tensor.scalar 0.5) in
    let opt = Optim.sgd ~lr:0.1 () in
    let step =
      train_with_metrics ~backend opt (fun (x, _) ->
        let z = Tensor.add (Param.get w) (Random.normal_like x) in
        let recon = Nn.binary_cross_entropy_with_logits z x in
        let kl = Tensor.square (Param.get w) in
        Tensor.add recon kl, [ "recon", recon; "kl", kl ])
    in
    let batch = Tensor.ones [| 4 |], Tensor.zeros [| 4 |] in
    List.init 3 (fun _ ->
      let loss, terms = step batch in
      check "VAE metric order" (List.map fst terms = [ "recon"; "kl" ]);
      let recon = List.assoc "recon" terms
      and kl = List.assoc "kl" terms in
      close "VAE loss and metrics use one sample" ~expected:loss (Tensor.add recon kl);
      terms)
  in
  let eager = run Backend.eager in
  let compiled = run Backend.interpreted in
  List.iter2
    (fun expected got ->
       List.iter
         (fun (name, value) ->
            close ("VAE metric " ^ name) ~expected:(List.assoc name expected) value)
         got)
    eager
    compiled
;;

let () =
  let backend, traces = counting () in
  let named = Tree.(pair static_string value) in
  let f =
    jit_tree ~backend ~input:named ~output:named (fun (name, x) ->
      name, if name = "square" then Tensor.square x else x)
  in
  let x = Tensor.scalar 3. in
  let _, y = f ("square", x) in
  close "static label selects branch" ~expected:(Tensor.scalar 9.) y;
  let name, y = f ("identity", x) in
  check "cached graph preserves label" (name = "identity");
  close "changed label selects new branch" ~expected:x y;
  ignore (f ("square", x));
  check "one graph per label" (!traces = 2)
;;

let () =
  let backend, traces = counting () in
  let a = Param.create (Tensor.scalar 0.) in
  let b = Param.create (Tensor.scalar 0.) in
  let opt = Optim.sgd ~lr:1. ~clip_norm:2.5 () in
  let step =
    train_with_metrics ~backend opt (fun (x, y) ->
      Tensor.((x * Param.get a) + (y * Param.get b)), [])
  in
  let apply x y = ignore (step (Tensor.scalar x, Tensor.scalar y)) in
  apply 3. 4.;
  close "global clipping scales a" ~expected:(Tensor.scalar (-1.5)) (Param.get a);
  close "global clipping scales b" ~expected:(Tensor.scalar (-2.)) (Param.get b);
  Optim.set_lr opt 0.5;
  apply 1. 0.;
  apply 0. 0.;
  close
    "small and zero gradients stay unchanged"
    ~expected:(Tensor.scalar (-2.))
    (Param.get a);
  check "changing rate reuses graph" (!traces = 1);
  raises "negative learning rate" (fun () -> Optim.set_lr opt (-1.));
  raises "invalid clipping bound" (fun () -> Optim.adam ~lr:0.01 ~clip_norm:0. ())
;;

let () =
  let w = Param.create (Tensor.scalar 0.) in
  let opt = Optim.adam ~lr:0.1 ~clip_norm:1. () in
  let step =
    jit ~backend:Backend.interpreted (fun x ->
      Optim.minimize opt (fun () -> Tensor.mul (Param.get w) x))
  in
  ignore (step (Tensor.scalar 10.));
  Optim.set_lr opt 0.01;
  ignore (step (Tensor.scalar (-1.)));
  (* Clipping gives gradients 1 and -1, so the corrected first moment
     on step two is -1/19 and the corrected second moment is 1. *)
  close
    "Adam keeps moments across rate changes"
    ~expected:(Tensor.scalar ((-0.1 +. (0.01 /. 19.)) /. (1. +. 1e-8)))
    (Param.get w)
;;

let () =
  if !failures > 0
  then (
    Printf.printf "%d check(s) failed\n" !failures;
    exit 1)
;;
