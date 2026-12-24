(* MNIST 2-layer MLP training & benchmark CLI for tiny.ml. *)

open Tracer
module Stablehlo = Backend.Stablehlo

type backend_kind =
  | Xla
  | Pass_jit
  | Jit
  | Eager

type backend_selection =
  | Single of backend_kind
  | All

type opt_kind =
  | Sgd
  | Adam

type config =
  { data_dir : string
  ; synthetic : bool
  ; train_size : int
  ; test_size : int
  ; epochs : int
  ; batch_size : int
  ; hidden : int
  ; opt : opt_kind
  ; lr : float option
  ; backend : backend_selection option
  ; plugin : string option
  ; warmup : int
  ; bench_steps : int
  ; slow_steps : int
  ; seed : int
  ; no_train : bool
  ; json_path : string option
  }

let default_config =
  { data_dir = "data/mnist"
  ; synthetic = false
  ; train_size = 0
  ; test_size = 0
  ; epochs = 5
  ; batch_size = 128
  ; hidden = 128
  ; opt = Sgd
  ; lr = None
  ; backend = None
  ; plugin = None
  ; warmup = 3
  ; bench_steps = 50
  ; slow_steps = 5
  ; seed = 42
  ; no_train = false
  ; json_path = None
  }
;;

let backend_name = function
  | Xla -> "xla"
  | Pass_jit -> "pass-jit"
  | Jit -> "jit"
  | Eager -> "eager"
;;

let resolve_lr cfg =
  Option.value
    cfg.lr
    ~default:
      (match cfg.opt with
       | Sgd -> 0.1
       | Adam -> 0.001)
;;

let make_optimizer ~opt ~lr : (module Model.OPTIMIZER) =
  match opt with
  | Sgd -> Model.sgd ~lr
  | Adam -> Model.adam lr
;;

let make_backend client = function
  | Xla ->
    (match client with
     | Some c ->
       let compiles = ref 0 in
       Backend.Xla.backend ~on_compile:(fun _ -> incr compiles) c, fun () -> !compiles
     | None -> failwith "--backend xla requested, but no PJRT plugin is configured")
  | Pass_jit ->
    let traces = ref 0 in
    Pass.jit_with ~on_trace:(fun _ -> incr traces), fun () -> !traces
  | Jit -> Compile.jit, fun () -> 0
  | Eager -> Compile.eager, fun () -> 0
;;

let compile_step (type s) (module Opt : Model.OPTIMIZER with type state = s) backend =
  Compile.compile_tree
    ~backend
    ~input:(Tree.pair Opt.state_tree Model.batch_tree)
    ~output:(Tree.pair Opt.state_tree Tree.value)
    (Model.step (module Opt))
;;

let init_state (type s) (module Opt : Model.OPTIMIZER with type state = s) ~cfg =
  let rng = Random.State.make [| cfg.seed |] in
  Model.init_mlp ~rng ~hidden:cfg.hidden |> Opt.init
;;

let analyze_graph
      (type s)
      (module Opt : Model.OPTIMIZER with type state = s)
      ~cfg
      sample_batch
  : Report.graph_stats
  =
  let st0 = init_state (module Opt) ~cfg in
  let raw_ir =
    Ir.make_tree
      ~input:(Tree.pair Opt.state_tree Model.batch_tree)
      ~output:(Tree.pair Opt.state_tree Tree.value)
      (Model.step (module Opt))
      (st0, sample_batch)
  in
  let opt_ir = Pass.optimize raw_ir in
  let mlir = Stablehlo.of_ir ~optimize:false opt_ir in
  let stablehlo_lines =
    String.split_on_char '\n' mlir |> List.filter (( <> ) "") |> List.length
  in
  { raw = Analysis.analyze raw_ir; optimized = Analysis.analyze opt_ir; stablehlo_lines }
;;

let time_ms f =
  let t0 = Unix.gettimeofday () in
  let r = f () in
  r, (Unix.gettimeofday () -. t0) *. 1000.0
;;

let median sorted =
  let n = Array.length sorted in
  if n = 0
  then 0.0
  else if n mod 2 = 1
  then sorted.(n / 2)
  else 0.5 *. (sorted.((n / 2) - 1) +. sorted.(n / 2))
;;

let quantile sorted q =
  let n = Array.length sorted in
  if n = 0 then 0.0 else sorted.(min (n - 1) (max 0 (int_of_float (q *. float (n - 1)))))
;;

let summarize_times ~batch_size ~opt_flops ~compile_ms ~compiles ~backend_name times
  : Report.bench_result
  =
  let steps = List.length times in
  let sorted = Array.of_list times in
  Array.sort Float.compare sorted;
  let mean_ms =
    if steps = 0 then 0.0 else List.fold_left ( +. ) 0.0 times /. float steps
  in
  let samples_per_sec =
    if mean_ms > 0.0 then float batch_size /. (mean_ms /. 1000.0) else 0.0
  in
  let gflops_per_sec =
    if mean_ms > 0.0 then float opt_flops /. (mean_ms *. 1e6) else 0.0
  in
  { backend_name
  ; steps
  ; compile_ms
  ; mean_ms
  ; median_ms = median sorted
  ; p95_ms = quantile sorted 0.95
  ; min_ms = (if steps > 0 then sorted.(0) else 0.0)
  ; samples_per_sec
  ; gflops_per_sec
  ; compiles
  }
;;

let benchmark_backend
      (type s)
      (module Opt : Model.OPTIMIZER with type state = s)
      ~cfg
      ~opt_flops
      ~batches
      ~steps
      kind
      client
  =
  let backend, get_compiles = make_backend client kind in
  let step_fn = compile_step (module Opt) backend in
  let batch_at i = batches.(i mod Array.length batches) in
  let st0 = init_state (module Opt) ~cfg in
  let (st1, _), compile_ms = time_ms (fun () -> step_fn (st0, batch_at 0)) in
  let st_warm =
    Seq.init cfg.warmup (fun i -> batch_at (i + 1))
    |> Seq.fold_left (fun st b -> step_fn (st, b) |> fst) st1
  in
  let _, times =
    List.init steps (fun i -> batch_at (1 + cfg.warmup + i))
    |> List.fold_left_map
         (fun st b ->
            let (st', _), dt = time_ms (fun () -> step_fn (st, b)) in
            st', dt)
         st_warm
  in
  let result =
    summarize_times
      ~batch_size:cfg.batch_size
      ~opt_flops
      ~compile_ms
      ~compiles:(get_compiles ())
      ~backend_name:(backend_name kind)
      times
  in
  Report.print_bench_row result;
  result
;;

let train
      (type s)
      (module Opt : Model.OPTIMIZER with type state = s)
      ~cfg
      ~(train_ds : Data.dataset)
      ~(test_ds : Data.dataset)
      kind
      client
  =
  let backend, get_compiles = make_backend client kind in
  let step_fn = compile_step (module Opt) backend in
  let predict_fn =
    Compile.compile_tree
      ~backend
      ~input:(Tree.pair Model.mlp_tree Tree.value)
      ~output:Tree.value
      (fun (net, x) -> Model.predict net x)
  in
  let n_batches = train_ds.n / cfg.batch_size in
  let eval_chunk = min 1000 test_ds.n in
  let rng = Random.State.make [| cfg.seed + 1 |] in
  Printf.printf
    "\n== Training (%s, %d epochs, %d batches/epoch, eval_chunk=%d) ==\n"
    (backend_name kind)
    cfg.epochs
    n_batches
    eval_chunk;
  let st0 = init_state (module Opt) ~cfg in
  let init_loss, init_acc =
    Data.evaluate ~predict_fn ~net:(Opt.params st0) ~chunk_len:eval_chunk test_ds
  in
  Printf.printf
    "  epoch 0/%d  test_loss=%.4f  test_acc=%.2f%%\n%!"
    cfg.epochs
    init_loss
    init_acc;
  let _, epochs =
    List.init cfg.epochs (fun i -> i + 1)
    |> List.fold_left_map
         (fun st epoch ->
            let (st', loss_sum), elapsed_ms =
              time_ms (fun () ->
                Data.epoch_batches ~rng ~batch_size:cfg.batch_size train_ds
                |> Seq.fold_left
                     (fun (st, acc) b ->
                        let st', loss = step_fn (st, b) in
                        st', acc +. Ops.to_float loss)
                     (st, 0.0))
            in
            let epoch_secs = elapsed_ms /. 1000.0 in
            let train_loss = loss_sum /. float n_batches in
            let test_loss, test_acc =
              Data.evaluate
                ~predict_fn
                ~net:(Opt.params st')
                ~chunk_len:eval_chunk
                test_ds
            in
            let samples_per_sec =
              if epoch_secs > 0.0
              then float (n_batches * cfg.batch_size) /. epoch_secs
              else 0.0
            in
            let row : Report.epoch_result =
              { epoch; train_loss; test_loss; test_acc; epoch_secs; samples_per_sec }
            in
            Report.print_epoch_row ~total_epochs:cfg.epochs row;
            st', row)
         st0
  in
  if kind = Xla
  then Printf.printf "  XLA compilations during training+eval: %d\n" (get_compiles ());
  epochs
;;

let parse_args () =
  let cfg = ref default_config in
  let set f x = cfg := f !cfg x in
  let parse_opt = function
    | "sgd" -> Sgd
    | "adam" -> Adam
    | s -> raise (Arg.Bad ("unknown --opt: " ^ s ^ " (expected sgd or adam)"))
  in
  let parse_backend = function
    | "xla" -> Single Xla
    | "pass-jit" -> Single Pass_jit
    | "jit" -> Single Jit
    | "eager" -> Single Eager
    | "all" -> All
    | s ->
      raise
        (Arg.Bad
           ("unknown --backend: " ^ s ^ " (expected xla, pass-jit, jit, eager, or all)"))
  in
  let spec =
    [ ( "--data-dir"
      , Arg.String (set (fun c data_dir -> { c with data_dir }))
      , "DIR MNIST IDX directory (default: data/mnist)" )
    ; ( "--synthetic"
      , Arg.Unit (fun () -> set (fun c () -> { c with synthetic = true }) ())
      , " Use synthetic 10-class 784-d dataset" )
    ; ( "--train-size"
      , Arg.Int (set (fun c train_size -> { c with train_size }))
      , "N Cap training set size (0 = all)" )
    ; ( "--test-size"
      , Arg.Int (set (fun c test_size -> { c with test_size }))
      , "N Cap test set size (0 = all)" )
    ; ( "--epochs"
      , Arg.Int (set (fun c epochs -> { c with epochs }))
      , "N Number of training epochs (default: 5)" )
    ; ( "--batch-size"
      , Arg.Int (set (fun c batch_size -> { c with batch_size }))
      , "N Mini-batch size (default: 128)" )
    ; ( "--hidden"
      , Arg.Int (set (fun c hidden -> { c with hidden }))
      , "N Hidden layer width (default: 128)" )
    ; ( "--opt"
      , Arg.String (fun s -> set (fun c opt -> { c with opt }) (parse_opt s))
      , "sgd|adam Optimizer (default: sgd)" )
    ; ( "--lr"
      , Arg.Float (fun v -> set (fun c lr -> { c with lr }) (Some v))
      , "FLOAT Learning rate (default: 0.1 for sgd, 0.001 for adam)" )
    ; ( "--backend"
      , Arg.String
          (fun s -> set (fun c b -> { c with backend = Some b }) (parse_backend s))
      , "NAME xla|pass-jit|jit|eager|all (default: xla if plugin available else pass-jit)"
      )
    ; ( "--plugin"
      , Arg.String (fun s -> set (fun c plugin -> { c with plugin }) (Some s))
      , "PATH PJRT plugin .so path" )
    ; ( "--warmup"
      , Arg.Int (set (fun c warmup -> { c with warmup }))
      , "N Benchmark warmup steps (default: 3)" )
    ; ( "--bench-steps"
      , Arg.Int (set (fun c bench_steps -> { c with bench_steps }))
      , "N Timed steps for fast backends (default: 50)" )
    ; ( "--slow-steps"
      , Arg.Int (set (fun c slow_steps -> { c with slow_steps }))
      , "N Timed steps for non-XLA backends in --backend all (default: 5)" )
    ; "--seed", Arg.Int (set (fun c seed -> { c with seed })), "N RNG seed (default: 42)"
    ; ( "--no-train"
      , Arg.Unit (fun () -> set (fun c () -> { c with no_train = true }) ())
      , " Skip epoch training loop (benchmark only)" )
    ; ( "--json"
      , Arg.String (fun s -> set (fun c json_path -> { c with json_path }) (Some s))
      , "PATH Write JSON report" )
    ]
  in
  let usage =
    "tiny_ml_bench_mnist [OPTIONS]\n\nMNIST MLP training & benchmark for tiny.ml:"
  in
  Arg.parse
    (Arg.align spec)
    (fun s -> raise (Arg.Bad ("unexpected argument: " ^ s)))
    usage;
  !cfg
;;

let resolve_targets ~cfg ~has_client =
  let default_kind = if has_client then Xla else Pass_jit in
  let selection = Option.value cfg.backend ~default:(Single default_kind) in
  let bench_targets =
    match selection with
    | Single k -> [ k, cfg.bench_steps ]
    | All ->
      let cpu =
        [ Eager, cfg.slow_steps; Jit, cfg.slow_steps; Pass_jit, cfg.slow_steps ]
      in
      if has_client then cpu @ [ Xla, cfg.bench_steps ] else cpu
  in
  let train_target =
    match selection with
    | Single k -> k
    | All -> default_kind
  in
  bench_targets, train_target
;;

let main () =
  let cfg = parse_args () in
  let lr = resolve_lr cfg in
  let (module Opt) = make_optimizer ~opt:cfg.opt ~lr in
  let plugin_path =
    Option.fold ~none:(Pjrt.plugin_from_env ()) ~some:Option.some cfg.plugin
  in
  let client = Option.map Pjrt.load plugin_path in
  let pjrt : Report.pjrt_info option =
    Option.map
      (fun c ->
         let api_major, api_minor = Pjrt.api_version c in
         Report.{ platform = Pjrt.platform c; api_major; api_minor })
      client
  in
  let train_ds, test_ds =
    Data.load
      ~synthetic:cfg.synthetic
      ~data_dir:cfg.data_dir
      ~train_size:cfg.train_size
      ~test_size:cfg.test_size
      ~seed:cfg.seed
  in
  if cfg.batch_size <= 0 || cfg.batch_size > train_ds.n
  then
    Printf.ksprintf
      failwith
      "invalid --batch-size %d for train size %d"
      cfg.batch_size
      train_ds.n;
  let config_summary : Report.config_summary =
    { synthetic = cfg.synthetic
    ; data_dir = cfg.data_dir
    ; n_train = train_ds.n
    ; n_test = test_ds.n
    ; epochs = cfg.epochs
    ; batch_size = cfg.batch_size
    ; hidden = cfg.hidden
    ; optimizer = Opt.name
    ; lr
    ; warmup = cfg.warmup
    ; bench_steps = cfg.bench_steps
    ; slow_steps = cfg.slow_steps
    ; seed = cfg.seed
    }
  in
  Report.print_header ~pjrt ~cfg:config_summary;
  let max_steps = max cfg.bench_steps cfg.slow_steps in
  let batch_count = min 64 (1 + cfg.warmup + max_steps) in
  let batches =
    Data.batch_stream ~seed:(cfg.seed + 13) ~batch_size:cfg.batch_size train_ds
    |> Seq.take batch_count
    |> Array.of_seq
  in
  let graph = analyze_graph (module Opt) ~cfg batches.(0) in
  Report.print_graph_stats graph;
  let bench_targets, train_target =
    resolve_targets ~cfg ~has_client:(Option.is_some client)
  in
  Report.print_bench_header ~warmup:cfg.warmup;
  let benchmarks =
    List.map
      (fun (kind, steps) ->
         benchmark_backend
           (module Opt)
           ~cfg
           ~opt_flops:graph.optimized.flops
           ~batches
           ~steps
           kind
           client)
      bench_targets
  in
  let train_backend, epochs =
    if cfg.no_train || cfg.epochs <= 0
    then None, []
    else
      ( Some (backend_name train_target)
      , train (module Opt) ~cfg ~train_ds ~test_ds train_target client )
  in
  Option.iter
    (fun path ->
       Report.write_json
         path
         { config = config_summary; pjrt; graph; benchmarks; train_backend; epochs })
    cfg.json_path
;;

let () = main ()
