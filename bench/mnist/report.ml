(* Structured reporting: algebraic JSON serializer and stdout tables. *)

open Tracer

module Json = struct
  type t =
    | Null
    | Bool of bool
    | Int of int
    | Float of float
    | String of string
    | Array of t list
    | Object of (string * t) list

  let escape s =
    let buf = Buffer.create (String.length s + 8) in
    String.iter
      (function
        | '"' -> Buffer.add_string buf "\\\""
        | '\\' -> Buffer.add_string buf "\\\\"
        | '\n' -> Buffer.add_string buf "\\n"
        | '\r' -> Buffer.add_string buf "\\r"
        | '\t' -> Buffer.add_string buf "\\t"
        | c -> Buffer.add_char buf c)
      s;
    Buffer.contents buf
  ;;

  let opt f = function
    | None -> Null
    | Some x -> f x
  ;;

  let rec render indent = function
    | Null -> "null"
    | Bool b -> string_of_bool b
    | Int i -> string_of_int i
    | Float f when not (Float.is_finite f) -> "null"
    | Float f -> Printf.sprintf "%.12g" f
    | String s -> Printf.sprintf "\"%s\"" (escape s)
    | Array [] -> "[]"
    | Array xs ->
      let pad = String.make (indent + 2) ' ' in
      let close = String.make indent ' ' in
      let items = List.map (fun x -> pad ^ render (indent + 2) x) xs in
      "[\n" ^ String.concat ",\n" items ^ "\n" ^ close ^ "]"
    | Object [] -> "{}"
    | Object kvs ->
      let pad = String.make (indent + 2) ' ' in
      let close = String.make indent ' ' in
      let fields =
        List.map
          (fun (k, v) ->
             Printf.sprintf "%s%s: %s" pad (render 0 (String k)) (render (indent + 2) v))
          kvs
      in
      "{\n" ^ String.concat ",\n" fields ^ "\n" ^ close ^ "}"
  ;;

  let to_string t = render 0 t ^ "\n"

  let write path t =
    Out_channel.with_open_text path (fun oc -> Out_channel.output_string oc (to_string t))
  ;;
end

type graph_stats =
  { raw : Analysis.stats
  ; optimized : Analysis.stats
  ; stablehlo_lines : int
  }

type bench_result =
  { backend_name : string
  ; steps : int
  ; compile_ms : float
  ; mean_ms : float
  ; median_ms : float
  ; p95_ms : float
  ; min_ms : float
  ; samples_per_sec : float
  ; gflops_per_sec : float
  ; compiles : int
  }

type epoch_result =
  { epoch : int
  ; train_loss : float
  ; test_loss : float
  ; test_acc : float
  ; epoch_secs : float
  ; samples_per_sec : float
  }

type pjrt_info =
  { platform : string
  ; api_major : int
  ; api_minor : int
  }

type config_summary =
  { synthetic : bool
  ; data_dir : string
  ; n_train : int
  ; n_test : int
  ; epochs : int
  ; batch_size : int
  ; hidden : int
  ; optimizer : string
  ; lr : float
  ; warmup : int
  ; bench_steps : int
  ; slow_steps : int
  ; seed : int
  }

type run_summary =
  { config : config_summary
  ; pjrt : pjrt_info option
  ; graph : graph_stats
  ; benchmarks : bench_result list
  ; train_backend : string option
  ; epochs : epoch_result list
  }

let print_header ~pjrt ~cfg =
  Printf.printf "== tiny.ml MNIST MLP Benchmark ==\n";
  (match pjrt with
   | Some p ->
     Printf.printf "PJRT plugin: %s (API %d.%d)\n" p.platform p.api_major p.api_minor
   | None ->
     Printf.printf "PJRT plugin: none (set TINY_ML_PJRT_PLUGIN or --plugin for XLA)\n");
  Printf.printf
    "Dataset:     %s (train=%d, test=%d)\n"
    (if cfg.synthetic then "synthetic" else cfg.data_dir)
    cfg.n_train
    cfg.n_test;
  Printf.printf
    "Model:       MLP %d -> %d -> %d (ReLU + log_softmax CE), opt=%s, lr=%.4g, bs=%d\n"
    Model.input_dim
    cfg.hidden
    Model.num_classes
    cfg.optimizer
    cfg.lr
    cfg.batch_size
;;

let print_graph_stats g =
  Printf.printf "\n== Step Graph Analysis ==\n";
  Printf.printf "  raw:       %s\n" (Analysis.to_string g.raw);
  Printf.printf "  optimized: %s\n" (Analysis.to_string g.optimized);
  Printf.printf "  stablehlo: %d lines\n" g.stablehlo_lines
;;

let print_bench_header ~warmup =
  Printf.printf "\n== Step Benchmark (pre-batched, warmup=%d) ==\n" warmup;
  Printf.printf
    "  %-10s %-6s %-11s %-10s %-10s %-10s %-10s %-11s %-8s\n%!"
    "backend"
    "steps"
    "compile_ms"
    "mean_ms"
    "med_ms"
    "p95_ms"
    "min_ms"
    "samples/s"
    "GFLOP/s"
;;

let print_bench_row r =
  Printf.printf
    "  %-10s %-6d %11.2f %10.3f %10.3f %10.3f %10.3f %11.1f %8.3f\n%!"
    r.backend_name
    r.steps
    r.compile_ms
    r.mean_ms
    r.median_ms
    r.p95_ms
    r.min_ms
    r.samples_per_sec
    r.gflops_per_sec
;;

let print_epoch_row ~total_epochs e =
  Printf.printf
    "  epoch %d/%d  train_loss=%.4f  test_loss=%.4f  test_acc=%.2f%%  time=%.2fs  (%.0f \
     samples/s)\n\
     %!"
    e.epoch
    total_epochs
    e.train_loss
    e.test_loss
    e.test_acc
    e.epoch_secs
    e.samples_per_sec
;;

let json_of_stats (s : Analysis.stats) =
  Json.Object
    [ "eqns", Int s.eqns
    ; "flops", Int s.flops
    ; "bytes_moved", Int s.bytes_moved
    ; "peak_memory", Int s.peak_memory
    ; "memory_lower_bound", Int s.memory_lower_bound
    ]
;;

let json_of_bench b =
  Json.Object
    [ "backend", String b.backend_name
    ; "steps", Int b.steps
    ; "compile_ms", Float b.compile_ms
    ; "mean_ms", Float b.mean_ms
    ; "median_ms", Float b.median_ms
    ; "p95_ms", Float b.p95_ms
    ; "min_ms", Float b.min_ms
    ; "samples_per_sec", Float b.samples_per_sec
    ; "gflops_per_sec", Float b.gflops_per_sec
    ; "compiles", Int b.compiles
    ]
;;

let json_of_epoch e =
  Json.Object
    [ "epoch", Int e.epoch
    ; "train_loss", Float e.train_loss
    ; "test_loss", Float e.test_loss
    ; "test_acc", Float e.test_acc
    ; "epoch_secs", Float e.epoch_secs
    ; "samples_per_sec", Float e.samples_per_sec
    ]
;;

let json_of_summary s =
  let c = s.config in
  Json.Object
    [ ( "config"
      , Object
          [ "synthetic", Bool c.synthetic
          ; "n_train", Int c.n_train
          ; "n_test", Int c.n_test
          ; "epochs", Int c.epochs
          ; "batch_size", Int c.batch_size
          ; "hidden", Int c.hidden
          ; "optimizer", String c.optimizer
          ; "lr", Float c.lr
          ; "warmup", Int c.warmup
          ; "bench_steps", Int c.bench_steps
          ; "slow_steps", Int c.slow_steps
          ; "seed", Int c.seed
          ] )
    ; ( "pjrt"
      , Json.opt
          (fun p ->
             Json.Object
               [ "platform", String p.platform
               ; "api_major", Int p.api_major
               ; "api_minor", Int p.api_minor
               ])
          s.pjrt )
    ; ( "graph_analysis"
      , Object
          [ "raw", json_of_stats s.graph.raw
          ; "optimized", json_of_stats s.graph.optimized
          ; "stablehlo_lines", Int s.graph.stablehlo_lines
          ] )
    ; "benchmarks", Array (List.map json_of_bench s.benchmarks)
    ; ( "training"
      , Object
          [ "backend", Json.opt (fun b -> Json.String b) s.train_backend
          ; "epochs", Array (List.map json_of_epoch s.epochs)
          ] )
    ]
;;

let write_json path summary =
  json_of_summary summary |> Json.write path;
  Printf.printf "\nWrote JSON report: %s\n" path
;;
