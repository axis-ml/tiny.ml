(* MNIST IDX loader, synthetic generator, lazy batch streams, and pure evaluation. *)

open Tracer

type f64_vec = (float, Bigarray.float64_elt, Bigarray.c_layout) Bigarray.Array1.t

type dataset =
  { n : int
  ; images : f64_vec
  ; labels : int array
  }

let read_be_i32 ic =
  let b0 = input_byte ic in
  let b1 = input_byte ic in
  let b2 = input_byte ic in
  let b3 = input_byte ic in
  (b0 lsl 24) lor (b1 lsl 16) lor (b2 lsl 8) lor b3
;;

let find_file_exn ~kind dir names =
  match
    List.find_map
      (fun name ->
         let path = Filename.concat dir name in
         if Sys.file_exists path then Some path else None)
      names
  with
  | Some path -> path
  | None ->
    Printf.ksprintf
      failwith
      "MNIST %s file not found in %s (tried: %s). Pass --synthetic or download MNIST."
      kind
      dir
      (String.concat ", " names)
;;

let read_idx_images path ~limit =
  In_channel.with_open_bin path (fun ic ->
    let magic = read_be_i32 ic in
    if magic <> 2051
    then Printf.ksprintf failwith "%s: invalid IDX3 magic %d (expected 2051)" path magic;
    let n_total = read_be_i32 ic in
    let rows = read_be_i32 ic in
    let cols = read_be_i32 ic in
    if rows * cols <> Model.input_dim
    then
      Printf.ksprintf
        failwith
        "%s: expected 28x28 images (%d pixels), got %dx%d"
        path
        Model.input_dim
        rows
        cols;
    let n = if limit > 0 then min limit n_total else n_total in
    let total_floats = n * Model.input_dim in
    let buf = really_input_string ic total_floats in
    let inv255 = 1.0 /. 255.0 in
    let arr = Bigarray.Array1.create Bigarray.float64 Bigarray.c_layout total_floats in
    for i = 0 to total_floats - 1 do
      Bigarray.Array1.unsafe_set
        arr
        i
        (float_of_int (Char.code (String.unsafe_get buf i)) *. inv255)
    done;
    n, arr)
;;

let read_idx_labels path ~limit =
  In_channel.with_open_bin path (fun ic ->
    let magic = read_be_i32 ic in
    if magic <> 2049
    then Printf.ksprintf failwith "%s: invalid IDX1 magic %d (expected 2049)" path magic;
    let n_total = read_be_i32 ic in
    let n = if limit > 0 then min limit n_total else n_total in
    let buf = really_input_string ic n in
    let labels =
      Array.init n (fun i ->
        let lbl = Char.code (String.unsafe_get buf i) in
        if lbl < 0 || lbl >= Model.num_classes
        then Printf.ksprintf failwith "%s: label %d out of range [0, 9]" path lbl;
        lbl)
    in
    n, labels)
;;

let load_mnist_split ~dir ~img_names ~lbl_names ~limit =
  let img_path = find_file_exn ~kind:"image" dir img_names in
  let lbl_path = find_file_exn ~kind:"label" dir lbl_names in
  let n_img, images = read_idx_images img_path ~limit in
  let n_lbl, labels = read_idx_labels lbl_path ~limit in
  if n_img <> n_lbl
  then Printf.ksprintf failwith "MNIST count mismatch: %d images vs %d labels" n_img n_lbl;
  { n = n_img; images; labels }
;;

let make_synthetic ~seed ~n =
  let rng = Random.State.make [| seed |] in
  let band_len = Model.input_dim / Model.num_classes in
  let prototypes =
    Array.init Model.num_classes (fun c ->
      let start = c * band_len in
      Array.init Model.input_dim (fun j ->
        let harmonic = 0.25 *. max 0.0 (sin (float ((c + 1) * (j + 1)) *. 0.07)) in
        if j >= start && j < start + band_len then 0.80 +. harmonic else harmonic))
  in
  let images =
    Bigarray.Array1.create Bigarray.float64 Bigarray.c_layout (n * Model.input_dim)
  in
  let labels = Array.init n (fun i -> i mod Model.num_classes) in
  Array.iteri
    (fun i c ->
       let proto = prototypes.(c) in
       let base = i * Model.input_dim in
       for j = 0 to Model.input_dim - 1 do
         let v = proto.(j) +. (0.25 *. Model.rand_normal rng) in
         Bigarray.Array1.unsafe_set images (base + j) (min 1.0 (max 0.0 v))
       done)
    labels;
  { n; images; labels }
;;

let load ~synthetic ~data_dir ~train_size ~test_size ~seed =
  if synthetic
  then (
    let n_train = if train_size > 0 then train_size else 6000 in
    let n_test = if test_size > 0 then test_size else 1000 in
    make_synthetic ~seed ~n:n_train, make_synthetic ~seed:(seed + 997) ~n:n_test)
  else (
    let train =
      load_mnist_split
        ~dir:data_dir
        ~img_names:[ "train-images-idx3-ubyte"; "train-images.idx3-ubyte" ]
        ~lbl_names:[ "train-labels-idx1-ubyte"; "train-labels.idx1-ubyte" ]
        ~limit:train_size
    in
    let test =
      load_mnist_split
        ~dir:data_dir
        ~img_names:[ "t10k-images-idx3-ubyte"; "t10k-images.idx3-ubyte" ]
        ~lbl_names:[ "t10k-labels-idx1-ubyte"; "t10k-labels.idx1-ubyte" ]
        ~limit:test_size
    in
    train, test)
;;

let shuffle_indices rng n =
  let a = Array.init n Fun.id in
  for i = n - 1 downto 1 do
    let j = Random.State.int rng (i + 1) in
    let tmp = a.(i) in
    a.(i) <- a.(j);
    a.(j) <- tmp
  done;
  a
;;

let make_batch ds indices ~offset ~len : Model.batch =
  let x_ga =
    Bigarray.Genarray.create Bigarray.float64 Bigarray.c_layout [| len; Model.input_dim |]
  in
  let y_ga =
    Bigarray.Genarray.create
      Bigarray.float64
      Bigarray.c_layout
      [| len; Model.num_classes |]
  in
  Bigarray.Genarray.fill y_ga 0.0;
  let x2 = Bigarray.reshape_2 x_ga len Model.input_dim in
  let y2 = Bigarray.reshape_2 y_ga len Model.num_classes in
  for row = 0 to len - 1 do
    let idx = indices.(offset + row) in
    let src = Bigarray.Array1.sub ds.images (idx * Model.input_dim) Model.input_dim in
    Bigarray.Array1.blit src (Bigarray.Array2.slice_left x2 row);
    Bigarray.Array2.set y2 row ds.labels.(idx) 1.0
  done;
  { x = Ops.of_ndarray x_ga; y = Ops.of_ndarray y_ga }
;;

let make_image_chunk ds ~offset ~valid_len ~chunk_len =
  let x_ga =
    Bigarray.Genarray.create
      Bigarray.float64
      Bigarray.c_layout
      [| chunk_len; Model.input_dim |]
  in
  if valid_len < chunk_len then Bigarray.Genarray.fill x_ga 0.0;
  let x2 = Bigarray.reshape_2 x_ga chunk_len Model.input_dim in
  for row = 0 to valid_len - 1 do
    let src =
      Bigarray.Array1.sub ds.images ((offset + row) * Model.input_dim) Model.input_dim
    in
    Bigarray.Array1.blit src (Bigarray.Array2.slice_left x2 row)
  done;
  Ops.of_ndarray x_ga
;;

let epoch_batches ~rng ~batch_size ds =
  let indices = shuffle_indices rng ds.n in
  let n_batches = ds.n / batch_size in
  Seq.init n_batches (fun i ->
    make_batch ds indices ~offset:(i * batch_size) ~len:batch_size)
;;

let batch_stream ~seed ~batch_size ds =
  let rng = Random.State.make [| seed |] in
  Seq.forever (fun () -> epoch_batches ~rng ~batch_size ds) |> Seq.concat
;;

let eval_chunks ~chunk_len ds =
  Seq.unfold
    (fun offset ->
       if offset >= ds.n
       then None
       else (
         let valid_len = min chunk_len (ds.n - offset) in
         let x = make_image_chunk ds ~offset ~valid_len ~chunk_len in
         Some ((x, offset, valid_len), offset + valid_len)))
    0
;;

let score_row logits2 row target =
  let pred_cls, max_logit =
    Seq.init Model.num_classes (fun c -> c, Bigarray.Array2.get logits2 row c)
    |> Seq.fold_left
         (fun ((_, best_v) as best) ((_, v) as cur) -> if v > best_v then cur else best)
         (0, Float.neg_infinity)
  in
  let sum_exp =
    Seq.init Model.num_classes (fun c ->
      exp (Bigarray.Array2.get logits2 row c -. max_logit))
    |> Seq.fold_left ( +. ) 0.0
  in
  let nll = max_logit +. log sum_exp -. Bigarray.Array2.get logits2 row target in
  let hit = if pred_cls = target then 1 else 0 in
  hit, nll
;;

let evaluate ~predict_fn ~net ~chunk_len ds =
  let hits, total_loss =
    eval_chunks ~chunk_len ds
    |> Seq.fold_left
         (fun (hits, loss_acc) (x, offset, valid_len) ->
            let logits = predict_fn (net, x) |> Ops.to_ndarray in
            let logits2 = Bigarray.reshape_2 logits chunk_len Model.num_classes in
            Seq.init valid_len (fun row -> score_row logits2 row ds.labels.(offset + row))
            |> Seq.fold_left (fun (h, l) (hit, nll) -> h + hit, l +. nll) (hits, loss_acc))
         (0, 0.0)
  in
  total_loss /. float ds.n, 100.0 *. float hits /. float ds.n
;;
