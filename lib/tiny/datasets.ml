(* MNIST from IDX files: images [n; 784] scaled to [0, 1], labels [n]. *)

open Tracer

let files =
  [ "train-images-idx3-ubyte"
  ; "train-labels-idx1-ubyte"
  ; "t10k-images-idx3-ubyte"
  ; "t10k-labels-idx1-ubyte"
  ]
;;

let mirror = "https://ossci-datasets.s3.amazonaws.com/mnist"

let fetch dir name =
  let path = Filename.concat dir name in
  Printf.printf "downloading %s/%s.gz\n%!" mirror name;
  let cmd =
    Printf.sprintf
      "curl -fsSL %s | gunzip > %s"
      (Filename.quote (mirror ^ "/" ^ name ^ ".gz"))
      (Filename.quote (path ^ ".part"))
  in
  if Sys.command cmd <> 0 then failwith ("Datasets.mnist: could not download " ^ name);
  Sys.rename (path ^ ".part") path
;;

let rec mkdir_p dir =
  if not (Sys.file_exists dir)
  then (
    mkdir_p (Filename.dirname dir);
    Sys.mkdir dir 0o755)
;;

let read_be_i32 ic =
  let b = really_input_string ic 4 in
  (Char.code b.[0] lsl 24)
  lor (Char.code b.[1] lsl 16)
  lor (Char.code b.[2] lsl 8)
  lor Char.code b.[3]
;;

(* An IDX file of unsigned bytes: [magic], then its dims, then the data. *)
let read_idx path ~magic ~rank ~scale =
  In_channel.with_open_bin path (fun ic ->
    let m = read_be_i32 ic in
    if m <> magic
    then Printf.ksprintf failwith "%s: bad IDX magic %d (expected %d)" path m magic;
    let dims = Array.init rank (fun _ -> read_be_i32 ic) in
    let size = Array.fold_left ( * ) 1 dims in
    let buf = really_input_string ic size in
    let shape = if rank = 1 then dims else [| dims.(0); size / dims.(0) |] in
    Ndarray.init shape (fun i -> float (Char.code (String.unsafe_get buf i)) *. scale)
    |> Ops.of_ndarray)
;;

let mnist ?(dir = "data/mnist") ?(download = false) () =
  let missing =
    List.filter (fun f -> not (Sys.file_exists (Filename.concat dir f))) files
  in
  if missing <> [] && not download
  then
    Printf.ksprintf
      failwith
      "Datasets.mnist: %s not found in %s; pass ~download:true"
      (String.concat ", " missing)
      dir;
  if missing <> [] then mkdir_p dir;
  List.iter (fetch dir) missing;
  let images name =
    read_idx (Filename.concat dir name) ~magic:2051 ~rank:3 ~scale:(1. /. 255.)
  in
  let labels name = read_idx (Filename.concat dir name) ~magic:2049 ~rank:1 ~scale:1. in
  ( (images "train-images-idx3-ubyte", labels "train-labels-idx1-ubyte")
  , (images "t10k-images-idx3-ubyte", labels "t10k-labels-idx1-ubyte") )
;;
