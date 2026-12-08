exception Error of string

let () = Callback.register_exception "Pjrt.Error" (Error "")

type f64_array = (float, Bigarray.float64_elt, Bigarray.c_layout) Bigarray.Genarray.t
type client
type executable
type buffer

external load : string -> client = "tiny_pjrt_load"
external api_version : client -> int * int = "tiny_pjrt_api_version"
external platform : client -> string = "tiny_pjrt_platform"
external compile : client -> string -> executable = "tiny_pjrt_compile"
external num_outputs : executable -> int = "tiny_pjrt_num_outputs" [@@noalloc]
external upload : client -> f64_array -> buffer = "tiny_pjrt_upload"
external execute : executable -> buffer array -> buffer array = "tiny_pjrt_execute"
external dims : buffer -> int array = "tiny_pjrt_dims"
external download : buffer -> f64_array = "tiny_pjrt_download"

let plugin_from_env () =
  match Sys.getenv_opt "TINY_ML_PJRT_PLUGIN" with
  | Some "" | None -> None
  | some -> some
;;
