(** Bindings to the PJRT C API: load an XLA plugin, compile StableHLO, move
    float64 arrays to and from the device, execute.

    {[
      let c = Pjrt.load "/path/to/libpjrt_cpu.dylib" in
      let exe = Pjrt.compile c mlir in
      let ys = Pjrt.execute exe (Array.map (Pjrt.upload c) xs) in
      Array.map Pjrt.download ys
    ]}

    Every function raises {!Error} on a PJRT error. *)

exception Error of string

type f64_array = (float, Bigarray.float64_elt, Bigarray.c_layout) Bigarray.Genarray.t

(** A plugin's client, bound to its first device. Lives until the process
    exits. *)
type client

(** Freed by the GC. *)
type executable

(** An array on the device. Freed by the GC. *)
type buffer

(** [dlopen]s a plugin and creates a client. Load each plugin once. *)
val load : string -> client

(** [$TINY_ML_PJRT_PLUGIN], if set and non-empty. *)
val plugin_from_env : unit -> string option

(** The plugin's PJRT API version, [(major, minor)]. *)
val api_version : client -> int * int

(** e.g. ["cpu"]. *)
val platform : client -> string

(** StableHLO MLIR text to an executable for the client's device. *)
val compile : client -> string -> executable

val num_outputs : executable -> int

(** Copies the array to the device. *)
val upload : client -> f64_array -> buffer

(** Runs on one device; inputs in [@main]'s parameter order. *)
val execute : executable -> buffer array -> buffer array

val dims : buffer -> int array

(** Copies the buffer to a new array. Raises {!Error} if it is not f64. *)
val download : buffer -> f64_array
