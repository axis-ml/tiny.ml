(** A {!Tracer.Compile} backend that runs graphs on a PJRT device (XLA).

    {[
      let xla = Backend.Xla.backend (Pjrt.load "/path/to/pjrt_c_api_cpu_plugin.so") in
      let step = Compile.compile_tree ~backend:xla ~input:t ~output:t step in
      ...
    ]}

    Like [Compile.jit], it traces once per input structure and avals, optimizes
    the graph with {!Tracer.Pass.optimize}, and compiles it on first use. Small
    constants and uniform splats are inlined into StableHLO; larger non-uniform
    constants are hoisted into implicit device parameters and uploaded once per
    compiled executable. Under another transformation ([grad], [vmap], an outer
    [jit]), or when the function captures outer tracers, it binds a
    [Compile.Call] instead, exactly like [jit], so it composes the same way;
    those calls are interpreted, not compiled. *)

(** [on_compile] sees the StableHLO of each graph before it is compiled. *)
val backend : ?on_compile:(string -> unit) -> Pjrt.client -> Tracer.Compile.backend

(** {!backend} on the plugin named by [$TINY_ML_PJRT_PLUGIN], if set. Loads
    the plugin once per process. *)
val of_env : ?on_compile:(string -> unit) -> unit -> Tracer.Compile.backend option
