open Tracer
open Expert

(* One trace of the function: its closed graph, the outer tracers it captured
   (passed as leading arguments), its executable and hoisted constant buffers,
   compiled on first use. *)
type 'aux entry =
  { graph : Ir.t
  ; captured : value list
  ; compiled : (Pjrt.executable * Pjrt.buffer list) Lazy.t
  ; aux : 'aux
  }

let is_inline_const (a : Ndarray.t) =
  let n = Ndarray.size a in
  if n <= 64
  then true
  else (
    let fa = Bigarray.reshape_1 a n in
    let b0 = Int64.bits_of_float (Bigarray.Array1.unsafe_get fa 0) in
    let rec uniform i =
      i = n
      || (Int64.equal (Int64.bits_of_float (Bigarray.Array1.unsafe_get fa i)) b0
          && uniform (i + 1))
    in
    uniform 1)
;;

let hoist_large_consts (g : Ir.t) : Ir.t * Ndarray.t list =
  let inline_consts, hoisted =
    List.partition (fun (_, a) -> is_inline_const a) g.consts
  in
  match hoisted with
  | [] -> g, []
  | _ ->
    let hoisted_vars, hoisted_arrays = List.split hoisted in
    let device_graph =
      Ir.Unchecked.graph
        ~captures:g.captures
        ~consts:inline_consts
        ~params:(hoisted_vars @ g.params)
        ~eqns:g.eqns
        ~outputs:g.outputs
        ~num_vars:g.num_vars
        ()
    in
    if !Private.debug then Ir.invariant device_graph;
    device_graph, hoisted_arrays
;;

let run_on_device client (exe, const_bufs) arrays =
  let arg_bufs = List.map (Pjrt.upload client) arrays in
  const_bufs @ arg_bufs
  |> Array.of_list
  |> Pjrt.execute exe
  |> Array.to_list
  |> List.map (fun b -> Pjrt.download b |> Interp.of_ndarray)
;;

let backend ?(on_compile = ignore) client : Compile.backend =
  (module struct
    let name = "xla"

    let compile f =
      let cache = Hashtbl.create 8 in
      let trace avals =
        let g, aux = Ir.trace_aux f avals in
        let graph, captured = Ir.closure_convert g in
        let graph = Pass.optimize graph in
        let compiled =
          lazy
            (let device_graph, hoisted = hoist_large_consts graph in
             let mlir = Stablehlo.of_ir ~optimize:false device_graph in
             on_compile mlir;
             let exe = Pjrt.compile client mlir in
             let const_bufs = List.map (Pjrt.upload client) hoisted in
             exe, const_bufs)
        in
        let entry = { graph; captured; compiled; aux } in
        (* Captured tracers differ per call, so such a trace is not reused. *)
        (match captured with
         | [] -> Hashtbl.add cache avals entry
         | _ -> ());
        entry
      in
      fun xs ->
        let avals = List.map Interp.aval xs in
        let e =
          match Hashtbl.find_opt cache avals with
          | Some e -> e
          | None -> trace avals
        in
        let arrays = List.map Interp.to_ndarray_opt xs |> Lists.all_some in
        match e.captured, arrays with
        | [], Some arrays -> run_on_device client (Lazy.force e.compiled) arrays, e.aux
        | captured, _ ->
          (* Under a transformation: stage a call, like [Compile.jit]. *)
          ( Interp.bind (Compile.Call { name = "xla"; graph = e.graph }) (captured @ xs)
          , e.aux )
    ;;
  end)
;;

let client = lazy (Pjrt.plugin_from_env () |> Option.map Pjrt.load)
let of_env ?on_compile () = Lazy.force client |> Option.map (backend ?on_compile)
