open Tracer
open Expert

(* One trace of the function: its closed graph, the outer tracers it captured
   (passed as leading arguments), its executable, compiled on first use. *)
type 'aux entry =
  { graph : Ir.t
  ; captured : value list
  ; exe : Pjrt.executable Lazy.t
  ; aux : 'aux
  }

let run_on_device client exe arrays =
  List.map (Pjrt.upload client) arrays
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
        let exe =
          lazy
            (let mlir = Stablehlo.of_ir graph in
             on_compile mlir;
             Pjrt.compile client mlir)
        in
        let entry = { graph; captured; exe; aux } in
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
        | [], Some arrays -> run_on_device client (Lazy.force e.exe) arrays, e.aux
        | captured, _ ->
          (* Under a transformation: stage a call, like [Compile.jit]. *)
          ( Interp.bind (Compile.Call { name = "xla"; graph = e.graph }) (captured @ xs)
          , e.aux )
    ;;
  end)
;;

let client = lazy (Pjrt.plugin_from_env () |> Option.map Pjrt.load)
let of_env ?on_compile () = Lazy.force client |> Option.map (backend ?on_compile)
