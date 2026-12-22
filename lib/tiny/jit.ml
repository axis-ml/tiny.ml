(* jit over flat tensor lists. Params the function reads become hidden
   inputs and params it writes hidden outputs, written back after each call;
   so a compiled training step updates the model like an eager one. *)

open Tracer

let default_backend =
  lazy
    (match Backend.Xla.of_env () with
     | Some b -> b
     | None -> Pass.jit)
;;

let jit_list ?backend f =
  let backend =
    match backend with
    | Some b -> b
    | None -> Lazy.force default_backend
  in
  let module B = (val backend : Compile.Backend) in
  (* Per input avals: the params read, and the compiled function. *)
  let entries = Hashtbl.create 4 in
  let entry xs =
    let avals = List.map Expert.Interp.aval xs in
    match Hashtbl.find_opt entries avals with
    | Some e -> e
    | None ->
      let ps = Param.discover f avals in
      let n_xs = List.length xs in
      let flat l =
        let xs, vs =
          List.filteri (fun i _ -> i < n_xs) l, List.filteri (fun i _ -> i >= n_xs) l
        in
        let ys, touched, writes =
          Param.with_frame ~subst:(List.combine ps vs) (fun () -> f xs)
        in
        if List.exists (fun (p : Param.t) -> not (List.memq p ps)) touched
        then invalid_arg "jit: the function read different Params when traced again";
        ys @ List.map snd writes, (List.length ys, List.map fst writes)
      in
      let e = ps, B.compile flat in
      Hashtbl.add entries avals e;
      e
  in
  fun xs ->
    let ps, compiled = entry xs in
    let outs, (n_ys, written) = compiled (xs @ List.map Param.get ps) in
    let ys = List.filteri (fun i _ -> i < n_ys) outs in
    let ws = List.filteri (fun i _ -> i >= n_ys) outs in
    List.iter2 Param.set written ws;
    ys
;;

let one = function
  | [ y ] -> y
  | _ -> assert false
;;

let jit ?backend f =
  let g = jit_list ?backend (fun xs -> [ f (one xs) ]) in
  fun x -> one (g [ x ])
;;

let jit2 ?backend f =
  let g =
    jit_list ?backend (function
      | [ x; y ] -> [ f x y ]
      | _ -> assert false)
  in
  fun x y -> one (g [ x; y ])
;;

let jit3 ?backend f =
  let g =
    jit_list ?backend (function
      | [ x; y; z ] -> [ f x y z ]
      | _ -> assert false)
  in
  fun x y z -> one (g [ x; y; z ])
;;
