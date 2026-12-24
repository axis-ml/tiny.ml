(* Parameter values and fresh random draws are hidden graph inputs.
   Commit parameter writes from the hidden outputs after each call. *)

open Tracer

let default_backend = lazy (Option.value (Backend.Xla.of_env ()) ~default:Pass.jit)

let compile (module B : Compile.Backend) f inputs =
  let params, draws = Rng.collect (fun () -> Param.discover f inputs) in
  let shapes = List.map Param.shape params in
  let n = List.length inputs in
  let flat args =
    let xs, rest = Expert.Lists.split_at n args in
    let noise, values = Expert.Lists.split_at (List.length draws) rest in
    let subst = List.combine params values in
    let (ys, structure), touched, writes =
      Param.with_frame ~subst (fun () -> Rng.replay draws noise (fun () -> f xs))
    in
    if List.exists (fun p -> not (List.memq p params)) touched
    then invalid_arg "jit: the function read different Params when traced again";
    ys @ List.map snd writes, (structure, List.map fst writes)
  in
  let compiled = B.compile flat in
  let run xs =
    let outputs, (structure, written) =
      compiled (xs @ List.map Rng.draw draws @ List.map Param.get params)
    in
    let ys, updates = Expert.Lists.split_at (Tree.num_leaves structure) outputs in
    List.iter2 Param.set written updates;
    ys, structure
  in
  (* A shape change can select a branch that reads different parameters. *)
  let valid () = List.for_all2 (fun p shape -> Param.shape p = shape) params shapes in
  valid, run
;;

let jit_tree ?(backend = Lazy.force default_backend) ~input ~output f =
  if backend == Compile.eager
  then f
  else (
    let cache = Hashtbl.create 4 in
    fun x ->
      let xs, structure = Tree.flatten input x in
      let inputs = List.map Expert.Interp.aval xs in
      let key = structure, inputs in
      let run =
        match Hashtbl.find_opt cache key with
        | Some (valid, run) when valid () -> run
        | _ ->
          let flat = Tree.flat_fn input output f structure in
          let valid, run = compile backend flat inputs in
          Hashtbl.replace cache key (valid, run);
          run
      in
      let ys, result = run xs in
      Tree.unflatten output result ys)
;;

let jit ?backend f = jit_tree ?backend ~input:Tree.value ~output:Tree.value f
