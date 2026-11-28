open Common
open Lang

let register p ~name ~n ~impl ~partials =
  Prim.register
    p
    ~name
    ~abstract_eval:(fun p avals -> [ Builtin.n_ary p n avals ])
    ~impl:(fun _ arrays -> [ impl arrays ]);
  Autodiff.Derivatives.register_elementwise p ~partials:(fun _ xs _ -> partials xs);
  Batching.Batching.register_rule p Batching.Batching.elementwise_rule
;;

let unary ~name ~impl ~deriv =
  let module M = struct
    type Prim.t += P
  end
  in
  register
    M.P
    ~name
    ~n:1
    ~impl:(function
      | [ x ] -> Ndarray.map impl x
      | l -> Prim.arity_error M.P ~expected:1 l)
    ~partials:(List.map (fun x -> Some (deriv x)));
  fun x -> Interp.bind1 M.P [ x ]
;;

let binary ~name ~impl ~deriv =
  let module M = struct
    type Prim.t += P
  end
  in
  register
    M.P
    ~name
    ~n:2
    ~impl:(function
      | [ x; y ] -> Ndarray.map2 impl x y
      | l -> Prim.arity_error M.P ~expected:2 l)
    ~partials:(function
      | [ x; y ] ->
        let dx, dy = deriv x y in
        [ Some dx; Some dy ]
      | l -> Prim.arity_error M.P ~expected:2 l);
  fun x y -> Interp.bind1 M.P (Ops.broadcast_operands M.P [ x; y ])
;;
