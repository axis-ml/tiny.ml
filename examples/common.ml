open Tiny

type example =
  { name : string
  ; summary : string
  ; run : unit -> unit
  }

let title t = Printf.printf "\n-- %s --\n" t
let print label v = Printf.printf "  %-30s %s\n" label (Tensor.to_string v)

let show_graph g =
  Expert.Tracer.Ir.to_string g
  |> String.split_on_char '\n'
  |> List.filter (( <> ) "")
  |> List.iter (Printf.printf "    %s\n")
;;

let noisy_jit =
  Expert.Tracer.Compile.jit_with ~on_trace:(fun _ -> print_endline "  [traced]")
;;
