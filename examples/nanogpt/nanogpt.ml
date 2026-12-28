(* A character-level GPT inspired by https://github.com/karpathy/nanoGPT. *)
open Tiny

let context = 16
let width = 32
let heads = 4
let layers = 2
let batch_size = 4

(* Tanh approximation to GELU. *)
let gelu x =
  let open Tensor in
  let cubic = scale (integer_pow ~exponent:3 x) ~by:0.044715 in
  let gate = tanh (scale (add x cubic) ~by:(Float.sqrt (2. /. Float.pi))) in
  mul (scale x ~by:0.5) (add (scalar 1.) gate)
;;

let block () =
  let residual layer =
    let norm = Nn.layer_norm width in
    let drop ~training = Nn.dropout ~training ~p:0.1 in
    fun ~training x -> Tensor.add x (drop ~training (layer (norm x)))
  in
  let attention = Nn.self_attention ~causal:true ~heads width in
  let hidden = 4 * width in
  let mlp = Nn.sequential [ Nn.linear width hidden; gelu; Nn.linear hidden width ] in
  let attn = residual attention
  and ff = residual mlp in
  fun ~training x -> ff ~training (attn ~training x)
;;

let gpt vocab =
  let table = Param.create (Random.normal ~std:0.02 [| vocab; width |]) in
  let tokens ids = Tensor.matmul (Nn.one_hot ~classes:vocab ids) (Param.get table) in
  let positions = Nn.embedding context width in
  let drop ~training = Nn.dropout ~training ~p:0.1 in
  let blocks = List.init layers (fun _ -> block ()) in
  let norm = Nn.layer_norm width in
  fun ~training ids ->
    let time = (Tensor.shape ids).(1) in
    let x = Tensor.add (tokens ids) (positions (Tensor.arange time)) in
    let x =
      norm (List.fold_left (fun x block -> block ~training x) (drop ~training x) blocks)
    in
    Tensor.matmul x (Tensor.transpose (Param.get table))
;;

(* Tiny Shakespeare is ASCII, so sorting bytes matches nanoGPT's character IDs. *)
let tokenizer text =
  let ids = Array.make 256 (-1) in
  String.iter (fun c -> ids.(Char.code c) <- 0) text;
  let chars = Buffer.create 256 in
  Array.iteri
    (fun i id ->
       if id >= 0
       then (
         ids.(i) <- Buffer.length chars;
         Buffer.add_char chars (Char.chr i)))
    ids;
  let encode c =
    let id = ids.(Char.code c) in
    if id < 0 then invalid_arg (Printf.sprintf "prompt byte %C absent from corpus" c);
    float id
  in
  Buffer.contents chars, encode
;;

let batch data ~start ~stop =
  let starts =
    Array.init batch_size (fun _ -> start + Stdlib.Random.int (stop - start - context))
  in
  let window offset =
    Array.init (batch_size * context) (fun i ->
      data.(starts.(i / context) + (i mod context) + offset))
    |> Tensor.of_array ~shape:[| batch_size; context |]
  in
  window 0, window 1
;;

let sample probs =
  let rec choose i r =
    if r < probs.(i) || i = Array.length probs - 1
    then i
    else choose (i + 1) (r -. probs.(i))
  in
  choose 0 (Stdlib.Random.float 1.)
;;

let generate model chars encode prompt count temperature =
  let text = Buffer.create (String.length prompt + count) in
  Buffer.add_string text prompt;
  for _ = 1 to count do
    let n = Buffer.length text in
    let time = min n context in
    let ids = Array.init time (fun i -> encode (Buffer.nth text (n - time + i))) in
    let probs =
      model (Tensor.of_array ~shape:[| 1; time |] ids)
      |> Tensor.slice ~axis:1 ~start:(time - 1) ~stop:time
      |> Tensor.scale ~by:(1. /. temperature)
      |> Nn.softmax
      |> Tensor.to_array
    in
    Buffer.add_char text chars.[sample probs]
  done;
  Buffer.contents text
;;

let () =
  let file = ref "data/shakespeare_char/input.txt" in
  let steps = ref 200
  and count = ref 160
  and temperature = ref 0.8 in
  let prompt = ref "" in
  Arg.parse
    [ "--input", Arg.Set_string file, "FILE training text"
    ; "--steps", Arg.Set_int steps, "N training updates (200)"
    ; "--prompt", Arg.Set_string prompt, "TEXT generation prefix (first byte by default)"
    ; "--tokens", Arg.Set_int count, "N bytes to generate (160)"
    ; "--temperature", Arg.Set_float temperature, "T sampling temperature (0.8)"
    ]
    (fun s -> raise (Arg.Bad ("unexpected argument " ^ s)))
    "nanogpt [options]";
  if !steps < 0 || !count < 0 || not (Float.is_finite !temperature && !temperature > 0.)
  then invalid_arg "expected nonnegative steps and tokens and a positive temperature";
  let text = In_channel.with_open_bin !file In_channel.input_all in
  let n = String.length text in
  let split = n * 9 / 10 in
  if min split (n - split) <= context then invalid_arg "need at least 161 bytes of text";
  let chars, encode = tokenizer text in
  let data = Array.init n (fun i -> encode text.[i]) in
  let prompt = if !prompt = "" then String.sub text 0 1 else !prompt in
  String.iter (fun c -> ignore (encode c)) prompt;
  Random.seed 42;
  Stdlib.Random.init 42;
  let model = gpt (String.length chars) in
  let loss ~training (x, y) = Nn.cross_entropy (model ~training x) y in
  let opt = Optim.adam ~lr:0.003 ~beta2:0.99 ~clip_norm:1. () in
  let step = train_with_metrics opt (fun xy -> loss ~training:true xy, []) in
  let validation = batch data ~start:split ~stop:n in
  Printf.printf "%d bytes, %d symbols, context %d\n%!" n (String.length chars) context;
  for i = 1 to !steps do
    let train_loss, _ = step (batch data ~start:0 ~stop:split) in
    if i = 1 || i mod 50 = 0 || i = !steps
    then (
      let valid_loss = loss ~training:false validation in
      Printf.printf
        "step %4d  train %.3f  val %.3f\n%!"
        i
        (Tensor.to_float train_loss)
        (Tensor.to_float valid_loss))
  done;
  print_endline (generate (model ~training:false) chars encode prompt !count !temperature)
;;
