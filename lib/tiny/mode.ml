let training = ref true
let is_training () = !training

let eval f =
  let previous = !training in
  training := false;
  Fun.protect f ~finally:(fun () -> training := previous)
;;
