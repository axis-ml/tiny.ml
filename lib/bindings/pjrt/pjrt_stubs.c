/* OCaml stubs over the PJRT C API (pjrt_c_api.h, downloaded at build time at
   the plugin's version; see dune). A plugin is dlopen'ed at runtime; nothing
   links against XLA.

   Handles are custom blocks. Clients live for the whole process (buffers and
   executables point into them); buffers and executables are freed by their
   finalisers. Blocking calls run with the OCaml runtime lock released, on
   data that is either C-owned or a Bigarray rooted by the caller. */

#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/callback.h>
#include <caml/custom.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/signals.h>

#include "pjrt_c_api.h"

#define ARGS(T, x)                                                             \
  T x;                                                                         \
  memset(&x, 0, sizeof x);                                                     \
  x.struct_size = T##_STRUCT_SIZE

typedef struct {
  const PJRT_Api *api;
  PJRT_Client *client;
  PJRT_Device *device;
  int is_cpu;
} client_t;

typedef struct {
  const PJRT_Api *api;
  PJRT_LoadedExecutable *exe;
  size_t num_outputs;
} executable_t;

typedef struct {
  const PJRT_Api *api;
  PJRT_Buffer *buf;
} buffer_t;

/* ---------- errors ---------- */

static void raise_value(value s) {
  const value *exn = caml_named_value("Pjrt.Error");
  if (exn == NULL) caml_failwith(String_val(s));
  caml_raise_with_arg(*exn, s);
}

static void raise_message(const char *msg, size_t len) {
  raise_value(caml_alloc_initialized_string(len, msg));
}

static void raise_string(const char *msg) { raise_message(msg, strlen(msg)); }

/* Takes ownership of [e]; needs the runtime lock. */
static void check(const PJRT_Api *api, PJRT_Error *e) {
  if (e == NULL) return;
  ARGS(PJRT_Error_Message_Args, m);
  m.error = e;
  api->PJRT_Error_Message(&m);
  char *msg = malloc(m.message_size);
  size_t len = m.message_size;
  if (msg) memcpy(msg, m.message, len);
  ARGS(PJRT_Error_Destroy_Args, d);
  d.error = e;
  api->PJRT_Error_Destroy(&d);
  if (msg == NULL) raise_string("out of memory reading a PJRT error");
  value s = caml_alloc_initialized_string(len, msg);
  free(msg);
  raise_value(s);
}

/* Waits for and destroys [ev]; callable without the runtime lock. */
static PJRT_Error *await_event(const PJRT_Api *api, PJRT_Event *ev) {
  ARGS(PJRT_Event_Await_Args, a);
  a.event = ev;
  PJRT_Error *e = api->PJRT_Event_Await(&a);
  ARGS(PJRT_Event_Destroy_Args, d);
  d.event = ev;
  PJRT_Error *e2 = api->PJRT_Event_Destroy(&d);
  if (e == NULL) return e2;
  if (e2 != NULL) {
    ARGS(PJRT_Error_Destroy_Args, x);
    x.error = e2;
    api->PJRT_Error_Destroy(&x);
  }
  return e;
}

/* ---------- custom blocks ---------- */

static struct custom_operations client_ops = {
    "tiny_ml.pjrt.client",     custom_finalize_default,  custom_compare_default,
    custom_hash_default,       custom_serialize_default, custom_deserialize_default,
    custom_compare_ext_default, custom_fixed_length_default};

static void executable_finalize(value v) {
  executable_t *x = Data_custom_val(v);
  if (x->exe == NULL) return;
  ARGS(PJRT_LoadedExecutable_Destroy_Args, d);
  d.executable = x->exe;
  PJRT_Error *e = x->api->PJRT_LoadedExecutable_Destroy(&d);
  if (e) {
    ARGS(PJRT_Error_Destroy_Args, ed);
    ed.error = e;
    x->api->PJRT_Error_Destroy(&ed);
  }
  x->exe = NULL;
}

static struct custom_operations executable_ops = {
    "tiny_ml.pjrt.executable", executable_finalize,      custom_compare_default,
    custom_hash_default,       custom_serialize_default, custom_deserialize_default,
    custom_compare_ext_default, custom_fixed_length_default};

static void buffer_finalize(value v) {
  buffer_t *x = Data_custom_val(v);
  if (x->buf == NULL) return;
  ARGS(PJRT_Buffer_Destroy_Args, d);
  d.buffer = x->buf;
  PJRT_Error *e = x->api->PJRT_Buffer_Destroy(&d);
  if (e) {
    ARGS(PJRT_Error_Destroy_Args, ed);
    ed.error = e;
    x->api->PJRT_Error_Destroy(&ed);
  }
  x->buf = NULL;
}

static struct custom_operations buffer_ops = {
    "tiny_ml.pjrt.buffer",     buffer_finalize,          custom_compare_default,
    custom_hash_default,       custom_serialize_default, custom_deserialize_default,
    custom_compare_ext_default, custom_fixed_length_default};

#define Client_val(v) ((client_t *)Data_custom_val(v))
#define Executable_val(v) ((executable_t *)Data_custom_val(v))
#define Buffer_val(v) ((buffer_t *)Data_custom_val(v))

static value wrap_buffer(const PJRT_Api *api, PJRT_Buffer *buf, mlsize_t bytes) {
  value v = caml_alloc_custom_mem(&buffer_ops, sizeof(buffer_t), bytes);
  Buffer_val(v)->api = api;
  Buffer_val(v)->buf = buf;
  return v;
}

static mlsize_t buffer_bytes(const PJRT_Api *api, PJRT_Buffer *buf) {
  ARGS(PJRT_Buffer_Dimensions_Args, da);
  da.buffer = buf;
  PJRT_Error *e = api->PJRT_Buffer_Dimensions(&da);
  if (e != NULL) {
    ARGS(PJRT_Error_Destroy_Args, ed);
    ed.error = e;
    api->PJRT_Error_Destroy(&ed);
    return 0;
  }
  size_t bytes = sizeof(double);
  for (size_t i = 0; i < da.num_dims; i++) {
    if (da.dims[i] < 0) return 0;
    bytes *= (size_t)da.dims[i];
  }
  return (mlsize_t)bytes;
}

/* ---------- client ---------- */

value tiny_pjrt_load(value path) {
  CAMLparam1(path);
  CAMLlocal1(v);
  void *h = dlopen(String_val(path), RTLD_NOW | RTLD_LOCAL);
  if (h == NULL) raise_string(dlerror());
  const PJRT_Api *(*get)(void) = (const PJRT_Api *(*)(void))dlsym(h, "GetPjrtApi");
  if (get == NULL) raise_string("plugin has no GetPjrtApi symbol");
  const PJRT_Api *api = get();
  if (api == NULL) raise_string("GetPjrtApi returned NULL");
  if (api->pjrt_api_version.major_version != PJRT_API_MAJOR)
    raise_string("plugin PJRT major version differs from the bindings'");

  ARGS(PJRT_Plugin_Initialize_Args, init);
  check(api, api->PJRT_Plugin_Initialize(&init));

  ARGS(PJRT_Client_Create_Args, cc);
  caml_enter_blocking_section();
  PJRT_Error *e = api->PJRT_Client_Create(&cc);
  caml_leave_blocking_section();
  check(api, e);

  ARGS(PJRT_Client_AddressableDevices_Args, ad);
  ad.client = cc.client;
  check(api, api->PJRT_Client_AddressableDevices(&ad));
  if (ad.num_addressable_devices == 0) raise_string("plugin has no devices");

  ARGS(PJRT_Client_PlatformName_Args, pn);
  pn.client = cc.client;
  check(api, api->PJRT_Client_PlatformName(&pn));

  v = caml_alloc_custom(&client_ops, sizeof(client_t), 0, 1);
  Client_val(v)->api = api;
  Client_val(v)->client = cc.client;
  Client_val(v)->device = ad.addressable_devices[0];
  Client_val(v)->is_cpu =
      (pn.platform_name_size == 3 && memcmp(pn.platform_name, "cpu", 3) == 0);
  CAMLreturn(v);
}

value tiny_pjrt_api_version(value c) {
  CAMLparam1(c);
  CAMLlocal1(r);
  const PJRT_Api *api = Client_val(c)->api;
  r = caml_alloc_tuple(2);
  Store_field(r, 0, Val_int(api->pjrt_api_version.major_version));
  Store_field(r, 1, Val_int(api->pjrt_api_version.minor_version));
  CAMLreturn(r);
}

value tiny_pjrt_platform(value c) {
  CAMLparam1(c);
  client_t *cl = Client_val(c);
  ARGS(PJRT_Client_PlatformName_Args, a);
  a.client = cl->client;
  check(cl->api, cl->api->PJRT_Client_PlatformName(&a));
  CAMLreturn(caml_alloc_initialized_string(a.platform_name_size, a.platform_name));
}

/* ---------- compile ---------- */

/* CompileOptionsProto { executable_build_options { num_replicas: 1
   num_partitions: 1 } }. Without it XLA aborts the process. */
static const char compile_options[] = "\x1a\x04\x20\x01\x28\x01";

/* Same, plus env_option_overrides { key: "xla_cpu_enable_fast_min_max"
   value { bool_field: false } } so XLA:CPU lowers stablehlo.maximum with
   IEEE-754 NaN propagation and +0.0 > -0.0, matching StableHLO and OCaml
   Float.max (preserving commutativity for Pass.cse). */
static const char cpu_compile_options[] =
    "\x1a\x04\x20\x01\x28\x01"
    "\x3a\x21\x0a\x1b" "xla_cpu_enable_fast_min_max" "\x12\x02\x10\x00";

value tiny_pjrt_compile(value c, value mlir) {
  CAMLparam2(c, mlir);
  CAMLlocal1(v);
  client_t *cl = Client_val(c);
  const PJRT_Api *api = cl->api;
  size_t len = caml_string_length(mlir);
  char *code = malloc(len);
  if (code == NULL) caml_raise_out_of_memory();
  memcpy(code, String_val(mlir), len);

  ARGS(PJRT_Program, prog);
  prog.code = code;
  prog.code_size = len;
  prog.format = "mlir";
  prog.format_size = 4;
  ARGS(PJRT_Client_Compile_Args, a);
  a.client = cl->client;
  a.program = &prog;
  a.compile_options = cl->is_cpu ? cpu_compile_options : compile_options;
  a.compile_options_size =
      (cl->is_cpu ? sizeof cpu_compile_options : sizeof compile_options) - 1;
  caml_enter_blocking_section();
  PJRT_Error *e = api->PJRT_Client_Compile(&a);
  caml_leave_blocking_section();
  free(code);
  check(api, e);

  ARGS(PJRT_LoadedExecutable_GetExecutable_Args, ge);
  ge.loaded_executable = a.executable;
  check(api, api->PJRT_LoadedExecutable_GetExecutable(&ge));
  ARGS(PJRT_Executable_NumOutputs_Args, no);
  no.executable = ge.executable;
  PJRT_Error *e2 = api->PJRT_Executable_NumOutputs(&no);
  ARGS(PJRT_Executable_Destroy_Args, ed);
  ed.executable = ge.executable;
  PJRT_Error *e3 = api->PJRT_Executable_Destroy(&ed);
  check(api, e2);
  check(api, e3);

  v = caml_alloc_custom(&executable_ops, sizeof(executable_t), 1, 100);
  Executable_val(v)->api = api;
  Executable_val(v)->exe = a.executable;
  Executable_val(v)->num_outputs = no.num_outputs;
  CAMLreturn(v);
}

value tiny_pjrt_num_outputs(value x) { return Val_long(Executable_val(x)->num_outputs); }

/* ---------- buffers ---------- */

value tiny_pjrt_upload(value c, value arr) {
  CAMLparam2(c, arr);
  client_t *cl = Client_val(c);
  const PJRT_Api *api = cl->api;
  struct caml_ba_array *ba = Caml_ba_array_val(arr);
  if ((ba->flags & CAML_BA_KIND_MASK) != CAML_BA_FLOAT64 ||
      (ba->flags & CAML_BA_LAYOUT_MASK) != CAML_BA_C_LAYOUT)
    raise_string("upload: expected a float64 C-layout Bigarray");
  int64_t dims[CAML_BA_MAX_NUM_DIMS];
  size_t bytes = sizeof(double);
  for (int i = 0; i < ba->num_dims; i++) {
    dims[i] = ba->dim[i];
    bytes *= (size_t)ba->dim[i];
  }

  ARGS(PJRT_Client_BufferFromHostBuffer_Args, a);
  a.client = cl->client;
  a.data = ba->data;
  a.type = PJRT_Buffer_Type_F64;
  a.dims = dims;
  a.num_dims = ba->num_dims;
  a.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
  a.device = cl->device;
  /* [arr] is rooted and Bigarray data never moves, so the copy can run
     without the lock. */
  caml_enter_blocking_section();
  PJRT_Error *e = api->PJRT_Client_BufferFromHostBuffer(&a);
  if (e == NULL) e = await_event(api, a.done_with_host_buffer);
  caml_leave_blocking_section();
  check(api, e);
  CAMLreturn(wrap_buffer(api, a.buffer, bytes));
}

value tiny_pjrt_dims(value b) {
  CAMLparam1(b);
  CAMLlocal1(r);
  buffer_t *x = Buffer_val(b);
  ARGS(PJRT_Buffer_Dimensions_Args, a);
  a.buffer = x->buf;
  check(x->api, x->api->PJRT_Buffer_Dimensions(&a));
  r = caml_alloc(a.num_dims, 0);
  for (size_t i = 0; i < a.num_dims; i++) Store_field(r, i, Val_long(a.dims[i]));
  CAMLreturn(r);
}

value tiny_pjrt_download(value b) {
  CAMLparam1(b);
  CAMLlocal1(arr);
  buffer_t *x = Buffer_val(b);
  const PJRT_Api *api = x->api;

  ARGS(PJRT_Buffer_ElementType_Args, et);
  et.buffer = x->buf;
  check(api, api->PJRT_Buffer_ElementType(&et));
  if (et.type != PJRT_Buffer_Type_F64) raise_string("download: buffer is not f64");

  ARGS(PJRT_Buffer_Dimensions_Args, da);
  da.buffer = x->buf;
  check(api, api->PJRT_Buffer_Dimensions(&da));
  if (da.num_dims > CAML_BA_MAX_NUM_DIMS) raise_string("download: rank too large");
  intnat dims[CAML_BA_MAX_NUM_DIMS];
  size_t bytes = sizeof(double);
  for (size_t i = 0; i < da.num_dims; i++) {
    dims[i] = da.dims[i];
    bytes *= (size_t)da.dims[i];
  }
  arr = caml_ba_alloc(CAML_BA_FLOAT64 | CAML_BA_C_LAYOUT, da.num_dims, NULL, dims);
  if (bytes == 0) CAMLreturn(arr);

  ARGS(PJRT_Buffer_ToHostBuffer_Args, a);
  a.src = x->buf;
  a.dst = Caml_ba_data_val(arr);
  a.dst_size = bytes;
  caml_enter_blocking_section();
  PJRT_Error *e = api->PJRT_Buffer_ToHostBuffer(&a);
  if (e == NULL) e = await_event(api, a.event);
  caml_leave_blocking_section();
  check(api, e);
  CAMLreturn(arr);
}

/* ---------- execute ---------- */

value tiny_pjrt_execute(value xv, value args) {
  CAMLparam2(xv, args);
  CAMLlocal2(outs, b);
  executable_t *x = Executable_val(xv);
  const PJRT_Api *api = x->api;
  size_t nargs = Wosize_val(args), nouts = x->num_outputs;
  PJRT_Buffer **in = malloc((nargs + 1) * sizeof *in);
  PJRT_Buffer **out = calloc(nouts + 1, sizeof *out);
  if (in == NULL || out == NULL) {
    free(in);
    free(out);
    caml_raise_out_of_memory();
  }
  for (size_t i = 0; i < nargs; i++) in[i] = Buffer_val(Field(args, i))->buf;
  PJRT_Buffer *const *arg_lists[] = {in};
  PJRT_Buffer **out_lists[] = {out};
  PJRT_Event *done = NULL;

  ARGS(PJRT_ExecuteOptions, opts);
  ARGS(PJRT_LoadedExecutable_Execute_Args, a);
  a.executable = x->exe;
  a.options = &opts;
  a.argument_lists = arg_lists;
  a.num_devices = 1;
  a.num_args = nargs;
  a.output_lists = out_lists;
  a.device_complete_events = &done;
  /* [args] is rooted, so its buffers stay alive while unlocked. */
  caml_enter_blocking_section();
  PJRT_Error *e = api->PJRT_LoadedExecutable_Execute(&a);
  if (e == NULL && done != NULL) e = await_event(api, done);
  caml_leave_blocking_section();
  free(in);
  if (e != NULL) {
    for (size_t i = 0; i < nouts; i++)
      if (out[i]) {
        ARGS(PJRT_Buffer_Destroy_Args, d);
        d.buffer = out[i];
        PJRT_Error *de = api->PJRT_Buffer_Destroy(&d);
        if (de) {
          ARGS(PJRT_Error_Destroy_Args, ed);
          ed.error = de;
          api->PJRT_Error_Destroy(&ed);
        }
      }
    free(out);
    check(api, e);
  }

  outs = caml_alloc(nouts, 0);
  for (size_t i = 0; i < nouts; i++) {
    b = wrap_buffer(api, out[i], buffer_bytes(api, out[i]));
    Store_field(outs, i, b);
  }
  free(out);
  CAMLreturn(outs);
}
