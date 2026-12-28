DUNE ?= opam exec -- dune
EXAMPLES := basics training jit extending
PJRT_COMMIT := 70fe66213b73c5953d92eb25d2606bd6004d47c3
PJRT_HEADER_SHA256 := a38827698466b7ac81b2402ad144d027a8566714d94d649fba74a37be464ece4
PJRT_HEADER := third_party/xla/pjrt_c_api.h

PJRT_VERSION := 0.114.0
PJRT_DIR ?= $(HOME)/.local/share/pjrt/cpu-$(PJRT_VERSION)
PJRT_PLUGIN := $(PJRT_DIR)/pjrt_c_api_cpu_v$(PJRT_VERSION)_plugin.so
PJRT_URL := https://github.com/gomlx/pjrt-cpu-binaries/releases/download/v$(PJRT_VERSION)
PJRT_PLATFORM := $(shell uname -s | tr A-Z a-z)_$(shell uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/')
PJRT_SHA256_linux_amd64 := d3f6eaaa0fb9e1d7996e1cc150c1a09980fe66cce729847cbd9c84de17c236f7
PJRT_SHA256_linux_arm64 := d9c6184b76e1f977554131f73cc9116476159532dcb66648d14a24649080ff16
PJRT_SHA256_darwin_arm64 := 6360b7885723ede68cbb30b3c5c6a180ff24fc0ae5546aff5f43ef6bb3783a5f
PJRT_SHA256 := $(PJRT_SHA256_$(PJRT_PLATFORM))

TINY_ML_PJRT_PLUGIN ?= $(wildcard $(PJRT_PLUGIN))
export TINY_ML_PJRT_PLUGIN

.DEFAULT_GOAL := help

.PHONY: help
help:
	@echo "targets:"
	@echo "  setup      deps, then pjrt: everything a fresh clone needs"
	@echo "  deps       install deps, test deps and dev tools"
	@echo "  pjrt       download the PJRT CPU plugin for the XLA backend"
	@echo "  build      build everything"
	@echo "  examples   run every example"
	@echo "  list       list the examples"
	@echo "  <name>     run one example: $(EXAMPLES)"
	@echo "  xla        run the XLA demo"
	@echo "  mnist      train an MLP on MNIST with the Tiny API"
	@echo "  nanogpt    train on Tiny Shakespeare (pass NANOGPT_ARGS=...)"
	@echo "  bench      run the MNIST benchmark (pass BENCH_ARGS=...)"
	@echo "  test       run the tests"
	@echo "  promote    accept snapshot changes"
	@echo "  lint       check formatting"
	@echo "  fmt        format the code in place"
	@echo "  ci         lint, build, test"
	@echo "  watch      rebuild on file changes"
	@echo "  doc        build the API docs"
	@echo "  doc-open   build the API docs and open them in a browser"
	@echo "  doc-serve  build the API docs and serve them on localhost:8000"
	@echo "  clean      remove _build"
	@echo "  pjrt-header  re-download the PJRT C API header"

.PHONY: setup
setup: deps pjrt

.PHONY: deps
deps: $(PJRT_HEADER)
	opam install . --deps-only --with-test --with-dev-setup

.PHONY: pjrt
pjrt: $(PJRT_PLUGIN)
	@echo "PJRT plugin: $(PJRT_PLUGIN)"
	@echo "make uses it by itself; to use it with dune directly:"
	@echo "  export TINY_ML_PJRT_PLUGIN=\"$(PJRT_PLUGIN)\""

$(PJRT_PLUGIN):
	@test -n "$(PJRT_SHA256)" \
	  || { echo "no PJRT CPU plugin for $(PJRT_PLATFORM); set TINY_ML_PJRT_PLUGIN to your own" >&2; exit 1; }
	@mkdir -p "$(PJRT_DIR)"
	@archive=$$(mktemp) \
	  && echo "downloading the PJRT $(PJRT_VERSION) CPU plugin for $(PJRT_PLATFORM)" \
	  && curl -fL --retry 3 --progress-bar -o "$$archive" \
	       "$(PJRT_URL)/pjrt_cpu_$(PJRT_PLATFORM).tar.gz" \
	  && echo "$(PJRT_SHA256)  $$archive" | shasum -a 256 -c - \
	  && tar -xzOf "$$archive" "$(notdir $(PJRT_PLUGIN))" > "$@.part" \
	  && chmod 755 "$@.part" \
	  && mv "$@.part" "$@"

.PHONY: build
build:
	$(DUNE) build

.PHONY: examples
examples:
	$(DUNE) exec tiny_ml

.PHONY: list
list:
	$(DUNE) exec tiny_ml -- --list

.PHONY: $(EXAMPLES)
$(EXAMPLES):
	$(DUNE) exec tiny_ml -- $@

.PHONY: xla
xla:
	$(DUNE) exec tiny_ml_xla

.PHONY: mnist
mnist:
	$(DUNE) exec tiny_ml_mnist

data/shakespeare_char/input.txt:
	mkdir -p $(@D)
	@set -e; tmp=$$(mktemp "$@.XXXXXX"); trap 'rm -f "$$tmp"' EXIT; \
	  curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o "$$tmp"; \
	  echo "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed  $$tmp" | shasum -a 256 -c -; \
	  mv "$$tmp" "$@"

.PHONY: nanogpt
nanogpt: $(if $(filter --input --input=%,$(NANOGPT_ARGS)),,data/shakespeare_char/input.txt)
	$(DUNE) exec examples/nanogpt/nanogpt.exe -- $(NANOGPT_ARGS)

.PHONY: bench
bench:
	$(DUNE) exec tiny_ml_bench_mnist -- $(BENCH_ARGS)

.PHONY: test
test:
	$(DUNE) test

.PHONY: promote
promote:
	$(DUNE) promote

.PHONY: lint
lint:
	$(DUNE) build @fmt

.PHONY: fmt
fmt:
	$(DUNE) fmt

.PHONY: ci
ci: lint build test

.PHONY: watch
watch:
	$(DUNE) build --watch

DOC_HTML := _build/default/_doc/_html

.PHONY: doc
doc:
	$(DUNE) build @doc
	@echo "docs: $(DOC_HTML)/tiny_ml/index.html"

.PHONY: doc-open
doc-open: doc
	@xdg-open $(DOC_HTML)/tiny_ml/index.html 2>/dev/null \
	  || open $(DOC_HTML)/tiny_ml/index.html

.PHONY: doc-serve
doc-serve: doc
	@echo "http://localhost:8000/tiny_ml/"
	python3 -m http.server 8000 --directory $(DOC_HTML)

.PHONY: clean
clean:
	$(DUNE) clean

.PHONY: pjrt-header
pjrt-header:
	rm -f $(PJRT_HEADER)
	$(MAKE) $(PJRT_HEADER)

$(PJRT_HEADER):
	mkdir -p $(dir $(PJRT_HEADER))
	curl -fsSL --retry 3 -o $(PJRT_HEADER).tmp \
	  https://raw.githubusercontent.com/openxla/xla/$(PJRT_COMMIT)/xla/pjrt/c/pjrt_c_api.h
	echo '$(PJRT_HEADER_SHA256)  $(PJRT_HEADER).tmp' | shasum -a 256 -c -s \
	  || { rm -f $(PJRT_HEADER).tmp; echo 'pjrt_c_api.h: sha256 mismatch' >&2; exit 1; }
	mv $(PJRT_HEADER).tmp $(PJRT_HEADER)
