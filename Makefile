BIN := bin/meshmog
PROTOC_GEN := $(shell go env GOPATH)/bin

.PHONY: build install test race proto demo demo-gpu llama lint clean

# llama.cpp for the GPU backend, built with ggml RPC. Every node must run the
# same commit (the RPC protocol is version-checked). Qwen4 needs a commit that
# supports the qwen4exp architecture: point LLAMA_REPO/LLAMA_REF at it.
LLAMA_REPO ?= https://github.com/ggml-org/llama.cpp.git
LLAMA_REF  ?= master
LLAMA_DIR  ?= $(HOME)/.meshmog/llama.cpp
LLAMA_GPU  ?= $(if $(filter Darwin,$(shell uname -s)),-DGGML_METAL=ON,-DGGML_CUDA=ON)

build:
	go build -o $(BIN) ./cmd/meshmog

install:
	go install ./cmd/meshmog

test:
	go test ./...

race:
	go test -race -count=3 ./...

proto:
	mkdir -p gen
	PATH=$(PROTOC_GEN):$$PATH protoc -I proto \
		--go_out=gen --go_opt=paths=source_relative \
		--go-grpc_out=gen --go-grpc_opt=paths=source_relative \
		proto/meshmog/v1/*.proto

demo: build
	./scripts/demo.sh

demo-gpu: build
	./scripts/demo-gpu.sh

llama:
	test -d $(LLAMA_DIR) || git clone $(LLAMA_REPO) $(LLAMA_DIR)
	cd $(LLAMA_DIR) && git fetch $(LLAMA_REPO) $(LLAMA_REF) && git checkout FETCH_HEAD
	cmake -S $(LLAMA_DIR) -B $(LLAMA_DIR)/build $(LLAMA_GPU) -DGGML_RPC=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
	cmake --build $(LLAMA_DIR)/build -j --target ggml-rpc-server llama-server

lint:
	go vet ./...
	test -z "$$(gofmt -l internal cmd)"

clean:
	rm -rf bin
