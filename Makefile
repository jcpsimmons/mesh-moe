BIN := bin/mesh-moe
PROTOC_GEN := $(shell go env GOPATH)/bin

.PHONY: build test race proto demo lint clean

build:
	go build -o $(BIN) ./cmd/mesh-moe

test:
	go test ./...

race:
	go test -race -count=3 ./...

proto:
	PATH=$(PROTOC_GEN):$$PATH protoc -I proto \
		--go_out=gen --go_opt=paths=source_relative \
		--go-grpc_out=gen --go-grpc_opt=paths=source_relative \
		proto/mesh_moe/v1/*.proto

demo: build
	./scripts/demo.sh

lint:
	go vet ./...
	test -z "$$(gofmt -l internal cmd)"

clean:
	rm -rf bin
