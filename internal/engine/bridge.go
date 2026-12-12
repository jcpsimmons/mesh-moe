package engine

// Backend is the seam between mesh-moe's scheduling/transport layers and the
// tensor runtime. The reference implementation is pure Go (this package). A
// production backend binds llama.cpp or MLX over CGo and implements the same
// three operations against GGUF tensors:
//
//   - DecodeExpert: turn a fetched shard into device-resident weights
//   - Mix:          run the routed-expert FFN for one layer
//   - Step:         run attention + router + shared expert for one token
//
// Build tag `llamacpp` is reserved for that binding; it is not part of this
// repository yet (see README, "Engine backends").
type Backend interface {
	Name() string
	DecodeExpert(shard []byte, hidden, ffn int) (*ExpertWeights, error)
}

// Reference is the pure-Go backend.
type Reference struct{}

func (Reference) Name() string { return "reference-go" }
func (Reference) DecodeExpert(b []byte, hidden, ffn int) (*ExpertWeights, error) {
	return DecodeExpert(b, hidden, ffn)
}
