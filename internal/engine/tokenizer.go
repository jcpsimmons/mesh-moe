package engine

// Byte-level tokenizer: ids 0-255 are raw bytes, then BOS/EOS/PAD.
const (
	TokBOS = 256
	TokEOS = 257
	TokPAD = 258
)

func Encode(s string) []int {
	out := []int{TokBOS}
	for _, b := range []byte(s) {
		out = append(out, int(b))
	}
	return out
}

// DecodeToken renders one token for display. Synthetic models emit arbitrary
// bytes, so non-printables are shown as \xNN.
func DecodeToken(id int) string {
	switch {
	case id == TokBOS:
		return "<s>"
	case id == TokEOS:
		return "</s>"
	case id >= 256:
		return ""
	case id >= 0x20 && id < 0x7f:
		return string(rune(id))
	case id == '\n':
		return "\n"
	}
	const hex = "0123456789abcdef"
	return `\x` + string(hex[id>>4]) + string(hex[id&15])
}
