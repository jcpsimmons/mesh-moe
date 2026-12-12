package codec

import (
	"fmt"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
)

// ParseCodec maps a config string to a wire codec.
func ParseCodec(s string) mogv1.CompressionCodec {
	switch s {
	case "none", "":
		return mogv1.CompressionCodec_COMPRESSION_CODEC_NONE
	case "fp8", "fp8_quant", "byte_split_lossy":
		return mogv1.CompressionCodec_COMPRESSION_CODEC_FP8_QUANT
	default:
		return mogv1.CompressionCodec_COMPRESSION_CODEC_BYTE_SPLIT_ZSTD
	}
}

// EncodeTensor packs float32 values as an fp16 TensorPayload with the codec.
// FP8_QUANT is byte-split with the mantissa lane dropped (lossy).
func EncodeTensor(v []float32, shape []uint32, c mogv1.CompressionCodec) *mogv1.TensorPayload {
	raw := F32sToF16Bytes(v)
	p := &mogv1.TensorPayload{Shape: shape, Dtype: "fp16", Codec: c}
	switch c {
	case mogv1.CompressionCodec_COMPRESSION_CODEC_BYTE_SPLIT_ZSTD:
		p.Data = ByteSplitEncode(raw, false)
	case mogv1.CompressionCodec_COMPRESSION_CODEC_FP8_QUANT:
		p.Data = ByteSplitEncode(raw, true)
	default:
		p.Codec = mogv1.CompressionCodec_COMPRESSION_CODEC_NONE
		p.Data = raw
	}
	return p
}

// DecodeTensor unpacks a TensorPayload into float32 values.
func DecodeTensor(p *mogv1.TensorPayload) ([]float32, error) {
	if p == nil {
		return nil, fmt.Errorf("nil tensor payload")
	}
	if p.Dtype != "fp16" {
		return nil, fmt.Errorf("unsupported dtype %q", p.Dtype)
	}
	want := 1
	for _, d := range p.Shape {
		if d == 0 || int(d) > maxByteSplitElems/want {
			return nil, fmt.Errorf("invalid tensor shape %v", p.Shape)
		}
		want *= int(d)
	}
	raw := p.Data
	switch p.Codec {
	case mogv1.CompressionCodec_COMPRESSION_CODEC_BYTE_SPLIT_ZSTD, mogv1.CompressionCodec_COMPRESSION_CODEC_FP8_QUANT:
		var err error
		if raw, err = ByteSplitDecodeMax(p.Data, want); err != nil {
			return nil, err
		}
	}
	if len(raw) != 2*want {
		return nil, fmt.Errorf("tensor size %d bytes, shape wants %d", len(raw), 2*want)
	}
	return F16BytesToF32s(raw, nil), nil
}
