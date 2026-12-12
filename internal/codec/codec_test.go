package codec

import (
	"math"
	"math/rand/v2"
	"testing"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
)

func TestF16RoundTripAllValues(t *testing.T) {
	for h := 0; h < 1<<16; h++ {
		f := F16ToF32(uint16(h))
		if math.IsNaN(float64(f)) {
			continue
		}
		if got := F32ToF16(f); got != uint16(h) {
			t.Fatalf("h=%#04x -> %g -> %#04x", h, f, got)
		}
	}
}

func TestF16Rounding(t *testing.T) {
	cases := map[float32]float32{1.0: 1.0, 65504: 65504, 1e6: float32(math.Inf(1)), 1.00048828125: 1.0 /* tie to even */}
	for in, want := range cases {
		if got := F16ToF32(F32ToF16(in)); got != want {
			t.Errorf("%g -> %g, want %g", in, got, want)
		}
	}
}

func activations(n int) []float32 {
	r := rand.New(rand.NewPCG(1, 2))
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(r.NormFloat64() * 0.8)
	}
	return v
}

func TestByteSplitLossless(t *testing.T) {
	v := activations(8192)
	raw := F32sToF16Bytes(v)
	frame := ByteSplitEncode(raw, false)
	back, err := ByteSplitDecode(frame)
	if err != nil {
		t.Fatal(err)
	}
	if string(back) != string(raw) {
		t.Fatal("lossless round trip differs")
	}
	t.Logf("fp16 %d B -> byte-split %d B (%.1f%% smaller)", len(raw), len(frame), 100*(1-float64(len(frame))/float64(len(raw))))
	if len(frame) >= len(raw) {
		t.Fatalf("byte split did not compress: %d >= %d", len(frame), len(raw))
	}
}

func TestByteSplitLossyKeepsExponent(t *testing.T) {
	v := activations(1024)
	p := EncodeTensor(v, []uint32{1024}, mogv1.CompressionCodec_COMPRESSION_CODEC_FP8_QUANT)
	got, err := DecodeTensor(p)
	if err != nil {
		t.Fatal(err)
	}
	for i := range v {
		if v[i] == 0 {
			continue
		}
		rel := math.Abs(float64(got[i]-v[i])) / math.Abs(float64(v[i]))
		if rel > 0.25 {
			t.Fatalf("value %d: %g vs %g (rel %.2f)", i, got[i], v[i], rel)
		}
	}
}

func TestOrthogonalExpertEquivariance(t *testing.T) {
	const n, ffn = 32, 48
	q := NewOrthogonal(n, 42)
	// Q^T Q x == x
	x := activations(n)
	back := q.ApplyT(q.Apply(x))
	for i := range x {
		if math.Abs(float64(back[i]-x[i])) > 1e-4 {
			t.Fatalf("Q not orthogonal at %d: %g vs %g", i, back[i], x[i])
		}
	}
	r := rand.New(rand.NewPCG(3, 4))
	mk := func(k int) []float32 {
		m := make([]float32, k)
		for i := range m {
			m[i] = float32(r.NormFloat64() * 0.2)
		}
		return m
	}
	w1, w3, w2 := mk(ffn*n), mk(ffn*n), mk(n*ffn)
	ffnFwd := func(w1, w3, w2, x []float32) []float32 {
		act := make([]float32, ffn)
		for i := 0; i < ffn; i++ {
			var a, b float32
			for k := 0; k < n; k++ {
				a += w1[i*n+k] * x[k]
				b += w3[i*n+k] * x[k]
			}
			act[i] = a / (1 + float32(math.Exp(float64(-a)))) * b
		}
		out := make([]float32, n)
		for j := 0; j < n; j++ {
			for i := 0; i < ffn; i++ {
				out[j] += w2[j*ffn+i] * act[i]
			}
		}
		return out
	}
	r1, r3, r2 := q.RotateExpert(w1, w3, w2, ffn)
	plain := ffnFwd(w1, w3, w2, x)
	// peer sees only Qx and rotated weights; client un-rotates
	got := q.ApplyT(ffnFwd(r1, r3, r2, q.Apply(x)))
	for i := range plain {
		if math.Abs(float64(got[i]-plain[i])) > 1e-3 {
			t.Fatalf("rotated expert differs at %d: %g vs %g", i, got[i], plain[i])
		}
	}
}

func TestByteSplitLossyRatio(t *testing.T) {
	raw := F32sToF16Bytes(activations(8192))
	frame := ByteSplitEncode(raw, true)
	t.Logf("fp16 %d B -> E5M2 byte-split %d B (%.1f%% smaller)", len(raw), len(frame), 100*(1-float64(len(frame))/float64(len(raw))))
	if len(frame) > len(raw)*55/100 {
		t.Fatalf("lossy frame too large: %d", len(frame))
	}
}

func TestByteSplitRejectsGiantCount(t *testing.T) {
	// "BS2" | mbits=10 | count=0xffffffff | expLen=0
	frame := []byte{'B', 'S', '2', 10, 0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0}
	if _, err := ByteSplitDecode(frame); err == nil {
		t.Fatal("expected giant count to fail")
	}
	if _, err := DecodeTensor(&mogv1.TensorPayload{
		Dtype: "fp16",
		Shape: []uint32{4},
		Codec: mogv1.CompressionCodec_COMPRESSION_CODEC_BYTE_SPLIT_ZSTD,
		Data:  []byte{'B', 'S', '2', 10, 8, 0, 0, 0, 0, 0, 0, 0},
	}); err == nil {
		t.Fatal("expected shape/count mismatch to fail")
	}
}
