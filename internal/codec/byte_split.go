package codec

import (
	"encoding/binary"
	"errors"
	"fmt"
	"sync"

	"github.com/klauspost/compress/zstd"
)

// Byte-split (lane-split) framing for fp16 tensors.
//
// Each fp16 value is split by field rather than by byte:
//
//	exponent lane: the 5 exponent bits, one byte per value -> zstd
//	sign lane:     1 bit per value, bit-packed, raw
//	mantissa lane: the top `mbits` mantissa bits per value, bit-packed, raw
//
// Activation exponents cluster in a narrow band, so the exponent lane
// entropy-codes to roughly 2-3 bits per value; sign and mantissa are close to
// random and gain nothing from compression. Lossless mode keeps all 10
// mantissa bits. Lossy mode keeps 2, which is exactly the FP8 E5M2 format
// (fp16 truncated to its high byte).
//
// Note on the RFC's numbers: splitting the *high byte* of fp16 (sign + 5 exp
// + 2 mantissa bits) does not compress, because sign and mantissa bits are
// noise. Splitting by field is required. Lossless savings on fp16
// activations are ~10-15%; the large wins are E5M2 (~50%) or bf16 tensors,
// whose 8-bit exponent field is where most of the redundancy sits.
//
// Frame: "BS2" | mbits u8 | count u32 | expLen u32 | zstd(exp) | signs | mantissas

var (
	encPool = sync.Pool{New: func() any {
		e, _ := zstd.NewWriter(nil, zstd.WithEncoderLevel(zstd.SpeedDefault), zstd.WithEncoderConcurrency(1))
		return e
	}}
	decPool = sync.Pool{New: func() any {
		d, _ := zstd.NewReader(nil, zstd.WithDecoderConcurrency(1), zstd.WithDecoderMaxMemory(64<<20))
		return d
	}}
)

const (
	bsHeader          = 3 + 1 + 4 + 4
	maxByteSplitElems = 16 << 20
)

type bitWriter struct {
	buf  []byte
	acc  uint64
	nacc uint
}

func (w *bitWriter) write(v uint64, n uint) {
	w.acc |= v << w.nacc
	w.nacc += n
	for w.nacc >= 8 {
		w.buf = append(w.buf, byte(w.acc))
		w.acc >>= 8
		w.nacc -= 8
	}
}

func (w *bitWriter) flush() []byte {
	if w.nacc > 0 {
		w.buf = append(w.buf, byte(w.acc))
		w.acc, w.nacc = 0, 0
	}
	return w.buf
}

type bitReader struct {
	buf  []byte
	pos  int
	acc  uint64
	nacc uint
}

func (r *bitReader) read(n uint) (uint64, bool) {
	for r.nacc < n {
		if r.pos >= len(r.buf) {
			return 0, false
		}
		r.acc |= uint64(r.buf[r.pos]) << r.nacc
		r.pos++
		r.nacc += 8
	}
	v := r.acc & (1<<n - 1)
	r.acc >>= n
	r.nacc -= n
	return v, true
}

func packedLen(n int, bits uint) int { return (n*int(bits) + 7) / 8 }

// ByteSplitEncode compresses little-endian fp16 bytes. lossy keeps 2 mantissa
// bits (E5M2); otherwise the encoding is lossless.
func ByteSplitEncode(f16 []byte, lossy bool) []byte {
	n := len(f16) / 2
	mbits := uint(10)
	if lossy {
		mbits = 2
	}
	exp := make([]byte, n)
	signs := bitWriter{buf: make([]byte, 0, packedLen(n, 1))}
	mants := bitWriter{buf: make([]byte, 0, packedLen(n, mbits))}
	for i := 0; i < n; i++ {
		h := binary.LittleEndian.Uint16(f16[2*i:])
		exp[i] = byte(h>>10) & 0x1f
		signs.write(uint64(h>>15), 1)
		mants.write(uint64(h&0x3ff)>>(10-mbits), mbits)
	}
	enc := encPool.Get().(*zstd.Encoder)
	zexp := enc.EncodeAll(exp, nil)
	encPool.Put(enc)
	sb, mb := signs.flush(), mants.flush()

	out := make([]byte, 0, bsHeader+len(zexp)+len(sb)+len(mb))
	out = append(out, 'B', 'S', '2', byte(mbits))
	out = binary.LittleEndian.AppendUint32(out, uint32(n))
	out = binary.LittleEndian.AppendUint32(out, uint32(len(zexp)))
	out = append(out, zexp...)
	out = append(out, sb...)
	out = append(out, mb...)
	return out
}

// ByteSplitDecode reverses ByteSplitEncode, returning little-endian fp16 bytes.
func ByteSplitDecode(frame []byte) ([]byte, error) {
	return ByteSplitDecodeMax(frame, maxByteSplitElems)
}

// ByteSplitDecodeMax reverses ByteSplitEncode while bounding allocation by maxElems.
func ByteSplitDecodeMax(frame []byte, maxElems int) ([]byte, error) {
	if len(frame) < bsHeader || string(frame[:3]) != "BS2" {
		return nil, errors.New("byte-split: bad magic")
	}
	mbits := uint(frame[3])
	if mbits > 10 {
		return nil, errors.New("byte-split: bad mantissa width")
	}
	nu32 := binary.LittleEndian.Uint32(frame[4:])
	expU32 := binary.LittleEndian.Uint32(frame[8:])
	if maxElems < 0 || maxElems > maxByteSplitElems {
		maxElems = maxByteSplitElems
	}
	if uint64(nu32) > uint64(maxElems) {
		return nil, fmt.Errorf("byte-split: count %d exceeds cap %d", nu32, maxElems)
	}
	n := int(nu32)
	body := frame[bsHeader:]
	if uint64(expU32) > uint64(len(body)) {
		return nil, errors.New("byte-split: truncated exponent lane")
	}
	expLen := int(expU32)
	rest := body[expLen:]
	sl, ml := packedLen(n, 1), packedLen(n, mbits)
	if len(rest) != sl+ml {
		return nil, fmt.Errorf("byte-split: lanes are %d bytes, want %d", len(rest), sl+ml)
	}
	dec := decPool.Get().(*zstd.Decoder)
	exp, err := dec.DecodeAll(body[:expLen], make([]byte, 0, n))
	decPool.Put(dec)
	if err != nil {
		return nil, fmt.Errorf("byte-split: zstd: %w", err)
	}
	if len(exp) != n {
		return nil, fmt.Errorf("byte-split: exponent lane %d != %d", len(exp), n)
	}
	sr := bitReader{buf: rest[:sl]}
	mr := bitReader{buf: rest[sl:]}
	out := make([]byte, 2*n)
	for i := 0; i < n; i++ {
		s, _ := sr.read(1)
		m, _ := mr.read(mbits)
		h := uint16(s)<<15 | uint16(exp[i]&0x1f)<<10 | uint16(m)<<(10-mbits)
		binary.LittleEndian.PutUint16(out[2*i:], h)
	}
	return out, nil
}
