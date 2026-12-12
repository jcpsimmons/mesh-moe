// Package codec holds tensor wire formats: IEEE fp16 conversion, the
// byte-split + zstd activation codec, and client-side orthogonal obfuscation.
package codec

import (
	"encoding/binary"
	"math"
)

// F32ToF16 converts a float32 to IEEE 754 half precision with round-to-nearest-even.
func F32ToF16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16((b >> 16) & 0x8000)
	exp := int32((b>>23)&0xff) - 127 + 15
	mant := b & 0x7fffff

	switch {
	case (b>>23)&0xff == 0xff: // Inf / NaN
		if mant != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	case exp >= 0x1f: // overflow -> Inf
		return sign | 0x7c00
	case exp <= 0: // subnormal or zero
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint32(14 - exp)
		half := uint32(1) << (shift - 1)
		r := mant >> shift
		rem := mant & ((1 << shift) - 1)
		if rem > half || (rem == half && r&1 == 1) {
			r++
		}
		return sign | uint16(r)
	}
	r := uint32(exp)<<10 | mant>>13
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && r&1 == 1) {
		r++ // may carry into exponent; that is correct rounding (incl. to Inf)
	}
	return sign | uint16(r)
}

// F16ToF32 converts IEEE half precision to float32 exactly.
func F16ToF32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h & 0x3ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// subnormal: normalise
		e := uint32(127 - 15 + 1)
		for mant&0x400 == 0 {
			mant <<= 1
			e--
		}
		mant &= 0x3ff
		return math.Float32frombits(sign | e<<23 | mant<<13)
	case 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+127-15)<<23 | mant<<13)
}

// RoundF16 rounds every element through fp16 in place. Used to make local and
// remote expert paths bit-identical: anything that crosses the wire is fp16.
func RoundF16(v []float32) {
	for i, x := range v {
		v[i] = F16ToF32(F32ToF16(x))
	}
}

// F32sToF16Bytes packs float32 values as little-endian fp16.
func F32sToF16Bytes(v []float32) []byte {
	out := make([]byte, 2*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint16(out[2*i:], F32ToF16(x))
	}
	return out
}

// F16BytesToF32s unpacks little-endian fp16 into dst (allocated if nil).
func F16BytesToF32s(b []byte, dst []float32) []float32 {
	n := len(b) / 2
	if cap(dst) < n {
		dst = make([]float32, n)
	}
	dst = dst[:n]
	for i := 0; i < n; i++ {
		dst[i] = F16ToF32(binary.LittleEndian.Uint16(b[2*i:]))
	}
	return dst
}
