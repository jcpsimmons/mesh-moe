// Package license verifies meshmog Pro license tokens.
//
// A token is "MMPRO1.<base64url payload>.<base64url ed25519 signature>". It is
// verified offline against the public key compiled into the binary, so a clan
// never has to phone home. One license covers a whole clan: the holder
// installs it and it travels with the roster gossip.
package license

import (
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
)

const prefix = "MMPRO1."

// PublicKey verifies license signatures. The matching private key is not in
// this repository. Tests swap it.
var PublicKey = mustKey("LSSS-rU4AKV1HV5aH0k07K5hU-V5H-GrWw585G8u-Qw")

// Claims is the signed payload.
type Claims struct {
	Email   string `json:"email"`
	Plan    string `json:"plan"`              // clan-pro
	ClanID  string `json:"clan_id,omitempty"` // empty = valid for any clan the holder installs it in
	Seats   int    `json:"seats"`
	Issued  int64  `json:"iat"`
	Expires int64  `json:"exp"`
}

func mustKey(s string) ed25519.PublicKey {
	b, err := base64.RawURLEncoding.DecodeString(s)
	if err != nil || len(b) != ed25519.PublicKeySize {
		panic("license: bad embedded public key")
	}
	return ed25519.PublicKey(b)
}

// Issue signs claims. Used by the vendor's issuing tool and by tests.
func Issue(priv ed25519.PrivateKey, c Claims) string {
	b, _ := json.Marshal(c)
	return prefix + base64.RawURLEncoding.EncodeToString(b) + "." + base64.RawURLEncoding.EncodeToString(ed25519.Sign(priv, b))
}

// Verify checks a token's signature, expiry and (when clanID is non-empty and
// the license is clan-bound) its clan.
func Verify(token, clanID string, now time.Time) (*Claims, error) {
	rest, ok := strings.CutPrefix(strings.TrimSpace(token), prefix)
	if !ok {
		return nil, errors.New("not a meshmog Pro license (it should start with MMPRO1.)")
	}
	p, s, ok := strings.Cut(rest, ".")
	if !ok {
		return nil, errors.New("license is incomplete")
	}
	payload, err1 := base64.RawURLEncoding.DecodeString(p)
	sig, err2 := base64.RawURLEncoding.DecodeString(s)
	if err1 != nil || err2 != nil || !ed25519.Verify(PublicKey, payload, sig) {
		return nil, errors.New("license signature is not valid")
	}
	var c Claims
	if err := json.Unmarshal(payload, &c); err != nil {
		return nil, errors.New("license payload is damaged")
	}
	if c.Expires != 0 && now.Unix() > c.Expires {
		return nil, fmt.Errorf("license expired on %s", time.Unix(c.Expires, 0).Format("2006-01-02"))
	}
	if c.ClanID != "" && clanID != "" && c.ClanID != clanID {
		return nil, errors.New("license belongs to a different clan")
	}
	return &c, nil
}
