// Package identity manages a node's ed25519 key, its peer ID, and the
// self-signed certificate used for mutual TLS between peers.
//
// Trust model: certificates are not CA-signed. Mutual TLS authenticates the
// *key* on each end and binds the connection to a peer ID derived from it;
// whether to trust that peer is the reputation system's job (scheduler).
package identity

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base32"
	"encoding/pem"
	"errors"
	"fmt"
	"math/big"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type Identity struct {
	Priv ed25519.PrivateKey
	Pub  ed25519.PublicKey
	ID   string
	Cert tls.Certificate
}

// PeerID derives a stable printable id from a public key.
func PeerID(pub ed25519.PublicKey) string {
	h := sha256.Sum256(pub)
	return "mm1" + strings.ToLower(base32.StdEncoding.WithPadding(base32.NoPadding).EncodeToString(h[:20]))
}

func KeyPath(dir string) string { return filepath.Join(dir, "identity.key") }

// LoadOrCreate reads dir/identity.key, generating it on first use.
func LoadOrCreate(dir string) (*Identity, bool, error) {
	path := KeyPath(dir)
	b, err := os.ReadFile(path)
	created := false
	var priv ed25519.PrivateKey
	switch {
	case err == nil:
		blk, _ := pem.Decode(b)
		if blk == nil {
			return nil, false, errors.New("identity.key: not PEM")
		}
		k, err := x509.ParsePKCS8PrivateKey(blk.Bytes)
		if err != nil {
			return nil, false, err
		}
		var ok bool
		if priv, ok = k.(ed25519.PrivateKey); !ok {
			return nil, false, errors.New("identity.key: not ed25519")
		}
	case errors.Is(err, os.ErrNotExist):
		_, priv, err = ed25519.GenerateKey(rand.Reader)
		if err != nil {
			return nil, false, err
		}
		der, err := x509.MarshalPKCS8PrivateKey(priv)
		if err != nil {
			return nil, false, err
		}
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return nil, false, err
		}
		if err := os.WriteFile(path, pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der}), 0o600); err != nil {
			return nil, false, err
		}
		created = true
	default:
		return nil, false, err
	}
	id := &Identity{Priv: priv, Pub: priv.Public().(ed25519.PublicKey)}
	id.ID = PeerID(id.Pub)
	cert, err := selfSigned(id)
	if err != nil {
		return nil, false, err
	}
	id.Cert = cert
	return id, created, nil
}

func selfSigned(id *Identity) (tls.Certificate, error) {
	tpl := &x509.Certificate{
		SerialNumber: big.NewInt(time.Now().UnixNano()),
		Subject:      pkix.Name{CommonName: id.ID},
		DNSNames:     []string{id.ID},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(365 * 24 * time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tpl, tpl, id.Pub, id.Priv)
	if err != nil {
		return tls.Certificate{}, err
	}
	return tls.Certificate{Certificate: [][]byte{der}, PrivateKey: id.Priv}, nil
}

// verifyPeer checks the presented cert is self-consistent and returns its peer id.
func verifyPeer(raw [][]byte) (string, error) {
	if len(raw) == 0 {
		return "", errors.New("peer presented no certificate")
	}
	c, err := x509.ParseCertificate(raw[0])
	if err != nil {
		return "", err
	}
	pub, ok := c.PublicKey.(ed25519.PublicKey)
	if !ok {
		return "", errors.New("peer key is not ed25519")
	}
	if err := c.CheckSignature(c.SignatureAlgorithm, c.RawTBSCertificate, c.Signature); err != nil {
		return "", fmt.Errorf("peer cert signature: %w", err)
	}
	pid := PeerID(pub)
	if c.Subject.CommonName != pid {
		return "", fmt.Errorf("peer cert CN %q does not match key-derived id %s", c.Subject.CommonName, pid)
	}
	return pid, nil
}

func (id *Identity) baseFor(expectedPeerID string) *tls.Config {
	return &tls.Config{
		MinVersion:   tls.VersionTLS13,
		Certificates: []tls.Certificate{id.Cert},
		NextProtos:   []string{"h2"},
		VerifyPeerCertificate: func(raw [][]byte, _ [][]*x509.Certificate) error {
			pid, err := verifyPeer(raw)
			if err != nil {
				return err
			}
			if expectedPeerID != "" && pid != expectedPeerID {
				return fmt.Errorf("peer id mismatch: got %s, want %s", pid, expectedPeerID)
			}
			return nil
		},
	}
}

// ServerTLS requires and key-verifies a client certificate (mutual TLS).
func (id *Identity) ServerTLS() *tls.Config {
	c := id.baseFor("")
	c.ClientAuth = tls.RequireAnyClientCert
	return c
}

// ClientTLS presents our cert and key-verifies the server's.
func (id *Identity) ClientTLS() *tls.Config {
	return id.ClientTLSFor("")
}

// ClientTLSFor presents our cert and pins the server's key-derived peer ID
// when expectedPeerID is non-empty.
func (id *Identity) ClientTLSFor(expectedPeerID string) *tls.Config {
	c := id.baseFor(expectedPeerID)
	c.InsecureSkipVerify = true // replaced by VerifyPeerCertificate (key-bound ids, no CA)
	return c
}

// PeerIDFromState returns the peer id bound to a TLS connection.
func PeerIDFromState(cs tls.ConnectionState) string {
	if len(cs.PeerCertificates) == 0 {
		return ""
	}
	if pub, ok := cs.PeerCertificates[0].PublicKey.(ed25519.PublicKey); ok {
		return PeerID(pub)
	}
	return ""
}
