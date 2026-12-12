// meshmog-license issues Pro license tokens. Vendor-side tool: it needs the
// ed25519 signing key, which never ships in this repository.
//
//	meshmog-license keygen  -key signing.key           # prints the public key to embed
//	meshmog-license issue   -key signing.key -email a@b.c -days 31 [-clan <id>] [-seats 16]
//	meshmog-license inspect <token>
package main

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/jcpsimmons/meshmog/internal/license"
)

func die(format string, a ...any) {
	fmt.Fprintf(os.Stderr, format+"\n", a...)
	os.Exit(1)
}

func loadKey(path string) ed25519.PrivateKey {
	b, err := os.ReadFile(path)
	if err != nil {
		die("read key: %v", err)
	}
	seed, err := base64.RawURLEncoding.DecodeString(string(trim(b)))
	if err != nil || len(seed) != ed25519.SeedSize {
		die("%s is not a meshmog signing key", path)
	}
	return ed25519.NewKeyFromSeed(seed)
}

func trim(b []byte) []byte {
	for len(b) > 0 && (b[len(b)-1] == '\n' || b[len(b)-1] == '\r' || b[len(b)-1] == ' ') {
		b = b[:len(b)-1]
	}
	return b
}

func main() {
	if len(os.Args) < 2 {
		die("usage: meshmog-license keygen|issue|inspect")
	}
	fs := flag.NewFlagSet(os.Args[1], flag.ExitOnError)
	key := fs.String("key", "signing.key", "signing key file")
	email := fs.String("email", "", "licensee email")
	clanID := fs.String("clan", "", "bind to one clan id (optional)")
	seats := fs.Int("seats", 16, "machines per clan")
	days := fs.Int("days", 31, "validity in days")
	_ = fs.Parse(os.Args[2:])
	switch os.Args[1] {
	case "keygen":
		if _, err := os.Stat(*key); err == nil {
			die("%s already exists; refusing to overwrite a signing key", *key)
		}
		pub, priv, err := ed25519.GenerateKey(rand.Reader)
		if err != nil {
			die("%v", err)
		}
		if err := os.WriteFile(*key, []byte(base64.RawURLEncoding.EncodeToString(priv.Seed())+"\n"), 0o600); err != nil {
			die("%v", err)
		}
		fmt.Println(base64.RawURLEncoding.EncodeToString(pub))
	case "issue":
		if *email == "" {
			die("-email is required")
		}
		now := time.Now()
		fmt.Println(license.Issue(loadKey(*key), license.Claims{Email: *email, Plan: "clan-pro", ClanID: *clanID, Seats: *seats,
			Issued: now.Unix(), Expires: now.Add(time.Duration(*days) * 24 * time.Hour).Unix()}))
	case "inspect":
		if fs.NArg() != 1 {
			die("usage: meshmog-license inspect <token>")
		}
		c, err := license.Verify(fs.Arg(0), "", time.Now())
		if err != nil {
			die("%v", err)
		}
		b, _ := json.MarshalIndent(c, "", "  ")
		fmt.Println(string(b))
	default:
		die("unknown command %q", os.Args[1])
	}
}
