// Package clan holds the membership logic of a clan: a small group of
// machines that share one invite secret and pool their GPUs.
//
// Trust model. A clan is a group of friends, not an open swarm. Whoever holds
// the invite secret is a member. Peers authenticate each other's keys with
// mutual TLS (peer ids are derived from ed25519 keys), then prove membership
// with HMAC(secret, clan id | peer id). The proof is useless to anyone else
// because the peer id is bound to the TLS key. There is no revocation short
// of founding a new clan; a member can locally ban a peer id.
package clan

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
)

const (
	invitePrefix = "mmclan1."
	// FreeSeats is how many machines a clan can hold without a Pro license.
	FreeSeats = 4
	// ProSeats is the cap with a Pro license.
	ProSeats = 16
	// OnlineWindow is how recently a member must have answered to count as online.
	OnlineWindow = 12 * time.Second
)

// State is the persisted clan membership of this node (clan.json, mode 0600).
type State struct {
	ID         string   `json:"id"`
	Name       string   `json:"name"`
	Secret     []byte   `json:"secret"`
	Founder    string   `json:"founder"`
	JoinedUnix int64    `json:"joined_unix"`
	Seeds      []string `json:"seeds"` // "peerid@host:port" dial specs learned so far
	License    string   `json:"license,omitempty"`
	Banned     []string `json:"banned,omitempty"`
}

// Invite is what an invite code carries.
type Invite struct {
	Name   string   `json:"n"`
	Secret []byte   `json:"s"`
	Peer   string   `json:"p"` // inviter's peer id
	Addrs  []string `json:"a"` // inviter's host:port candidates
}

var nameRe = regexp.MustCompile(`^[\p{L}\p{N}][\p{L}\p{N} _.\-]{0,31}$`)

// ValidName reports whether s works as a clan name or member handle.
func ValidName(s string) bool { return nameRe.MatchString(s) }

// IDFromSecret derives the public clan id.
func IDFromSecret(secret []byte) string {
	h := sha256.Sum256(append([]byte("meshmog-clan-id|"), secret...))
	return hex.EncodeToString(h[:8])
}

// New founds a clan.
func New(name, founder string) (*State, error) {
	name = strings.TrimSpace(name)
	if !ValidName(name) {
		return nil, fmt.Errorf("clan name %q: use 1-32 letters, digits, spaces, dots, dashes or underscores", name)
	}
	secret := make([]byte, 32)
	if _, err := rand.Read(secret); err != nil {
		return nil, err
	}
	return &State{ID: IDFromSecret(secret), Name: name, Secret: secret, Founder: founder, JoinedUnix: time.Now().Unix()}, nil
}

// Join builds the state of a node accepting inv.
func Join(inv *Invite) *State {
	s := &State{ID: IDFromSecret(inv.Secret), Name: inv.Name, Secret: inv.Secret, Founder: "", JoinedUnix: time.Now().Unix()}
	for _, a := range inv.Addrs {
		s.Seeds = append(s.Seeds, inv.Peer+"@"+a)
	}
	return s
}

// InviteCode encodes an invite that lets another machine join through this node.
func (s *State) InviteCode(selfID string, addrs []string) string {
	b, _ := json.Marshal(Invite{Name: s.Name, Secret: s.Secret, Peer: selfID, Addrs: addrs})
	return invitePrefix + base64.RawURLEncoding.EncodeToString(b)
}

// ParseInvite decodes an invite code.
func ParseInvite(code string) (*Invite, error) {
	code = strings.TrimSpace(code)
	rest, ok := strings.CutPrefix(code, invitePrefix)
	if !ok {
		return nil, errors.New("not a meshmog invite code (it should start with mmclan1.)")
	}
	b, err := base64.RawURLEncoding.DecodeString(rest)
	if err != nil {
		return nil, errors.New("invite code is damaged (copy the whole thing)")
	}
	var inv Invite
	if err := json.Unmarshal(b, &inv); err != nil {
		return nil, errors.New("invite code is damaged (copy the whole thing)")
	}
	if len(inv.Secret) != 32 || !ValidName(inv.Name) || !strings.HasPrefix(inv.Peer, "mm1") || len(inv.Addrs) == 0 {
		return nil, errors.New("invite code is incomplete")
	}
	if len(inv.Addrs) > 8 {
		inv.Addrs = inv.Addrs[:8]
	}
	return &inv, nil
}

// Proof is this clan's membership proof for peerID.
func Proof(secret []byte, clanID, peerID string) []byte {
	m := hmac.New(sha256.New, secret)
	m.Write([]byte("meshmog-clan-v1|" + clanID + "|" + peerID))
	return m.Sum(nil)
}

// Verify checks a membership proof presented by the TLS-authenticated peerID.
func (s *State) Verify(clanID, peerID string, proof []byte) error {
	if s == nil {
		return errors.New("this node is not in a clan")
	}
	if peerID == "" {
		return errors.New("clan calls need mutual TLS")
	}
	if clanID != s.ID || !hmac.Equal(proof, Proof(s.Secret, s.ID, peerID)) {
		return errors.New("not a member of this clan")
	}
	if s.IsBanned(peerID) {
		return errors.New("banned from this clan on this node")
	}
	return nil
}

func (s *State) IsBanned(peerID string) bool {
	for _, b := range s.Banned {
		if b == peerID {
			return true
		}
	}
	return false
}

// Load reads clan.json from dir; (nil, nil) when the node is in no clan.
func Load(dir string) (*State, error) {
	b, err := os.ReadFile(filepath.Join(dir, "clan.json"))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var s State
	if err := json.Unmarshal(b, &s); err != nil {
		return nil, fmt.Errorf("clan.json: %w", err)
	}
	if len(s.Secret) != 32 || s.ID != IDFromSecret(s.Secret) {
		return nil, errors.New("clan.json: corrupt secret")
	}
	return &s, nil
}

// Save writes clan.json atomically.
func (s *State) Save(dir string) error {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	tmp := filepath.Join(dir, "clan.json.tmp")
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, filepath.Join(dir, "clan.json"))
}

// Remove deletes clan.json.
func Remove(dir string) error {
	err := os.Remove(filepath.Join(dir, "clan.json"))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}

// Entry is one roster row.
type Entry struct {
	Member   *mogv1.ClanMember
	Verified bool   // proved membership to us directly
	Addr     string // dial spec that last worked ("peerid@host:port")
	RTT      time.Duration
	LastSeen time.Time // last direct answer
	Failures int
}

// Online reports whether the member answered recently.
func (e *Entry) Online() bool { return e != nil && time.Since(e.LastSeen) < OnlineWindow }

// Roster is the live member table. The zero value is not usable; use NewRoster.
type Roster struct {
	self string
	mu   sync.RWMutex
	m    map[string]*Entry
}

func NewRoster(selfID string) *Roster { return &Roster{self: selfID, m: map[string]*Entry{}} }

// Direct records a member's own description, received on an authenticated
// call in either direction.
func (r *Roster) Direct(m *mogv1.ClanMember, addr string, rtt time.Duration) {
	if m.GetPeerId() == "" || m.GetPeerId() == r.self {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	e := r.m[m.PeerId]
	if e == nil {
		e = &Entry{}
		r.m[m.PeerId] = e
	}
	e.Member, e.Verified, e.LastSeen, e.Failures = m, true, time.Now(), 0
	if addr != "" && addr != e.Addr {
		e.Addr, e.RTT = addr, 0 // a different path: its latency starts fresh
	}
	if rtt > 0 {
		if e.RTT == 0 {
			e.RTT = rtt
		} else {
			e.RTT = (e.RTT*7 + rtt*3) / 10
		}
	}
}

// Hearsay merges a member description relayed by another member. It only
// fills gaps and refreshes stale rows; it never marks a peer verified.
func (r *Roster) Hearsay(m *mogv1.ClanMember) {
	if m.GetPeerId() == "" || m.GetPeerId() == r.self || !strings.HasPrefix(m.GetPeerId(), "mm1") {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	e := r.m[m.PeerId]
	if e == nil {
		if len(r.m) >= 4*ProSeats {
			return
		}
		r.m[m.PeerId] = &Entry{Member: m}
		return
	}
	if !e.Online() && m.GetUpdatedUnixMs() > e.Member.GetUpdatedUnixMs() {
		e.Member = m
	}
}

// Fail notes a failed sync with a member.
func (r *Roster) Fail(peerID string) {
	r.mu.Lock()
	if e := r.m[peerID]; e != nil {
		e.Failures++
	}
	r.mu.Unlock()
}

// Offline marks a member as gone until the next successful direct sync.
func (r *Roster) Offline(peerID string) {
	r.mu.Lock()
	if e := r.m[peerID]; e != nil {
		e.LastSeen = time.Time{}
	}
	r.mu.Unlock()
}

// Forget drops a member (for example one that has been unreachable for days).
func (r *Roster) Forget(peerID string) {
	r.mu.Lock()
	delete(r.m, peerID)
	r.mu.Unlock()
}

// Get returns a copy of one row.
func (r *Roster) Get(peerID string) (Entry, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	e := r.m[peerID]
	if e == nil {
		return Entry{}, false
	}
	return *e, true
}

// IsVerified reports whether peerID proved clan membership to this node.
func (r *Roster) IsVerified(peerID string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	e := r.m[peerID]
	return e != nil && e.Verified
}

// Entries returns copies of all rows, sorted by handle then peer id.
func (r *Roster) Entries() []Entry {
	r.mu.RLock()
	out := make([]Entry, 0, len(r.m))
	for _, e := range r.m {
		out = append(out, *e)
	}
	r.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool {
		a, b := out[i].Member, out[j].Member
		if a.GetHandle() != b.GetHandle() {
			return a.GetHandle() < b.GetHandle()
		}
		return a.GetPeerId() < b.GetPeerId()
	})
	return out
}

// Len counts rows (not including this node).
func (r *Roster) Len() int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return len(r.m)
}

// DialSpecs lists the "peerid@host:port" candidates for a member, the last
// working one first.
func DialSpecs(e Entry) []string {
	var out []string
	seen := map[string]bool{}
	add := func(s string) {
		if s != "" && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	add(e.Addr)
	for _, a := range e.Member.GetAddrs() {
		add(e.Member.GetPeerId() + "@" + a)
	}
	return out
}
