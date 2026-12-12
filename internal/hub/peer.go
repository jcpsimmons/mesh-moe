package hub

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"sync"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/clan"
	"github.com/jcpsimmons/meshmog/internal/library"
	"github.com/jcpsimmons/meshmog/internal/license"
	"github.com/jcpsimmons/meshmog/internal/transport"
)

// clanServer answers clanmates over the mTLS peer channel.
type clanServer struct {
	mogv1.UnimplementedClanServiceServer
	h *Hub
}

// authorize checks the caller's TLS-bound peer id against the clan proof.
func (s *clanServer) authorize(ctx context.Context, clanID string, proof []byte) (string, error) {
	pid := transport.CallerID(ctx)
	s.h.mu.Lock()
	c := s.h.clan
	s.h.mu.Unlock()
	if err := c.Verify(clanID, pid, proof); err != nil {
		return "", status.Error(codes.PermissionDenied, err.Error())
	}
	return pid, nil
}

func (s *clanServer) Sync(ctx context.Context, req *mogv1.ClanSyncRequest) (*mogv1.ClanSyncResponse, error) {
	h := s.h
	pid, err := s.authorize(ctx, req.GetClanId(), req.GetProof())
	if err != nil {
		return nil, err
	}
	if !h.roster.IsVerified(pid) && h.verifiedCount()+2 > h.Seats() {
		return nil, status.Errorf(codes.ResourceExhausted, "clan is full (%d machines); a Pro license raises the cap to %d", h.Seats(), clan.ProSeats)
	}
	me := req.GetSelf()
	if me == nil {
		return nil, status.Error(codes.InvalidArgument, "missing self description")
	}
	me.PeerId = pid // never trust the payload over the TLS identity
	h.roster.Direct(sanitize(me), "", 0)
	for _, k := range req.GetKnown() {
		h.roster.Hearsay(sanitize(k))
	}
	h.adoptLicense(req.GetLicense())
	return h.syncReply(), nil
}

func (h *Hub) syncReply() *mogv1.ClanSyncResponse {
	h.mu.Lock()
	c, lic := h.clan, ""
	if c != nil {
		lic = c.License
	}
	h.mu.Unlock()
	r := &mogv1.ClanSyncResponse{Self: h.selfMember(), Known: h.knownMembers()}
	if c != nil {
		r.Proof, r.License = clan.Proof(c.Secret, c.ID, h.ID.ID), lic
	}
	return r
}

// sanitize bounds what a peer can stuff into a roster row.
func sanitize(m *mogv1.ClanMember) *mogv1.ClanMember {
	if !clan.ValidName(m.GetHandle()) {
		m.Handle = "anon"
	}
	if len(m.Addrs) > 8 {
		m.Addrs = m.Addrs[:8]
	}
	if len(m.Models) > 64 {
		m.Models = m.Models[:64]
	}
	if len(m.Usage) > 64 {
		m.Usage = m.Usage[:64]
	}
	if len(m.Lent) > 64 {
		m.Lent = m.Lent[:64]
	}
	return m
}

func (h *Hub) verifiedCount() int {
	n := 0
	for _, e := range h.roster.Entries() {
		if e.Verified {
			n++
		}
	}
	return n
}

// knownMembers is the roster as gossip: verified members only.
func (h *Hub) knownMembers() []*mogv1.ClanMember {
	var out []*mogv1.ClanMember
	for _, e := range h.roster.Entries() {
		if e.Verified {
			out = append(out, e.Member)
		}
	}
	return out
}

// adoptLicense takes a gossiped Pro license when it is valid and outlives ours.
func (h *Hub) adoptLicense(tok string) {
	if tok == "" {
		return
	}
	h.mu.Lock()
	c := h.clan
	if c == nil || c.License == tok {
		h.mu.Unlock()
		return
	}
	nc, err := license.Verify(tok, c.ID, time.Now())
	if err != nil || (h.pro != nil && h.pro.Expires >= nc.Expires) {
		h.mu.Unlock()
		return
	}
	c.License, h.pro = tok, nc
	err = c.Save(h.cfg.DataDir)
	h.mu.Unlock()
	if err != nil {
		h.log.Warn("save clan", "err", err)
	}
	h.log.Info("clan Pro license received from a clanmate", "expires", time.Unix(nc.Expires, 0).Format("2006-01-02"))
}

func (s *clanServer) PrepareModel(ctx context.Context, req *mogv1.PrepareModelRequest) (*mogv1.PrepareModelResponse, error) {
	h := s.h
	if _, err := s.authorize(ctx, req.GetClanId(), req.GetProof()); err != nil {
		return nil, err
	}
	m, q, ok := h.Cat.Find(req.GetCatalogId())
	if !ok {
		return &mogv1.PrepareModelResponse{State: "declined", Detail: "unknown catalog id (this machine may run an older meshmog)"}, nil
	}
	if _, have := h.Lib.ByCatalogID(req.GetCatalogId(), q.File); have {
		return &mogv1.PrepareModelResponse{State: "ready"}, nil
	}
	h.mu.Lock()
	auto := h.settings.AutoDownload
	h.mu.Unlock()
	if !auto {
		return &mogv1.PrepareModelResponse{State: "declined", Detail: "automatic downloads are off on this machine"}, nil
	}
	d, err := h.Lib.Start(library.Spec{CatalogID: req.GetCatalogId(), Repo: m.Repo, File: q.File, Bytes: q.Bytes, SHA256: q.SHA256})
	if err != nil {
		return &mogv1.PrepareModelResponse{State: "declined", Detail: err.Error()}, nil
	}
	return &mogv1.PrepareModelResponse{State: d.State}, nil
}

// syncLoop gossips with every known clanmate on an interval.
func (h *Hub) syncLoop() {
	t := time.NewTicker(h.cfg.SyncEvery)
	defer t.Stop()
	for {
		h.syncOnce()
		select {
		case <-h.ctx.Done():
			return
		case <-t.C:
		}
	}
}

func (h *Hub) syncOnce() {
	h.mu.Lock()
	c := h.clan
	h.mu.Unlock()
	if c == nil {
		return
	}
	// Dial targets: every roster row, plus seeds we have not met yet.
	targets := map[string][]string{}
	for _, e := range h.roster.Entries() {
		if c.IsBanned(e.Member.GetPeerId()) {
			continue
		}
		if e.Failures > 200 && !e.Verified {
			h.roster.Forget(e.Member.GetPeerId())
			continue
		}
		targets[e.Member.GetPeerId()] = clan.DialSpecs(e)
	}
	for _, s := range c.Seeds {
		pid, _ := transport.SplitPeerAddr(s)
		if pid == "" || pid == h.ID.ID || c.IsBanned(pid) {
			continue
		}
		have := false
		for _, x := range targets[pid] {
			have = have || x == s
		}
		if !have {
			targets[pid] = append(targets[pid], s)
		}
	}
	if len(targets) == 0 {
		return
	}
	h.mu.Lock()
	lic := c.License
	h.mu.Unlock()
	req := &mogv1.ClanSyncRequest{ClanId: c.ID, Proof: clan.Proof(c.Secret, c.ID, h.ID.ID),
		Self: h.selfMember(), Known: h.knownMembers(), License: lic}
	var wg sync.WaitGroup
	for pid, specs := range targets {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := h.syncPeer(c, pid, specs, req); err != nil {
				h.roster.Fail(pid)
				h.log.Debug("clan sync failed", "peer", pid, "err", err)
			}
		}()
	}
	wg.Wait()
	h.rememberSeeds(c)
}

// bestPath orders a member's addresses fastest first. A machine is often
// reachable several ways (LAN, tailnet, relay) and a raid pays the link's
// round trip on every token, so the choice is worth measuring: three pings
// per address, best of three, repeated every 30 seconds.
func (h *Hub) bestPath(pid string, specs []string) []string {
	if len(specs) < 2 {
		return specs
	}
	h.mu.Lock()
	p := h.paths[pid]
	fresh := p != nil && time.Since(p.at) < 30*time.Second && len(p.order) == len(specs)
	h.mu.Unlock()
	if fresh {
		return p.order
	}
	type res struct {
		spec string
		rtt  time.Duration
	}
	out := make([]res, len(specs))
	var wg sync.WaitGroup
	for i, spec := range specs {
		out[i] = res{spec, time.Hour}
		wg.Add(1)
		go func() {
			defer wg.Done()
			for k := 0; k < 3; k++ {
				ctx, cancel := context.WithTimeout(h.ctx, 2*time.Second)
				_, rtt, err := h.Pool.Status(ctx, spec, "")
				cancel()
				if err != nil {
					if k == 0 {
						h.Pool.Drop(spec)
					}
					return
				}
				if k > 0 && rtt < out[i].rtt { // the first ping pays for the TLS handshake
					out[i].rtt = rtt
				}
			}
		}()
	}
	wg.Wait()
	sort.SliceStable(out, func(i, j int) bool { return out[i].rtt < out[j].rtt })
	order := make([]string, len(out))
	for i, r := range out {
		order[i] = r.spec
	}
	h.mu.Lock()
	h.paths[pid] = &pathChoice{order: order, at: time.Now()}
	h.mu.Unlock()
	return order
}

func (h *Hub) syncPeer(c *clan.State, pid string, specs []string, req *mogv1.ClanSyncRequest) error {
	specs = h.bestPath(pid, specs)
	var last error
	for _, spec := range specs {
		conn, err := h.Pool.Conn(spec)
		if err != nil {
			last = err
			continue
		}
		ctx, cancel := context.WithTimeout(h.ctx, 4*time.Second)
		t0 := time.Now()
		resp, err := mogv1.NewClanServiceClient(conn).Sync(ctx, req)
		rtt := time.Since(t0)
		cancel()
		if err != nil {
			last = err
			if status.Code(err) == codes.PermissionDenied || status.Code(err) == codes.ResourceExhausted {
				return err // an answer, just not the one we wanted: other addresses will say the same
			}
			h.Pool.Drop(spec)
			continue
		}
		// The dial spec pins pid, so the TLS layer already proved who answered.
		if c.Verify(c.ID, pid, resp.GetProof()) != nil || resp.GetSelf() == nil {
			return errors.New("peer failed the clan proof")
		}
		resp.Self.PeerId = pid
		h.roster.Direct(sanitize(resp.Self), spec, rtt)
		for _, k := range resp.GetKnown() {
			h.roster.Hearsay(sanitize(k))
		}
		h.adoptLicense(resp.GetLicense())
		return nil
	}
	if last == nil {
		last = errors.New("no address to dial")
	}
	return last
}

// rememberSeeds persists the working addresses of verified members so the
// node finds its clan again after a restart.
func (h *Hub) rememberSeeds(c *clan.State) {
	var seeds []string
	for _, e := range h.roster.Entries() {
		if e.Verified && e.Addr != "" {
			seeds = append(seeds, e.Addr)
		}
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.clan != c {
		return
	}
	merged := append([]string(nil), seeds...)
	seen := map[string]bool{}
	for _, s := range seeds {
		seen[s] = true
	}
	for _, s := range c.Seeds {
		if !seen[s] && len(merged) < 4*clan.ProSeats {
			merged = append(merged, s)
			seen[s] = true
		}
	}
	sort.Strings(merged)
	old := append([]string(nil), c.Seeds...)
	sort.Strings(old)
	if fmt.Sprint(old) == fmt.Sprint(merged) {
		return
	}
	c.Seeds = merged
	if err := c.Save(h.cfg.DataDir); err != nil {
		h.log.Warn("save clan", "err", err)
	}
}

// CreateClan founds a clan with this node as its first member.
func (h *Hub) CreateClan(name string) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.clan != nil {
		return fmt.Errorf("already in clan %q; leave it first", h.clan.Name)
	}
	c, err := clan.New(name, h.ID.ID)
	if err != nil {
		return err
	}
	if err := c.Save(h.cfg.DataDir); err != nil {
		return err
	}
	h.clan = c
	h.kickRPC()
	return nil
}

// JoinClan accepts an invite and syncs with the inviter right away, so a bad
// or unreachable invite fails loudly instead of leaving a clan of one.
func (h *Hub) JoinClan(code string) error {
	inv, err := clan.ParseInvite(code)
	if err != nil {
		return err
	}
	if inv.Peer == h.ID.ID {
		return errors.New("that is this machine's own invite; send it to a friend")
	}
	h.mu.Lock()
	if h.clan != nil {
		name := h.clan.Name
		h.mu.Unlock()
		return fmt.Errorf("already in clan %q; leave it first", name)
	}
	h.mu.Unlock()
	c := clan.Join(inv)
	req := &mogv1.ClanSyncRequest{ClanId: c.ID, Proof: clan.Proof(c.Secret, c.ID, h.ID.ID), Self: h.selfMember()}
	if err := h.syncPeer(c, inv.Peer, c.Seeds, req); err != nil {
		switch status.Code(err) {
		case codes.PermissionDenied:
			return errors.New("the inviter rejected this invite (it may be from a clan they have left)")
		case codes.ResourceExhausted:
			return errors.New(status.Convert(err).Message())
		}
		return fmt.Errorf("could not reach the inviter at %v: check that their meshmog is running and that you share a network (same LAN or the same tailnet): %v", inv.Addrs, status.Convert(err).Message())
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.clan != nil {
		return errors.New("joined another clan in the meantime")
	}
	if err := c.Save(h.cfg.DataDir); err != nil {
		return err
	}
	h.clan = c
	h.kickRPC()
	return nil
}

// LeaveClan forgets the clan and stops lending.
func (h *Hub) LeaveClan() error {
	h.mu.Lock()
	r := h.raid
	h.raid = nil
	h.mu.Unlock()
	if r != nil {
		r.stop()
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.clan == nil {
		return nil
	}
	if err := clan.Remove(h.cfg.DataDir); err != nil {
		return err
	}
	h.clan, h.pro = nil, nil
	h.roster = clan.NewRoster(h.ID.ID)
	h.kickRPC()
	return nil
}

// Invite returns an invite code that joins through this node.
func (h *Hub) Invite() (string, error) {
	h.mu.Lock()
	c := h.clan
	h.mu.Unlock()
	if c == nil {
		return "", errors.New("create a clan first")
	}
	addrs := h.localAddrs()
	if len(addrs) == 0 {
		return "", errors.New("this machine has no LAN or tailnet address a friend could dial")
	}
	return c.InviteCode(h.ID.ID, addrs), nil
}

// Ban blocks a peer id on this node and drops it from the roster.
func (h *Hub) Ban(pid string) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.clan == nil {
		return errors.New("not in a clan")
	}
	if !h.clan.IsBanned(pid) {
		h.clan.Banned = append(h.clan.Banned, pid)
	}
	h.roster.Forget(pid)
	return h.clan.Save(h.cfg.DataDir)
}

// SetLicense installs a Pro license for the clan; it spreads by gossip.
func (h *Hub) SetLicense(tok string) (*license.Claims, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.clan == nil {
		return nil, errors.New("create or join a clan first: a Pro license covers a whole clan")
	}
	c, err := license.Verify(tok, h.clan.ID, time.Now())
	if err != nil {
		return nil, err
	}
	h.clan.License, h.pro = tok, c
	return c, h.clan.Save(h.cfg.DataDir)
}
