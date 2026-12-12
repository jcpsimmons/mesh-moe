package hub

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"strings"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protojson"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/catalog"
	"github.com/jcpsimmons/meshmog/internal/clan"
	"github.com/jcpsimmons/meshmog/internal/gpu"
	"github.com/jcpsimmons/meshmog/internal/hw"
	"github.com/jcpsimmons/meshmog/internal/library"
	"github.com/jcpsimmons/meshmog/internal/web"
)

var pj = protojson.MarshalOptions{EmitUnpopulated: true, UseProtoNames: true}

func (h *Hub) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/state", h.guard(h.getState))
	mux.HandleFunc("GET /api/events", h.guard(h.getEvents))
	mux.HandleFunc("GET /api/tierlist", h.guard(h.getTierList))
	mux.HandleFunc("GET /api/clan/invite", h.guard(h.getInvite))
	mux.HandleFunc("POST /api/clan/create", h.guard(h.postClanCreate))
	mux.HandleFunc("POST /api/clan/join", h.guard(h.postClanJoin))
	mux.HandleFunc("POST /api/clan/leave", h.guard(h.postClanLeave))
	mux.HandleFunc("POST /api/clan/ban", h.guard(h.postClanBan))
	mux.HandleFunc("POST /api/settings", h.guard(h.postSettings))
	mux.HandleFunc("POST /api/models/download", h.guard(h.postDownload))
	mux.HandleFunc("POST /api/models/cancel", h.guard(h.postCancel))
	mux.HandleFunc("POST /api/raid/start", h.guard(h.postRaidStart))
	mux.HandleFunc("POST /api/raid/stop", h.guard(h.postRaidStop))
	mux.HandleFunc("POST /api/raid/autotune", h.guard(h.postAutotune))
	mux.HandleFunc("POST /api/license", h.guard(h.postLicense))
	mux.HandleFunc("/v1/", h.guard(h.serveOpenAI))
	mux.Handle("/", h.guardHandler(http.FileServerFS(web.Static())))
	return mux
}

// guard blocks the two ways a web page could reach this loopback server:
// DNS rebinding (wrong Host) and cross-site requests (foreign Origin).
func (h *Hub) guard(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		host := r.Host
		if hh, _, err := net.SplitHostPort(host); err == nil {
			host = hh
		}
		if ip := net.ParseIP(host); !(strings.EqualFold(host, "localhost") || (ip != nil && ip.IsLoopback())) {
			http.Error(w, "meshmog only answers on localhost", http.StatusForbidden)
			return
		}
		if o := r.Header.Get("Origin"); o != "" && o != "http://"+r.Host {
			http.Error(w, "cross-origin requests are not allowed", http.StatusForbidden)
			return
		}
		next(w, r)
	}
}

func (h *Hub) guardHandler(next http.Handler) http.Handler {
	return h.guard(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-cache")
		next.ServeHTTP(w, r)
	})
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func fail(w http.ResponseWriter, code int, err error) {
	writeJSON(w, code, map[string]string{"error": err.Error()})
}

func readJSON(r *http.Request, v any) error {
	b, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
	if err != nil {
		return err
	}
	if len(b) == 0 {
		return nil
	}
	return json.Unmarshal(b, v)
}

// MemberView is one roster row for the app.
type MemberView struct {
	Member   json.RawMessage `json:"member"`
	Self     bool            `json:"self"`
	Online   bool            `json:"online"`
	Verified bool            `json:"verified"`
	RTTms    float64         `json:"rtt_ms"`
	Accel    string          `json:"accel"`
	API      string          `json:"api"`
	MemTotal uint64          `json:"mem_total"`
}

// State is everything the app renders.
type State struct {
	Version   string             `json:"version"`
	PeerID    string             `json:"peer_id"`
	Settings  Settings           `json:"settings"`
	Engine    string             `json:"engine"`
	LlamaBin  string             `json:"llama_bin"`
	ModelDir  string             `json:"model_dir"`
	Clan      *ClanView          `json:"clan"`
	Members   []MemberView       `json:"members"` // self first
	Pooled    uint64             `json:"pooled"`  // lendable memory online right now, self included
	Raid      json.RawMessage    `json:"raid"`    // the raid this node leads
	RaidPlan  []PlanShare        `json:"raid_plan"`
	Tune      []TuneResult       `json:"tune"`
	Remote    *RemoteRaid        `json:"remote_raid"` // a clanmate's raid this node can use
	Downloads []library.Download `json:"downloads"`
	Pro       *ProView           `json:"pro"`
	API       string             `json:"api"`
}

type ClanView struct {
	ID       string `json:"id"`
	Name     string `json:"name"`
	Seats    int    `json:"seats"`
	Founder  bool   `json:"founder"`
	Mismatch bool   `json:"engine_mismatch"`
}

type PlanShare struct {
	PeerID string `json:"peer_id"`
	Handle string `json:"handle"`
	Layers string `json:"layers"`
	Bytes  uint64 `json:"bytes"`
	TxBPS  uint64 `json:"tx_bytes"`
	RxBPS  uint64 `json:"rx_bytes"`
}

type RemoteRaid struct {
	PeerID string          `json:"peer_id"`
	Handle string          `json:"handle"`
	Raid   json.RawMessage `json:"raid"`
}

type ProView struct {
	Email   string `json:"email"`
	Expires int64  `json:"expires"`
	Seats   int    `json:"seats"`
}

func memberView(m *mogv1.ClanMember) MemberView {
	b, _ := pj.Marshal(m)
	name, api, total := hw.Primary(m.GetHw())
	return MemberView{Member: b, Accel: name, API: api, MemTotal: total}
}

// Snapshot assembles the app state.
func (h *Hub) Snapshot() *State {
	self := h.selfMember()
	h.mu.Lock()
	s := &State{Version: Version, PeerID: h.ID.ID, Settings: h.settings, Engine: h.engine, LlamaBin: h.cfg.LlamaBin,
		ModelDir: h.cfg.ModelDirs[0], API: "http://" + h.HTTPAddr + "/v1"}
	c := h.clan
	if c != nil {
		s.Clan = &ClanView{ID: c.ID, Name: c.Name, Founder: c.Founder == h.ID.ID}
	}
	h.mu.Unlock()
	if p := h.Pro(); p != nil {
		s.Pro = &ProView{Email: p.Email, Expires: p.Expires, Seats: p.Seats}
	}
	if s.Clan != nil {
		s.Clan.Seats = h.Seats()
	}
	mv := memberView(self)
	mv.Self, mv.Online, mv.Verified = true, true, true
	s.Members = append(s.Members, mv)
	s.Pooled = self.GetHw().GetBudgetBytes()
	for _, e := range h.roster.Entries() {
		v := memberView(e.Member)
		v.Online, v.Verified, v.RTTms = e.Online(), e.Verified, float64(e.RTT.Microseconds())/1000
		s.Members = append(s.Members, v)
		if e.Online() && e.Verified && e.Member.GetSharing() {
			s.Pooled += e.Member.GetHw().GetBudgetBytes()
		}
		if eng := e.Member.GetHw().GetEngine(); s.Clan != nil && e.Online() && eng != "" && self.GetHw().GetEngine() != "" && eng != self.GetHw().GetEngine() {
			s.Clan.Mismatch = true
		}
		if s.Remote == nil && e.Online() && e.Verified {
			if st := e.Member.GetRaid().GetState(); st == "ready" || st == "generating" {
				b, _ := pj.Marshal(e.Member.GetRaid())
				s.Remote = &RemoteRaid{PeerID: e.Member.GetPeerId(), Handle: e.Member.GetHandle(), Raid: b}
			}
		}
	}
	if r := h.currentRaid(); r != nil {
		s.Raid, _ = pj.Marshal(r.info())
		r.mu.Lock()
		s.Tune = r.tune
		if p := r.plan; p != nil {
			var local []int
			for l, o := range p.Owner {
				if o < 0 {
					local = append(local, l)
				}
			}
			s.RaidPlan = append(s.RaidPlan, PlanShare{PeerID: h.ID.ID, Handle: self.GetHandle(), Layers: rangesOrAll(local, p.NLayers), Bytes: p.LocalBytes})
			for _, rm := range p.Remotes {
				ps := PlanShare{PeerID: rm.PeerID, Handle: rm.Name, Layers: rangesOrAll(rm.Layers, p.NLayers), Bytes: rm.Bytes}
				if c := r.out[rm.PeerID]; c != nil {
					ps.TxBPS, ps.RxBPS = c.OutBytes.Load(), c.InBytes.Load()
				}
				s.RaidPlan = append(s.RaidPlan, ps)
			}
		}
		r.mu.Unlock()
	}
	s.Downloads = h.Lib.Downloads()
	return s
}

func rangesOrAll(ls []int, n int) string {
	if len(ls) == n {
		return "all " + fmt.Sprint(n)
	}
	return gpu.Ranges(ls)
}

func (h *Hub) getState(w http.ResponseWriter, _ *http.Request) { writeJSON(w, 200, h.Snapshot()) }

// getEvents streams the state once a second (server-sent events), sending
// only when it changed.
func (h *Hub) getEvents(w http.ResponseWriter, r *http.Request) {
	fl, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", 500)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	t := time.NewTicker(time.Second)
	defer t.Stop()
	last := ""
	for {
		b, _ := json.Marshal(h.Snapshot())
		// updated_unix_ms ticks on every snapshot; compare without it.
		if key := stripVolatile(string(b)); key != last {
			last = key
			fmt.Fprintf(w, "data: %s\n\n", b)
		} else {
			fmt.Fprint(w, ": keepalive\n\n")
		}
		fl.Flush()
		select {
		case <-r.Context().Done():
			return
		case <-h.ctx.Done():
			return
		case <-t.C:
		}
	}
}

func stripVolatile(s string) string {
	const k = `"updated_unix_ms":"`
	for {
		i := strings.Index(s, k)
		if i < 0 {
			return s
		}
		j := strings.IndexByte(s[i+len(k):], '"')
		if j < 0 {
			return s
		}
		s = s[:i] + s[i+len(k)+j+1:]
	}
}

// machines converts the roster for the recommender (self first).
func (h *Hub) machines() []catalog.Machine {
	conv := func(m *mogv1.ClanMember) catalog.Machine {
		name, api, _ := hw.Primary(m.GetHw())
		mc := catalog.Machine{PeerID: m.GetPeerId(), Handle: m.GetHandle(), Budget: m.GetHw().GetBudgetBytes(),
			MsPerB: catalog.MsPerB(name, api), Files: map[string]bool{}}
		for _, ref := range m.GetModels() {
			if ref.GetState() == "ready" {
				mc.Files[ref.GetFile()] = true
			}
		}
		return mc
	}
	self := conv(h.selfMember())
	self.Self, self.Enabled = true, true
	out := []catalog.Machine{self}
	for _, e := range h.roster.Entries() {
		mc := conv(e.Member)
		mc.RTTms = float64(e.RTT.Microseconds()) / 1000
		mc.Enabled = e.Verified && e.Online() && e.Member.GetSharing()
		out = append(out, mc)
	}
	return out
}

func (h *Hub) getTierList(w http.ResponseWriter, _ *http.Request) {
	h.mu.Lock()
	ctx := h.settings.CtxSize
	h.mu.Unlock()
	fits := h.Cat.Recommend(h.machines(), ctx)
	// Local files that are not in the catalog still deserve a row.
	type local struct {
		library.Model
		InCatalog bool `json:"in_catalog"`
	}
	var locals []local
	for _, m := range h.Lib.Models(10 * time.Second) {
		_, _, ok := h.Cat.FindFile(m.File)
		locals = append(locals, local{m, ok || m.CatalogID != ""})
	}
	writeJSON(w, 200, map[string]any{"fits": fits, "local": locals, "ctx": ctx, "generated": h.Cat.Generated})
}

func (h *Hub) getInvite(w http.ResponseWriter, _ *http.Request) {
	code, err := h.Invite()
	if err != nil {
		fail(w, 400, err)
		return
	}
	writeJSON(w, 200, map[string]any{"invite": code, "addrs": h.localAddrs()})
}

func (h *Hub) setHandle(handle string) error {
	handle = strings.TrimSpace(handle)
	if handle == "" {
		return nil
	}
	if !clan.ValidName(handle) {
		return errors.New("handle: use 1-32 letters, digits, spaces, dots, dashes or underscores")
	}
	h.mu.Lock()
	h.settings.Handle = handle
	h.saveSettingsLocked()
	h.mu.Unlock()
	return nil
}

func (h *Hub) postClanCreate(w http.ResponseWriter, r *http.Request) {
	var in struct{ Name, Handle string }
	if err := readJSON(r, &in); err != nil {
		fail(w, 400, err)
		return
	}
	if err := h.setHandle(in.Handle); err != nil {
		fail(w, 400, err)
		return
	}
	if err := h.CreateClan(in.Name); err != nil {
		fail(w, 400, err)
		return
	}
	writeJSON(w, 200, h.Snapshot())
}

func (h *Hub) postClanJoin(w http.ResponseWriter, r *http.Request) {
	var in struct{ Invite, Handle string }
	if err := readJSON(r, &in); err != nil {
		fail(w, 400, err)
		return
	}
	if err := h.setHandle(in.Handle); err != nil {
		fail(w, 400, err)
		return
	}
	if err := h.JoinClan(in.Invite); err != nil {
		fail(w, 400, err)
		return
	}
	writeJSON(w, 200, h.Snapshot())
}

func (h *Hub) postClanLeave(w http.ResponseWriter, _ *http.Request) {
	if err := h.LeaveClan(); err != nil {
		fail(w, 500, err)
		return
	}
	writeJSON(w, 200, h.Snapshot())
}

func (h *Hub) postClanBan(w http.ResponseWriter, r *http.Request) {
	var in struct {
		PeerID string `json:"peer_id"`
	}
	if err := readJSON(r, &in); err != nil || in.PeerID == "" {
		fail(w, 400, errors.New("peer_id is required"))
		return
	}
	if err := h.Ban(in.PeerID); err != nil {
		fail(w, 400, err)
		return
	}
	writeJSON(w, 200, h.Snapshot())
}

func (h *Hub) postSettings(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Handle       *string  `json:"handle"`
		Sharing      *bool    `json:"sharing"`
		BudgetGB     *float64 `json:"budget_gb"`
		AutoDownload *bool    `json:"auto_download"`
		CtxSize      *int     `json:"ctx_size"`
	}
	if err := readJSON(r, &in); err != nil {
		fail(w, 400, err)
		return
	}
	if in.Handle != nil {
		if err := h.setHandle(*in.Handle); err != nil {
			fail(w, 400, err)
			return
		}
	}
	h.mu.Lock()
	if in.Sharing != nil {
		h.settings.Sharing = *in.Sharing
	}
	if in.BudgetGB != nil && *in.BudgetGB >= 0 && *in.BudgetGB <= 4096 {
		h.settings.BudgetGB = *in.BudgetGB
	}
	if in.AutoDownload != nil {
		h.settings.AutoDownload = *in.AutoDownload
	}
	if in.CtxSize != nil && *in.CtxSize >= 2048 && *in.CtxSize <= 1<<20 {
		h.settings.CtxSize = *in.CtxSize
	}
	h.saveSettingsLocked()
	h.mu.Unlock()
	h.kickRPC()
	writeJSON(w, 200, h.Snapshot())
}

// postDownload fetches a catalog model here and asks the clanmates who would
// hold part of it to fetch their own copy.
func (h *Hub) postDownload(w http.ResponseWriter, r *http.Request) {
	var in struct {
		CatalogID string `json:"catalog_id"`
		Clan      *bool  `json:"clan"`
	}
	if err := readJSON(r, &in); err != nil {
		fail(w, 400, err)
		return
	}
	m, q, ok := h.Cat.Find(in.CatalogID)
	if !ok {
		fail(w, 404, fmt.Errorf("unknown catalog id %q", in.CatalogID))
		return
	}
	d, err := h.Lib.Start(library.Spec{CatalogID: in.CatalogID, Repo: m.Repo, File: q.File, Bytes: q.Bytes, SHA256: q.SHA256})
	if err != nil {
		code := 500
		if errors.Is(err, library.ErrNoSpace) {
			code = 507
		}
		fail(w, code, err)
		return
	}
	asked := map[string]string{}
	h.mu.Lock()
	c := h.clan
	ctx := h.settings.CtxSize
	h.mu.Unlock()
	if c != nil && (in.Clan == nil || *in.Clan) {
		for _, f := range h.Cat.Recommend(h.machines(), ctx) {
			if f.CatalogID != in.CatalogID {
				continue
			}
			for _, pid := range f.Missing {
				if pid != h.ID.ID {
					asked[pid] = h.askPrepare(c, pid, in.CatalogID)
				}
			}
		}
	}
	writeJSON(w, 200, map[string]any{"download": d, "clanmates": asked})
}

func (h *Hub) askPrepare(c *clan.State, pid, catalogID string) string {
	e, ok := h.roster.Get(pid)
	if !ok || !e.Online() {
		return "offline"
	}
	for _, spec := range clan.DialSpecs(e) {
		conn, err := h.Pool.Conn(spec)
		if err != nil {
			continue
		}
		ctx, cancel := context.WithTimeout(h.ctx, 8*time.Second)
		resp, err := mogv1.NewClanServiceClient(conn).PrepareModel(ctx, &mogv1.PrepareModelRequest{
			ClanId: c.ID, Proof: clan.Proof(c.Secret, c.ID, h.ID.ID), CatalogId: catalogID})
		cancel()
		if err != nil {
			continue
		}
		if resp.GetDetail() != "" {
			return resp.GetState() + ": " + resp.GetDetail()
		}
		return resp.GetState()
	}
	return "unreachable"
}

func (h *Hub) postCancel(w http.ResponseWriter, r *http.Request) {
	var in struct{ File string }
	if err := readJSON(r, &in); err != nil {
		fail(w, 400, err)
		return
	}
	h.Lib.Cancel(in.File)
	writeJSON(w, 200, map[string]bool{"ok": true})
}

func (h *Hub) postRaidStart(w http.ResponseWriter, r *http.Request) {
	var in RaidRequest
	if err := readJSON(r, &in); err != nil {
		fail(w, 400, err)
		return
	}
	if err := h.StartRaid(in); err != nil {
		fail(w, 400, err)
		return
	}
	writeJSON(w, 200, h.Snapshot())
}

func (h *Hub) postRaidStop(w http.ResponseWriter, _ *http.Request) {
	h.StopRaid()
	writeJSON(w, 200, h.Snapshot())
}

func (h *Hub) postAutotune(w http.ResponseWriter, r *http.Request) {
	res, err := h.Autotune(r.Context())
	if err != nil {
		code := 400
		if h.Pro() == nil {
			code = http.StatusPaymentRequired
		}
		writeJSON(w, code, map[string]any{"error": err.Error(), "results": res})
		return
	}
	writeJSON(w, 200, map[string]any{"results": res})
}

func (h *Hub) postLicense(w http.ResponseWriter, r *http.Request) {
	var in struct{ Token string }
	if err := readJSON(r, &in); err != nil {
		fail(w, 400, err)
		return
	}
	if _, err := h.SetLicense(in.Token); err != nil {
		fail(w, 400, err)
		return
	}
	writeJSON(w, 200, h.Snapshot())
}

var proxyPaths = map[string]bool{
	"/v1/chat/completions": true, "/v1/completions": true, "/v1/models": true, "/v1/embeddings": false,
}

func openAIError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]any{"error": map[string]any{"message": msg, "type": "meshmog_error", "code": code}})
}

// serveOpenAI answers OpenAI-compatible requests from whichever raid this
// node can reach: its own, or a clanmate's through the mTLS peer channel.
func (h *Hub) serveOpenAI(w http.ResponseWriter, r *http.Request) {
	if !proxyPaths[r.URL.Path] {
		openAIError(w, 404, "meshmog serves /v1/chat/completions, /v1/completions and /v1/models")
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, 32<<20))
	if err != nil {
		openAIError(w, 400, err.Error())
		return
	}
	if rd := h.currentRaid(); rd != nil {
		if _, ok := rd.ready(); ok {
			resp, err := rd.do(r.Context(), r.Method, r.URL.Path, body, h.ID.ID)
			if err != nil {
				openAIError(w, 502, err.Error())
				return
			}
			defer resp.Body.Close()
			w.Header().Set("Content-Type", resp.Header.Get("Content-Type"))
			w.WriteHeader(resp.StatusCode)
			stream(w, resp.Body)
			return
		}
	}
	if h.proxyToClan(w, r, body) {
		return
	}
	msg := "no model is loaded. Open http://" + h.HTTPAddr + " and start a raid."
	if rd := h.currentRaid(); rd != nil {
		i := rd.info()
		msg = "the raid is not ready yet (" + i.GetState() + ": " + i.GetDetail() + ")"
	}
	openAIError(w, 503, msg)
}

func stream(w http.ResponseWriter, body io.Reader) {
	fl, _ := w.(http.Flusher)
	buf := make([]byte, 32<<10)
	for {
		n, err := body.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				return
			}
			if fl != nil {
				fl.Flush()
			}
		}
		if err != nil {
			return
		}
	}
}

// proxyToClan forwards the request to a clanmate who leads a ready raid.
func (h *Hub) proxyToClan(w http.ResponseWriter, r *http.Request, body []byte) bool {
	h.mu.Lock()
	c := h.clan
	h.mu.Unlock()
	if c == nil {
		return false
	}
	entries := h.roster.Entries()
	sort.SliceStable(entries, func(i, j int) bool { return entries[i].RTT < entries[j].RTT })
	for _, e := range entries {
		st := e.Member.GetRaid().GetState()
		if !e.Verified || !e.Online() || (st != "ready" && st != "generating") {
			continue
		}
		for _, spec := range clan.DialSpecs(e) {
			conn, err := h.Pool.Conn(spec)
			if err != nil {
				continue
			}
			st, err := mogv1.NewClanServiceClient(conn).Proxy(r.Context(), &mogv1.ProxyRequest{
				ClanId: c.ID, Proof: clan.Proof(c.Secret, c.ID, h.ID.ID), Path: r.URL.Path, Method: r.Method, Body: body})
			if err != nil {
				continue
			}
			first, err := st.Recv()
			if err != nil {
				if status.Code(err) == codes.Unavailable {
					continue
				}
				openAIError(w, 502, e.Member.GetHandle()+": "+status.Convert(err).Message())
				return true
			}
			if ct := first.GetContentType(); ct != "" {
				w.Header().Set("Content-Type", ct)
			}
			w.Header().Set("X-Meshmog-Raid-Leader", e.Member.GetHandle())
			code := int(first.GetStatus())
			if code == 0 {
				code = 200
			}
			w.WriteHeader(code)
			fl, _ := w.(http.Flusher)
			for ch := first; ; {
				if len(ch.GetData()) > 0 {
					if _, err := w.Write(ch.GetData()); err != nil {
						return true
					}
					if fl != nil {
						fl.Flush()
					}
				}
				if ch, err = st.Recv(); err != nil {
					return true
				}
			}
		}
	}
	return false
}

// Proxy serves a clanmate's OpenAI-style request from the raid this node leads.
func (s *clanServer) Proxy(req *mogv1.ProxyRequest, st mogv1.ClanService_ProxyServer) error {
	h := s.h
	pid, err := s.authorize(st.Context(), req.GetClanId(), req.GetProof())
	if err != nil {
		return err
	}
	if !proxyPaths[req.GetPath()] || (req.GetMethod() != "POST" && req.GetMethod() != "GET") {
		return status.Error(codes.InvalidArgument, "unsupported path")
	}
	rd := h.currentRaid()
	if rd == nil {
		return status.Error(codes.Unavailable, "this machine leads no raid")
	}
	if _, ok := rd.ready(); !ok {
		return status.Error(codes.Unavailable, "the raid is not ready")
	}
	resp, err := rd.do(st.Context(), req.GetMethod(), req.GetPath(), req.GetBody(), pid)
	if err != nil {
		return status.Error(codes.Unavailable, err.Error())
	}
	defer resp.Body.Close()
	if err := st.Send(&mogv1.ProxyChunk{Status: int32(resp.StatusCode), ContentType: resp.Header.Get("Content-Type")}); err != nil {
		return err
	}
	buf := make([]byte, 32<<10)
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if err := st.Send(&mogv1.ProxyChunk{Data: append([]byte(nil), buf[:n]...)}); err != nil {
				return err
			}
		}
		if rerr != nil {
			return nil
		}
	}
}
