// Package transport implements the peer data plane (gRPC) and discovery.
package transport

import (
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"log/slog"
	"net"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/time/rate"
	"google.golang.org/grpc/peer"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/cache"
	"github.com/jcpsimmons/meshmog/internal/codec"
	"github.com/jcpsimmons/meshmog/internal/engine"
	"github.com/jcpsimmons/meshmog/internal/model"
	"github.com/jcpsimmons/meshmog/internal/verify"
)

const chunkSize = 64 << 10

// Server implements SwarmInferenceService over this node's local shards.
type Server struct {
	mogv1.UnimplementedSwarmInferenceServiceServer

	Dir        string
	M          *model.Manifest
	PeerID     string
	ListenAddr string
	Hosted     []model.Key
	Cache      *cache.TwoTier // warm set for remote exec + hinted prefetch
	Limiter    *rate.Limiter  // upload bytes/s; nil = unlimited
	UploadMbps float32
	KnownPeers func() []string
	OnCaller   func(addr string) // learn inbound peers
	Log        *slog.Logger
	// Tamper corrupts served weights and exec outputs. Test/demo only: used
	// to show verification blacklisting a bad peer.
	Tamper bool

	// ModelID overrides M.ModelID (GPU backend has no synthetic manifest).
	ModelID string
	// GPU backend hooks; nil on synthetic nodes.
	GPU          func() *mogv1.GpuInfo
	TunnelTarget func() string // loopback ggml-rpc-server address, "" if not ready
	Stage        func(context.Context, *mogv1.StageRequest) *mogv1.StageResponse
	TunnelStats  func(peerID string) *TunnelCounters // per calling peer
	TunnelAllow  func(peerID string) bool            // nil = any authenticated peer

	hostedMu sync.RWMutex
	hosted   map[model.Key]bool
	hintSem  chan struct{}
	inflight atomic.Int32
}

func (s *Server) Init() {
	s.hostedMu.Lock()
	s.hosted = make(map[model.Key]bool, len(s.Hosted))
	for _, k := range s.Hosted {
		s.hosted[k] = true
	}
	s.hostedMu.Unlock()
	s.hintSem = make(chan struct{}, 4)
	if s.Log == nil {
		s.Log = slog.Default()
	}
}

func (s *Server) modelID() string {
	if s.ModelID != "" {
		return s.ModelID
	}
	if s.M != nil {
		return s.M.ModelID
	}
	return ""
}

func coordKey(c *mogv1.ExpertCoordinate) model.Key {
	return model.Key{Layer: c.GetLayerId(), Expert: c.GetExpertId()}
}

func (s *Server) isHosted(k model.Key) bool {
	s.hostedMu.RLock()
	ok := s.hosted[k]
	s.hostedMu.RUnlock()
	return ok
}

func (s *Server) readShard(k model.Key) ([]byte, error) {
	if !s.isHosted(k) {
		return nil, fmt.Errorf("%s not hosted here", k)
	}
	b, err := model.ReadExpert(s.Dir, s.M, k)
	if err != nil {
		s.hostedMu.Lock()
		delete(s.hosted, k)
		s.hostedMu.Unlock()
		return nil, fmt.Errorf("%s unavailable: %w", k, err)
	}
	return b, nil
}

func (s *Server) loadWeights(ctx context.Context, k model.Key, prefetch bool) (*engine.ExpertWeights, error) {
	return s.Cache.GetOrLoad(ctx, k, prefetch, func(context.Context) (*engine.ExpertWeights, error) {
		b, err := model.ReadExpert(s.Dir, s.M, k)
		if err != nil {
			return nil, err
		}
		return engine.DecodeExpert(b, s.M.Hidden, s.M.FFN)
	})
}

func (s *Server) FetchExpertWeights(req *mogv1.WeightFetchRequest, stream mogv1.SwarmInferenceService_FetchExpertWeightsServer) error {
	if s.M == nil {
		return errNoShards
	}
	s.inflight.Add(1)
	defer s.inflight.Add(-1)
	if req.GetModelId() != s.M.ModelID && req.GetModelId() != s.modelID() {
		return fmt.Errorf("model %q not served (have %q)", req.GetModelId(), s.modelID())
	}
	ctx := stream.Context()
	for _, c := range req.GetExperts() {
		k := coordKey(c)
		b, err := s.readShard(k)
		if err != nil {
			return err
		}
		if s.Tamper {
			b = append([]byte(nil), b...)
			b[len(b)/2] ^= 0xff
		}
		sum := sha256.Sum256(b)
		total := uint64(len(b))
		for off := 0; off < len(b); off += chunkSize {
			end := min(off+chunkSize, len(b))
			if s.Limiter != nil {
				if err := s.Limiter.WaitN(ctx, end-off); err != nil {
					return err
				}
			}
			ch := &mogv1.WeightChunk{
				Expert:     &mogv1.ExpertCoordinate{LayerId: k.Layer, ExpertId: k.Expert, QuantFormat: s.M.QuantFormat},
				Offset:     uint64(off),
				TotalBytes: total,
				Payload:    b[off:end],
			}
			if end == len(b) {
				ch.Sha256Digest = sum[:]
			}
			if err := stream.Send(ch); err != nil {
				return err
			}
		}
	}
	return nil
}

func (s *Server) ExecuteExperts(stream mogv1.SwarmInferenceService_ExecuteExpertsServer) error {
	if s.M == nil {
		return errNoShards
	}
	ctx := stream.Context()
	for {
		req, err := stream.Recv()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		s.inflight.Add(1)
		resp := s.execOne(ctx, req)
		s.inflight.Add(-1)
		if err := stream.Send(resp); err != nil {
			return err
		}
	}
}

func (s *Server) execOne(ctx context.Context, req *mogv1.ExpertExecRequest) *mogv1.ExpertExecResponse {
	t0 := time.Now()
	resp := &mogv1.ExpertExecResponse{SessionId: req.GetSessionId(), StepId: req.GetStepId()}
	fail := func(err error) *mogv1.ExpertExecResponse { resp.Error = err.Error(); return resp }

	x, err := codec.DecodeTensor(req.GetHiddenState())
	if err != nil {
		return fail(err)
	}
	if len(x) != s.M.Hidden {
		return fail(fmt.Errorf("hidden state has %d values, want %d", len(x), s.M.Hidden))
	}
	if len(req.GetTargets()) == 0 || len(req.GetTargets()) > s.M.NumExperts {
		return fail(fmt.Errorf("invalid target count %d (want 1..%d)", len(req.GetTargets()), s.M.NumExperts))
	}
	if len(req.GetRouterWeights()) != len(req.GetTargets()) {
		return fail(fmt.Errorf("router_weights/targets length mismatch"))
	}
	experts := make([]*engine.ExpertWeights, 0, len(req.GetTargets()))
	for _, c := range req.GetTargets() {
		k := coordKey(c)
		if !s.isHosted(k) {
			return fail(fmt.Errorf("%s not hosted here", k))
		}
		w, err := s.loadWeights(ctx, k, false)
		if err != nil {
			return fail(err)
		}
		experts = append(experts, w)
	}
	out := engine.MixExperts(x, experts, req.GetRouterWeights())
	if s.Tamper {
		for i := range out {
			out[i] = -out[i]
		}
	}
	resp.AggregatedOutput = codec.EncodeTensor(out, []uint32{uint32(len(out))}, req.GetHiddenState().GetCodec())
	if req.GetRequestActivationProof() {
		resp.ToplocLshProof = verify.Proof(out)
	}
	resp.ComputeTimeUs = uint32(time.Since(t0).Microseconds())
	return resp
}

func (s *Server) HintPrefetch(ctx context.Context, h *mogv1.PrefetchHint) (*mogv1.PrefetchAck, error) {
	if s.M == nil {
		return &mogv1.PrefetchAck{}, nil
	}
	ack := &mogv1.PrefetchAck{}
	for _, c := range h.GetPredictedExperts() {
		k := coordKey(c)
		if !s.isHosted(k) {
			continue
		}
		ack.Accepted = append(ack.Accepted, c)
		select {
		case s.hintSem <- struct{}{}:
			go func() {
				defer func() { <-s.hintSem }()
				ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
				defer cancel()
				if _, err := s.loadWeights(ctx, k, true); err != nil {
					s.Log.Debug("hinted prefetch failed", "expert", k, "err", err)
				}
			}()
		default:
			// prefetch worker slots busy; skip best-effort hint
		}
	}
	return ack, nil
}

func observedCallerAddr(ctx context.Context, claimed string) string {
	_, port, err := net.SplitHostPort(claimed)
	if err != nil || port == "" {
		return ""
	}
	if p, ok := peer.FromContext(ctx); ok {
		if ta, ok := p.Addr.(*net.TCPAddr); ok && ta.IP != nil {
			return net.JoinHostPort(ta.IP.String(), port)
		}
	}
	return claimed
}

func (s *Server) NodeStatus(ctx context.Context, req *mogv1.StatusRequest) (*mogv1.StatusResponse, error) {
	if a := req.GetCallerAddr(); a != "" && s.OnCaller != nil {
		if safe := observedCallerAddr(ctx, a); safe != "" {
			s.OnCaller(safe)
		}
	}
	r := &mogv1.StatusResponse{
		PeerId: s.PeerID, QueueDepth: uint32(max(0, s.inflight.Load())),
		AvailableUploadMbps: s.UploadMbps, ModelId: s.modelID(), ListenAddr: s.ListenAddr,
	}
	if s.GPU != nil {
		r.Gpu = s.GPU()
	}
	if s.M != nil {
		for _, k := range s.Hosted {
			r.HostedExperts = append(r.HostedExperts, &mogv1.ExpertCoordinate{LayerId: k.Layer, ExpertId: k.Expert, QuantFormat: s.M.QuantFormat})
		}
	}
	if s.KnownPeers != nil {
		kp := s.KnownPeers()
		if len(kp) > 64 {
			kp = kp[:64]
		}
		r.KnownPeers = kp
	}
	return r, nil
}
