// Package transport implements the peer data plane (gRPC) and discovery.
package transport

import (
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"log/slog"
	"os"
	"sync/atomic"
	"time"

	"golang.org/x/time/rate"

	moev1 "github.com/jcpsimmons/mesh-moe/gen/mesh_moe/v1"
	"github.com/jcpsimmons/mesh-moe/internal/cache"
	"github.com/jcpsimmons/mesh-moe/internal/codec"
	"github.com/jcpsimmons/mesh-moe/internal/engine"
	"github.com/jcpsimmons/mesh-moe/internal/model"
	"github.com/jcpsimmons/mesh-moe/internal/verify"
)

const chunkSize = 64 << 10

// Server implements SwarmInferenceService over this node's local shards.
type Server struct {
	moev1.UnimplementedSwarmInferenceServiceServer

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
	GPU          func() *moev1.GpuInfo
	TunnelTarget func() string // loopback ggml-rpc-server address, "" if not ready
	Stage        func(context.Context, *moev1.StageRequest) *moev1.StageResponse
	TunnelStats  func(peerID string) *TunnelCounters // per calling peer
	TunnelAllow  func(peerID string) bool            // nil = any authenticated peer

	hosted   map[model.Key]bool
	inflight atomic.Int32
}

func (s *Server) Init() {
	s.hosted = make(map[model.Key]bool, len(s.Hosted))
	for _, k := range s.Hosted {
		s.hosted[k] = true
	}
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

func coordKey(c *moev1.ExpertCoordinate) model.Key {
	return model.Key{Layer: c.GetLayerId(), Expert: c.GetExpertId()}
}

func (s *Server) readShard(k model.Key) ([]byte, error) {
	if !s.hosted[k] {
		return nil, fmt.Errorf("%s not hosted here", k)
	}
	return os.ReadFile(model.ExpertPath(s.Dir, k))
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

func (s *Server) FetchExpertWeights(req *moev1.WeightFetchRequest, stream moev1.SwarmInferenceService_FetchExpertWeightsServer) error {
	if s.M == nil {
		return errNoShards
	}
	s.inflight.Add(1)
	defer s.inflight.Add(-1)
	if req.GetModelId() != s.M.ModelID {
		return fmt.Errorf("model %q not served (have %q)", req.GetModelId(), s.M.ModelID)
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
			ch := &moev1.WeightChunk{
				Expert:     &moev1.ExpertCoordinate{LayerId: k.Layer, ExpertId: k.Expert, QuantFormat: s.M.QuantFormat},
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

func (s *Server) ExecuteExperts(stream moev1.SwarmInferenceService_ExecuteExpertsServer) error {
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

func (s *Server) execOne(ctx context.Context, req *moev1.ExpertExecRequest) *moev1.ExpertExecResponse {
	t0 := time.Now()
	resp := &moev1.ExpertExecResponse{SessionId: req.GetSessionId(), StepId: req.GetStepId()}
	fail := func(err error) *moev1.ExpertExecResponse { resp.Error = err.Error(); return resp }

	x, err := codec.DecodeTensor(req.GetHiddenState())
	if err != nil {
		return fail(err)
	}
	if len(x) != s.M.Hidden {
		return fail(fmt.Errorf("hidden state has %d values, want %d", len(x), s.M.Hidden))
	}
	if len(req.GetRouterWeights()) != len(req.GetTargets()) {
		return fail(fmt.Errorf("router_weights/targets length mismatch"))
	}
	experts := make([]*engine.ExpertWeights, 0, len(req.GetTargets()))
	for _, c := range req.GetTargets() {
		k := coordKey(c)
		if !s.hosted[k] {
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

func (s *Server) HintPrefetch(ctx context.Context, h *moev1.PrefetchHint) (*moev1.PrefetchAck, error) {
	if s.M == nil {
		return &moev1.PrefetchAck{}, nil
	}
	ack := &moev1.PrefetchAck{}
	for _, c := range h.GetPredictedExperts() {
		k := coordKey(c)
		if !s.hosted[k] {
			continue
		}
		ack.Accepted = append(ack.Accepted, c)
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			if _, err := s.loadWeights(ctx, k, true); err != nil {
				s.Log.Debug("hinted prefetch failed", "expert", k, "err", err)
			}
		}()
	}
	return ack, nil
}

func (s *Server) NodeStatus(ctx context.Context, req *moev1.StatusRequest) (*moev1.StatusResponse, error) {
	if a := req.GetCallerAddr(); a != "" && s.OnCaller != nil {
		s.OnCaller(a)
	}
	r := &moev1.StatusResponse{
		PeerId: s.PeerID, QueueDepth: uint32(max(0, s.inflight.Load())),
		AvailableUploadMbps: s.UploadMbps, ModelId: s.modelID(), ListenAddr: s.ListenAddr,
	}
	if s.GPU != nil {
		r.Gpu = s.GPU()
	}
	for _, k := range s.Hosted {
		r.HostedExperts = append(r.HostedExperts, &moev1.ExpertCoordinate{LayerId: k.Layer, ExpertId: k.Expert, QuantFormat: s.M.QuantFormat})
	}
	if s.KnownPeers != nil {
		r.KnownPeers = s.KnownPeers()
	}
	return r, nil
}
