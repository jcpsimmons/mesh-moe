package transport

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"sync"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"

	moev1 "github.com/jcpsimmons/mesh-moe/gen/mesh_moe/v1"
	"github.com/jcpsimmons/mesh-moe/internal/identity"
	"github.com/jcpsimmons/mesh-moe/internal/model"
)

// ErrIntegrity marks a peer that served bytes failing verification.
var ErrIntegrity = errors.New("integrity violation")

// Pool multiplexes one HTTP/2 connection per peer address and keeps one
// long-lived ExecuteExperts stream per peer for remote execution.
type Pool struct {
	ID *identity.Identity // nil = plaintext (tests / --insecure)

	mu    sync.Mutex
	conns map[string]*grpc.ClientConn
	execs map[string]*execStream
}

func NewPool(id *identity.Identity) *Pool {
	return &Pool{ID: id, conns: map[string]*grpc.ClientConn{}, execs: map[string]*execStream{}}
}

func (p *Pool) conn(addr string) (*grpc.ClientConn, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if c, ok := p.conns[addr]; ok {
		return c, nil
	}
	creds := insecure.NewCredentials()
	if p.ID != nil {
		creds = credentials.NewTLS(p.ID.ClientTLS())
	}
	c, err := grpc.NewClient(addr,
		grpc.WithTransportCredentials(creds),
		grpc.WithDefaultCallOptions(grpc.MaxCallRecvMsgSize(64<<20)),
		grpc.WithInitialWindowSize(4<<20), grpc.WithInitialConnWindowSize(16<<20),
	)
	if err != nil {
		return nil, err
	}
	p.conns[addr] = c
	return c, nil
}

func (p *Pool) client(addr string) (moev1.SwarmInferenceServiceClient, error) {
	c, err := p.conn(addr)
	if err != nil {
		return nil, err
	}
	return moev1.NewSwarmInferenceServiceClient(c), nil
}

// Status probes a peer and returns its advertisement plus round-trip time.
func (p *Pool) Status(ctx context.Context, addr, self string) (*moev1.StatusResponse, time.Duration, error) {
	cl, err := p.client(addr)
	if err != nil {
		return nil, 0, err
	}
	t0 := time.Now()
	r, err := cl.NodeStatus(ctx, &moev1.StatusRequest{CallerAddr: self})
	return r, time.Since(t0), err
}

// FetchExpert streams one expert shard and verifies it twice: against the
// digest the peer sends on the final chunk, and against the manifest (whose
// own digests are pinned by its Merkle root).
func (p *Pool) FetchExpert(ctx context.Context, addr string, m *model.Manifest, k model.Key, priority uint32) ([]byte, error) {
	cl, err := p.client(addr)
	if err != nil {
		return nil, err
	}
	st, err := cl.FetchExpertWeights(ctx, &moev1.WeightFetchRequest{
		ModelId:  m.ModelID,
		Experts:  []*moev1.ExpertCoordinate{{LayerId: k.Layer, ExpertId: k.Expert, QuantFormat: m.QuantFormat}},
		Priority: priority,
	})
	if err != nil {
		return nil, err
	}
	var buf []byte
	var digest []byte
	for {
		ch, err := st.Recv()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		if buf == nil {
			if ch.GetTotalBytes() > 1<<32 {
				return nil, fmt.Errorf("%w: absurd shard size", ErrIntegrity)
			}
			buf = make([]byte, 0, ch.GetTotalBytes())
		}
		if ch.GetOffset() != uint64(len(buf)) {
			return nil, fmt.Errorf("%w: out-of-order chunk", ErrIntegrity)
		}
		buf = append(buf, ch.GetPayload()...)
		if len(ch.GetSha256Digest()) > 0 {
			digest = ch.GetSha256Digest()
		}
	}
	sum := sha256.Sum256(buf)
	if digest == nil || !bytes.Equal(sum[:], digest) {
		return nil, fmt.Errorf("%w: stream digest mismatch for %s from %s", ErrIntegrity, k, addr)
	}
	if err := model.VerifyExpert(m, k, buf); err != nil {
		return nil, fmt.Errorf("%w: %v (peer %s)", ErrIntegrity, err, addr)
	}
	return buf, nil
}

// Hint sends a best-effort prefetch hint.
func (p *Pool) Hint(ctx context.Context, addr, session string, layer uint32, keys []model.Key) {
	cl, err := p.client(addr)
	if err != nil {
		return
	}
	h := &moev1.PrefetchHint{SessionId: session, CurrentLayer: layer}
	for _, k := range keys {
		h.PredictedExperts = append(h.PredictedExperts, &moev1.ExpertCoordinate{LayerId: k.Layer, ExpertId: k.Expert})
	}
	_, _ = cl.HintPrefetch(ctx, h)
}

type execStream struct {
	mu     sync.Mutex
	st     moev1.SwarmInferenceService_ExecuteExpertsClient
	cancel context.CancelFunc
}

// Exec sends one request on the peer's persistent bidi stream and waits for
// its response. Requests on one stream are serialised; the stream is rebuilt
// after any transport error.
func (p *Pool) Exec(ctx context.Context, addr string, req *moev1.ExpertExecRequest) (*moev1.ExpertExecResponse, error) {
	p.mu.Lock()
	es, ok := p.execs[addr]
	if !ok {
		es = &execStream{}
		p.execs[addr] = es
	}
	p.mu.Unlock()

	es.mu.Lock()
	defer es.mu.Unlock()
	if es.st == nil {
		cl, err := p.client(addr)
		if err != nil {
			return nil, err
		}
		sctx, cancel := context.WithCancel(context.Background())
		st, err := cl.ExecuteExperts(sctx)
		if err != nil {
			cancel()
			return nil, err
		}
		es.st, es.cancel = st, cancel
	}
	reset := func() { es.cancel(); es.st = nil }

	type result struct {
		r   *moev1.ExpertExecResponse
		err error
	}
	done := make(chan result, 1)
	go func() {
		if err := es.st.Send(req); err != nil {
			done <- result{nil, err}
			return
		}
		r, err := es.st.Recv()
		done <- result{r, err}
	}()
	select {
	case res := <-done:
		if res.err != nil {
			reset()
			return nil, res.err
		}
		if res.r.GetError() != "" {
			return nil, fmt.Errorf("peer %s: %s", addr, res.r.GetError())
		}
		return res.r, nil
	case <-ctx.Done():
		reset() // response may still arrive; drop the stream so ordering stays sane
		return nil, ctx.Err()
	}
}

func (p *Pool) Close() {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, es := range p.execs {
		if es.cancel != nil {
			es.cancel()
		}
	}
	for _, c := range p.conns {
		c.Close()
	}
}
