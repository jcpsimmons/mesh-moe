package transport

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/backoff"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/keepalive"
	"google.golang.org/grpc/peer"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/identity"
	"github.com/jcpsimmons/meshmog/internal/model"
)

// ErrIntegrity marks a peer that served bytes failing verification.
var ErrIntegrity = errors.New("integrity violation")

// SplitPeerAddr splits an optional "mm1...@host:port" bootstrap spec into its
// pinned peer ID and network dial address.
func SplitPeerAddr(spec string) (expectedID, addr string) {
	if id, host, ok := strings.Cut(spec, "@"); ok && id != "" && host != "" {
		return id, host
	}
	return "", spec
}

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

func (p *Pool) conn(spec string) (*grpc.ClientConn, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if c, ok := p.conns[spec]; ok {
		return c, nil
	}
	expectedID, dialAddr := SplitPeerAddr(spec)
	creds := insecure.NewCredentials()
	if p.ID != nil {
		creds = credentials.NewTLS(p.ID.ClientTLSFor(expectedID))
	}
	c, err := grpc.NewClient(dialAddr,
		grpc.WithTransportCredentials(creds),
		grpc.WithDefaultCallOptions(grpc.MaxCallRecvMsgSize(64<<20)),
		grpc.WithInitialWindowSize(4<<20), grpc.WithInitialConnWindowSize(16<<20),
		grpc.WithWriteBufferSize(1<<20), grpc.WithReadBufferSize(1<<20),
		grpc.WithKeepaliveParams(keepalive.ClientParameters{
			Time:                10 * time.Second,
			Timeout:             5 * time.Second,
			PermitWithoutStream: true,
		}),
		grpc.WithConnectParams(grpc.ConnectParams{
			Backoff: backoff.Config{
				BaseDelay:  250 * time.Millisecond,
				Multiplier: 1.5,
				Jitter:     0.2,
				MaxDelay:   5 * time.Second,
			},
			MinConnectTimeout: 3 * time.Second,
		}),
	)
	if err != nil {
		return nil, err
	}
	p.conns[spec] = c
	return c, nil
}

// Conn returns the shared connection for a "peerid@host:port" (or bare
// host:port) dial spec, for services other than SwarmInferenceService.
func (p *Pool) Conn(spec string) (*grpc.ClientConn, error) { return p.conn(spec) }

// Drop closes and removes any cached connection and exec stream for addr.
func (p *Pool) Drop(addr string) {
	p.mu.Lock()
	c := p.conns[addr]
	delete(p.conns, addr)
	es := p.execs[addr]
	delete(p.execs, addr)
	p.mu.Unlock()
	if es != nil {
		es.mu.Lock()
		if es.cancel != nil {
			es.cancel()
		}
		es.st = nil
		es.mu.Unlock()
	}
	if c != nil {
		_ = c.Close()
	}
}

func (p *Pool) client(addr string) (mogv1.SwarmInferenceServiceClient, error) {
	c, err := p.conn(addr)
	if err != nil {
		return nil, err
	}
	return mogv1.NewSwarmInferenceServiceClient(c), nil
}

// Status probes a peer and returns its advertisement plus round-trip time.
// When mTLS is active, PeerId is taken from the verified TLS certificate rather
// than trusting the response payload.
func (p *Pool) Status(ctx context.Context, addr, self string) (*mogv1.StatusResponse, time.Duration, error) {
	cl, err := p.client(addr)
	if err != nil {
		return nil, 0, err
	}
	var gp peer.Peer
	t0 := time.Now()
	r, err := cl.NodeStatus(ctx, &mogv1.StatusRequest{CallerAddr: self}, grpc.Peer(&gp))
	if err == nil && r != nil {
		if ti, ok := gp.AuthInfo.(credentials.TLSInfo); ok {
			if tlsID := identity.PeerIDFromState(ti.State); tlsID != "" {
				r.PeerId = tlsID
			}
		}
	}
	return r, time.Since(t0), err
}

// FetchExpert streams one expert shard and verifies it twice: against the
// digest the peer sends on the final chunk, and against the manifest (whose
// own digests are pinned by its Merkle root).
func (p *Pool) FetchExpert(ctx context.Context, addr string, m *model.Manifest, k model.Key, priority uint32) ([]byte, error) {
	entry, ok := m.Entry(k)
	if !ok {
		return nil, fmt.Errorf("%s not in manifest", k)
	}
	cl, err := p.client(addr)
	if err != nil {
		return nil, err
	}
	st, err := cl.FetchExpertWeights(ctx, &mogv1.WeightFetchRequest{
		ModelId:  m.ModelID,
		Experts:  []*mogv1.ExpertCoordinate{{LayerId: k.Layer, ExpertId: k.Expert, QuantFormat: m.QuantFormat}},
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
			if ch.GetTotalBytes() != entry.Bytes {
				return nil, fmt.Errorf("%w: total_bytes %d != manifest %d", ErrIntegrity, ch.GetTotalBytes(), entry.Bytes)
			}
			buf = make([]byte, 0, entry.Bytes)
		}
		if ch.GetOffset() != uint64(len(buf)) {
			return nil, fmt.Errorf("%w: out-of-order chunk", ErrIntegrity)
		}
		pay := ch.GetPayload()
		if uint64(len(buf))+uint64(len(pay)) > entry.Bytes {
			return nil, fmt.Errorf("%w: chunk exceeds manifest size %d", ErrIntegrity, entry.Bytes)
		}
		buf = append(buf, pay...)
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
	h := &mogv1.PrefetchHint{SessionId: session, CurrentLayer: layer}
	for _, k := range keys {
		h.PredictedExperts = append(h.PredictedExperts, &mogv1.ExpertCoordinate{LayerId: k.Layer, ExpertId: k.Expert})
	}
	_, _ = cl.HintPrefetch(ctx, h)
}

type execStream struct {
	mu     sync.Mutex
	st     mogv1.SwarmInferenceService_ExecuteExpertsClient
	cancel context.CancelFunc
}

// Exec sends one request on the peer's persistent bidi stream and waits for
// its response. Requests on one stream are serialised; the stream is rebuilt
// after any transport error.
func (p *Pool) Exec(ctx context.Context, addr string, req *mogv1.ExpertExecRequest) (*mogv1.ExpertExecResponse, error) {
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
	st := es.st
	reset := func() {
		if es.cancel != nil {
			es.cancel()
		}
		es.st = nil
	}

	type result struct {
		r   *mogv1.ExpertExecResponse
		err error
	}
	done := make(chan result, 1)
	go func() {
		if err := st.Send(req); err != nil {
			done <- result{nil, err}
			return
		}
		r, err := st.Recv()
		done <- result{r, err}
	}()
	select {
	case res := <-done:
		if res.err != nil {
			reset()
			return nil, res.err
		}
		if res.r.GetStepId() != req.GetStepId() {
			reset()
			return nil, fmt.Errorf("peer %s: mismatched step_id %d != %d", addr, res.r.GetStepId(), req.GetStepId())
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
