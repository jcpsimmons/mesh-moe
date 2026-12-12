package transport

import (
	"context"
	"errors"
	"io"
	"net"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/status"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/identity"
)

var errNoShards = status.Error(codes.Unimplemented, "this node serves the GPU backend, not synthetic expert shards")

// TunnelCounters counts bytes and frames through Tunnel streams.
// "Out" is from the counting side toward the far side.
type TunnelCounters struct {
	OutBytes, InBytes atomic.Uint64
	OutFrames         atomic.Uint64
	Conns             atomic.Int32
}

const tunnelChunk = 256 << 10

// Tunnel (server side) pipes the stream to the local ggml-rpc-server.
func (s *Server) Tunnel(stream mogv1.SwarmInferenceService_TunnelServer) error {
	target := ""
	if s.TunnelTarget != nil {
		target = s.TunnelTarget()
	}
	if target == "" {
		return status.Error(codes.Unavailable, "no GPU RPC backend is running on this node")
	}
	pid := CallerID(stream.Context())
	if s.TunnelAllow != nil && !s.TunnelAllow(pid) {
		return status.Errorf(codes.PermissionDenied, "peer %s is not allowed to use this GPU (add it to gpu.allow_peers)", pid)
	}
	c, err := net.DialTimeout("tcp", target, 5*time.Second)
	if err != nil {
		return status.Errorf(codes.Unavailable, "dial local rpc backend: %v", err)
	}
	defer c.Close()
	if tc, ok := c.(*net.TCPConn); ok {
		_ = tc.SetNoDelay(true)
	}
	ctr := &TunnelCounters{}
	if s.TunnelStats != nil {
		ctr = s.TunnelStats(pid)
	}
	ctr.Conns.Add(1)
	defer ctr.Conns.Add(-1)
	return pump(stream.Context(), c, stream, ctr)
}

type frameStream interface {
	Send(*mogv1.TunnelFrame) error
	Recv() (*mogv1.TunnelFrame, error)
}

// pump copies conn->stream and stream->conn until either side ends.
// ctr.Out counts conn->stream (what this side sends to the peer).
func pump(ctx context.Context, c net.Conn, st frameStream, ctr *TunnelCounters) error {
	errc := make(chan error, 2)
	var once sync.Once
	closeConn := func() { once.Do(func() { _ = c.Close() }) }
	go func() {
		buf := make([]byte, tunnelChunk)
		for {
			n, err := c.Read(buf)
			if n > 0 {
				if serr := st.Send(&mogv1.TunnelFrame{Data: buf[:n]}); serr != nil {
					errc <- serr
					return
				}
				ctr.OutBytes.Add(uint64(n))
				ctr.OutFrames.Add(1)
			}
			if err != nil {
				errc <- err
				return
			}
		}
	}()
	go func() {
		for {
			f, err := st.Recv()
			if err != nil {
				closeConn()
				errc <- err
				return
			}
			d := f.GetData()
			ctr.InBytes.Add(uint64(len(d)))
			if _, err := c.Write(d); err != nil {
				errc <- err
				return
			}
		}
	}()
	var err error
	select {
	case err = <-errc:
	case <-ctx.Done():
		err = ctx.Err()
	}
	closeConn()
	if errors.Is(err, io.EOF) || errors.Is(err, net.ErrClosed) {
		return nil
	}
	return err
}

// CallerID is the key-bound peer id of the TLS caller ("" on plaintext).
func CallerID(ctx context.Context) string {
	p, ok := peer.FromContext(ctx)
	if !ok {
		return ""
	}
	if ti, ok := p.AuthInfo.(credentials.TLSInfo); ok {
		return identity.PeerIDFromState(ti.State)
	}
	return ""
}

// StageTensors asks the node to stage tensors into its RPC cache.
func (s *Server) StageTensors(ctx context.Context, req *mogv1.StageRequest) (*mogv1.StageResponse, error) {
	if s.TunnelAllow != nil && !s.TunnelAllow(CallerID(ctx)) {
		return nil, status.Errorf(codes.PermissionDenied, "peer %s is not allowed to use this GPU", CallerID(ctx))
	}
	if s.Stage == nil {
		return nil, status.Error(codes.Unimplemented, "this node has no GPU backend")
	}
	return s.Stage(ctx, req), nil
}

// ServeTunnel (client side) accepts local TCP connections on lis and carries
// each over its own Tunnel stream to the peer at addr.
func (p *Pool) ServeTunnel(ctx context.Context, lis net.Listener, addr string, ctr *TunnelCounters) {
	p.ServeTunnelLog(ctx, lis, addr, ctr, nil)
}

// ServeTunnelLog works like ServeTunnel and calls onErr when a tunnel stream
// fails to connect or ends with a non-EOF error.
func (p *Pool) ServeTunnelLog(ctx context.Context, lis net.Listener, addr string, ctr *TunnelCounters, onErr func(error)) {
	go func() { <-ctx.Done(); _ = lis.Close() }()
	for {
		c, err := lis.Accept()
		if err != nil {
			return
		}
		if tc, ok := c.(*net.TCPConn); ok {
			_ = tc.SetNoDelay(true)
		}
		go func() {
			defer c.Close()
			cl, err := p.client(addr)
			if err != nil {
				if onErr != nil && ctx.Err() == nil {
					onErr(err)
				}
				return
			}
			sctx, cancel := context.WithCancel(ctx)
			defer cancel()
			st, err := cl.Tunnel(sctx)
			if err != nil {
				if onErr != nil && ctx.Err() == nil {
					onErr(err)
				}
				return
			}
			ctr.Conns.Add(1)
			defer ctr.Conns.Add(-1)
			if err := pump(sctx, c, st, ctr); err != nil && onErr != nil && ctx.Err() == nil {
				onErr(err)
			}
			_ = st.CloseSend()
		}()
	}
}

// Stage asks a peer to stage tensors from its own model copy.
func (p *Pool) Stage(ctx context.Context, addr string, req *mogv1.StageRequest) (*mogv1.StageResponse, error) {
	cl, err := p.client(addr)
	if err != nil {
		return nil, err
	}
	return cl.StageTensors(ctx, req)
}
