package transport

import (
	"bytes"
	"context"
	"io"
	"net"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/identity"
)

func echoServer(t *testing.T) string {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close() })
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			go func() { defer c.Close(); _, _ = io.Copy(c, c) }()
		}
	}()
	return l.Addr().String()
}

func tunnelPair(t *testing.T, allow func(string) bool) (*Pool, string, *TunnelCounters) {
	t.Helper()
	srvID, _, err := identity.LoadOrCreate(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	cliID, _, _ := identity.LoadOrCreate(t.TempDir())
	echo := echoServer(t)
	in := &TunnelCounters{}
	s := &Server{TunnelTarget: func() string { return echo }, TunnelAllow: allow,
		TunnelStats: func(pid string) *TunnelCounters {
			if pid != cliID.ID {
				t.Errorf("tunnel caller id %q, want %q", pid, cliID.ID)
			}
			return in
		}}
	s.Init()
	gs := grpc.NewServer(grpc.Creds(credentials.NewTLS(srvID.ServerTLS())))
	mogv1.RegisterSwarmInferenceServiceServer(gs, s)
	l, _ := net.Listen("tcp", "127.0.0.1:0")
	go func() { _ = gs.Serve(l) }()
	t.Cleanup(gs.Stop)
	return NewPool(cliID), l.Addr().String(), in
}

func TestTunnelCarriesBytesOverMTLS(t *testing.T) {
	pool, addr, in := tunnelPair(t, nil)
	defer pool.Close()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	lis, _ := net.Listen("tcp", "127.0.0.1:0")
	out := &TunnelCounters{}
	go pool.ServeTunnel(ctx, lis, addr, out)

	c, err := net.Dial("tcp", lis.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	msg := bytes.Repeat([]byte("ggml-rpc"), 100000) // 800 KB, several frames
	go func() { _, _ = c.Write(msg) }()
	got := make([]byte, len(msg))
	_ = c.SetReadDeadline(time.Now().Add(5 * time.Second))
	if _, err := io.ReadFull(c, got); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, msg) {
		t.Fatal("echo mismatch")
	}
	if out.OutBytes.Load() != uint64(len(msg)) || out.InBytes.Load() != uint64(len(msg)) {
		t.Fatalf("client counters out=%d in=%d", out.OutBytes.Load(), out.InBytes.Load())
	}
	if in.InBytes.Load() != uint64(len(msg)) || out.OutFrames.Load() == 0 {
		t.Fatalf("server counters in=%d frames=%d", in.InBytes.Load(), out.OutFrames.Load())
	}
}

func TestTunnelAllowlist(t *testing.T) {
	pool, addr, _ := tunnelPair(t, func(string) bool { return false })
	defer pool.Close()
	cl, err := pool.client(addr)
	if err != nil {
		t.Fatal(err)
	}
	st, err := cl.Tunnel(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	_ = st.Send(&mogv1.TunnelFrame{Data: []byte("x")})
	if _, err := st.Recv(); err == nil {
		t.Fatal("non-allowlisted peer got a tunnel")
	}
	if _, err := pool.Stage(context.Background(), addr, &mogv1.StageRequest{}); err == nil {
		t.Fatal("non-allowlisted peer could stage")
	}
}

func TestPinnedPeerIDRejectsMismatch(t *testing.T) {
	pool, addr, _ := tunnelPair(t, nil)
	defer pool.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	if _, _, err := pool.Status(ctx, "mm1wrongpeerid00000000000000000000@"+addr, ""); err == nil {
		t.Fatal("expected pinned peer id mismatch to fail TLS verification")
	}
}
