package node

import "testing"

func TestLastLineSkipsBacktrace(t *testing.T) {
	log := `2.45.790.838 W recv returned 0 (peer closed?)
/x/ggml-rpc.cpp:859: Remote RPC server crashed or returned malformed response
WARNING: Using native backtrace. Set GGML_BACKTRACE_LLDB for more info.
See: https://github.com/ggml-org/llama.cpp/pull/17869
0   libggml-base.1.2.0.dylib            0x0000000100b313d0 ggml_print_backtrace + 276
3   libggml-rpc.1.2.0.dylib             0x000000010052eec4 _ZN14rpc_dispatcher4workEv + 1176`
	if got := lastLine(log); got != "/x/ggml-rpc.cpp:859: Remote RPC server crashed or returned malformed response" {
		t.Fatalf("got %q", got)
	}
}
