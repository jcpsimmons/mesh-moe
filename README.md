# mesh-moe

Go CLI and peer-to-peer daemon for hybrid Mixture-of-Experts inference.
The dense "generalist" core of an MoE model (embeddings, attention, routers,
shared experts) stays on the local machine. The sparse experts live across a
swarm of peers, and the client gets them one of two ways:

- **Weight streaming** (WAN default). Missing experts are pulled into a
  local two-tier cache over gRPC server-streaming. A lookahead predictor
  prefetches the experts the next layers will probably need while the
  current layer is still computing.
- **Remote execution** (LAN). Hidden states go to the peers that host the
  selected experts, and the weighted outputs come back.

This implements the RFC "Decentralized Hybrid-MoE Inference CLI (mesh-moe)"
with two backends:

- **`--backend llama`**: a real GGUF model (tested with Qwen4-35B-A3B Q4_K_M)
  split across machines' GPUs. llama.cpp does the math (Metal, CUDA); mesh-moe
  does discovery, placement, weight staging, mTLS transport and supervision.
  See [GPU backend](#gpu-backend-real-models-across-machines).
- **`--backend synthetic`** (default): a pure-Go reference engine over
  synthetic models that implements the full RFC data path (weight streaming,
  remote exec, prefetch, Merkle and TOPLOC verification).

See [Status vs. the RFC](#status-vs-the-rfc) for what is real and what is stubbed.

## Quick start

```bash
make build      # -> bin/mesh-moe
make test       # unit + end-to-end tests (in-process swarms over real gRPC/mTLS)
make demo       # 4 local processes: 2 expert hosts, a streaming client, a remote-exec client
```

Two peers, one client, by hand:

```bash
# peer A hosts experts 0-15 of every layer, peer B hosts 16-31
mesh-moe --config /tmp/a.yaml init --data-dir /tmp/a --experts 0-15
mesh-moe --config /tmp/b.yaml init --data-dir /tmp/b --experts 16-31
mesh-moe --config /tmp/a.yaml daemon --listen 127.0.0.1:9443 --control 127.0.0.1:9440 --serve-experts &
mesh-moe --config /tmp/b.yaml daemon --listen 127.0.0.1:9453 --control 127.0.0.1:9450 --serve-experts --bootstrap 127.0.0.1:9443 &

# client: backbone only, finds B through A
mesh-moe init --experts none
mesh-moe daemon --listen 127.0.0.1:9463 --bootstrap 127.0.0.1:9443 &
mesh-moe peers list
mesh-moe run -p "hello swarm" --mode stream
mesh-moe run -p "hello swarm" --mode remote
mesh-moe cache status
mesh-moe bench --concurrency 8
```

Every command takes `--json` and `--config` (default `~/.mesh-moe/config.yaml`).

## GPU backend: real models across machines

```bash
make llama LLAMA_REF=<commit>   # llama.cpp with ggml RPC; same commit on every node
make demo-gpu                   # this Mac + a CUDA box over the tailnet (scripts/demo-gpu.sh)
COMPARE=1 make demo-gpu         # also benchmark experts vs layers vs local-only
mesh-moe --config ~/.mesh-moe/gpu.yaml chat    # graph on top, conversation below
mesh-moe --config ~/.mesh-moe/gpu.yaml graph   # graph only
```

![mesh-moe chat](docs/chat.gif)

By hand, with the same GGUF on both machines:

```bash
# GPU host (Linux, CUDA). Only the listed peer may use this GPU.
mesh-moe daemon --backend llama --role host --gguf model.gguf \
  --advertise bigbox:9443 --allow-peer "$(ssh mac mesh-moe id)"

# client (Mac, Metal): runs the model, puts layer 0-19 work on the peer GPU
mesh-moe daemon --backend llama --gguf model.gguf --advertise mac-studio:9443 \
  --bootstrap bigbox:9443 --placement experts   # or: --placement layers
mesh-moe run -p "hello"
mesh-moe graph
```

What happens:

1. **Discovery.** The client finds GPU hosts through bootstrap and gossip
   (`NodeStatus` now advertises a `GpuInfo`: GPU name, VRAM, model fingerprint,
   whether an RPC backend is up). Nodes only pair up when their GGUF headers
   hash to the same fingerprint.
2. **Placement.** `--placement experts` keeps the dense backbone (embeddings,
   attention and linear attention, routers, shared experts, hyper-connections)
   on the local GPU and puts the *routed expert* tensors of the peer's layers
   on the peer GPU (llama.cpp `-ot` overrides). `--placement layers` gives
   the peer whole transformer blocks instead (`-ts`, pipeline split).
   `--remote-layers N` sets how many layers each peer gets (default: equal share).
3. **Staging, not shipping.** Before loading, the client asks each peer to
   stage its tensors from the peer's *own* copy of the model file
   (`StageTensors`). The peer writes them into the ggml-rpc cache under their
   FNV-1a content hash, the same key ggml-rpc uses, so when llama.cpp later
   "uploads" those tensors it sends only the hash. For Qwen4-35B-A3B that is
   9.1 GiB of experts staged in about 8 s on the peer's NVMe, instead of
   about 5 minutes over Wi-Fi.
4. **Transport.** Each peer runs `ggml-rpc-server` on loopback only. ggml RPC
   is unauthenticated, so mesh-moe carries it over the existing mutual-TLS
   gRPC channel (`Tunnel`, a bidi byte stream), allowlisted by peer id
   (`--allow-peer`), and counts bytes and frames per peer for the graph.
5. **Supervision.** The daemon runs `llama-server`. If it dies (for example,
   because a peer restarted), the daemon rediscovers peers, restages and
   reloads, typically in under a minute.

![mesh-moe graph](docs/graph.gif)

`mesh-moe graph` draws the swarm live in the terminal: a box per node (GPU,
API, what it holds, VRAM), links with animated traffic (rates, totals, RPC
frames, RTT), the per-layer placement map, the last generation's speed, and a
traffic sparkline. `--once` prints a single frame.

### Measured: Mac Studio (M4 Max) + RTX 5090 over Wi-Fi (~35 ms RTT)

Qwen4-35B-A3B-Uncensored Q4_K_M, 128-token generations, 20 of 40 layers on the peer:

| Placement | Decode | Prefill | Network per token |
|---|---|---|---|
| experts on the 5090, backbone on the Mac | 4.5 tok/s | 23 tok/s | ~140 RPC frames |
| layers 0-19 on the 5090 | 28-30 tok/s | 18-30 tok/s | ~25 RPC frames |
| Mac alone (`--local-only`) | 72 tok/s | 225 tok/s | none |

The expert split crosses the network once per MoE layer per token, so it is
bound by round-trip time: 20 remote layers × ~35 ms of Wi-Fi. That is the
RFC's own point: remote expert execution is a LAN feature. On wired Ethernet
(sub-millisecond RTT) the per-token cost drops by more than an order of
magnitude. When one machine holds the whole model, it is faster alone. The
split pays off when a model does not fit on one machine, or when a GPU is
idle elsewhere.

Two llama.cpp defaults are turned off when peers are in use, because over a
network they cost more than they save:

- context checkpoints copy recurrent state back from the peer after every
  prompt. That was about 140 MB per request and took prefill from 23 to 3 tok/s.
- op offload ships host-resident weights to the peer for big batches.

## Commands

| Command | What it does |
|---|---|
| `init --model --vram-budget --data-dir --experts --seed` | Writes the dense backbone, a manifest with per-expert SHA-256 digests under a Merkle root, the expert shards selected by `--experts`, and an ed25519 node identity. |
| `daemon --listen --bootstrap --serve-experts --max-bandwidth --mode --insecure` | Starts the peer gRPC server (mutual TLS by default), discovery, and the loopback control API used by the other commands. |
| `run --prompt --mode stream\|remote\|hybrid\|batch --prefetch-depth --max-tokens` | Streams tokens from the daemon and prints cache, transfer and prefetch stats. In `batch` mode it reads prompts from `--prompt-file` or stdin, runs `--concurrency` of them at a time, and writes JSON lines. |
| `cache status --layer --top` | Shows hit rate, hot and warm tier usage, promotions, demotions, evictions, prefetch counters, predictor recall, and the hottest experts. |
| `peers list --sort rtt\|bandwidth\|experts` | Lists peers with EWMA RTT, observed bandwidth, advertised expert ranges, trust, and audit results. |
| `bench --concurrency --prompt-len --gen-len --requests --mode` | Single-stream latency (concurrency 1) or concurrent throughput: tok/s, p50/p95 latency, hit rate, bytes moved. |
| `chat [--max-tokens --history]` | One screen: the live graph on top, a multi-turn conversation below, the prompt at the bottom. Each reply shows decode speed and network use. Prompts typed mid-reply are queued. |
| `graph [--once]` | Live terminal node graph: nodes, GPUs, placement, animated per-link traffic. Works on both backends. |
| `id` | Prints this node's key-bound peer id (for a GPU host's `--allow-peer`). |
| `daemon --backend llama --role client\|host\|both --gguf --placement experts\|layers --remote-layers --allow-peer --llama-arg --local-only` | The GPU backend (see above). |

## How it works

```
cmd/mesh-moe/            cobra entrypoint
proto/mesh_moe/v1/       inference.proto (peer data plane), control.proto (CLI <-> daemon)
gen/mesh_moe/v1/         generated code (make proto)
internal/
  model/       manifest + Merkle root, backbone layout, synthetic model generator, shard store
  engine/      pure-Go reference compute: attention + router + SwiGLU experts, KV cache, TopK
               bridge.go is the Backend seam for a llama.cpp / MLX binding
  cache/       two-tier byte-budgeted LRU (hot "VRAM" / warm "RAM") + singleflight loads
  scheduler/   router_predictor.go (lookahead), peer_selector.go (EWMA RTT/bandwidth/trust),
               microbatcher.go (bounded background prefetch pool)
  codec/       fp16, lane-split + zstd activation codec, orthogonal obfuscation
  transport/   gRPC server, client pool (one stream per peer), bootstrap + gossip discovery
  verify/      TOPLOC-style LSH activation commitments
  identity/    ed25519 identity, key-bound mutual TLS
  node/        runtime: providers for each mode, hedged fetch, audits, daemon wiring
```

**Bit-exact parity (Phase 1 acceptance).** Anything that crosses the wire
is fp16, and the local path rounds through fp16 at the same points. Local,
weight-streamed, and remote-executed decoding produce identical logits, bit
for bit, when one peer hosts all of a layer's selected experts.
`TestBitExactParityAcrossModes` checks this. When the experts are split
across peers, the client adds the partial sums itself, so results agree to
within fp16 rounding (about 1e-2 on the logits) instead.

**Lookahead prefetch.** At layer L the predictor scores layer L+d's experts
using (1) layer L+d's own router applied to layer L's normalised hidden
state, which works because every router is local and the residual stream
drifts slowly, (2) learned co-selection counts from L to L+1, and (3) the
previous token's choice at that layer. Missing experts go into a bounded
worker pool and land in the warm tier, so a wrong guess can never evict the
hot working set. In remote mode the prediction is sent to the hosting peer
as a `HintPrefetch` instead. On the demo model, 85% of the experts actually
used at L+1 were in the prediction set.

**Peer selection and hedging.** Peers are ranked by roughly how long the
transfer should take (EWMA RTT plus bytes over EWMA bandwidth), weighted by
trust. If the best peer is slower than twice its expected time, the
runner-up is raced against it and the first verified response wins.

**Verification.**
- Weights: a peer sends the SHA-256 digest on the final chunk. The client
  checks it, then checks the bytes against the manifest digest, which is
  pinned by the Merkle root. A peer that fails is blacklisted right away
  and the fetch moves to the next provider (`TestTamperedWeightsBlacklisted`).
- Remote execution: every response carries a 128-bit LSH commitment of its
  output. With probability `runtime.audit_rate` (default 2%), the client
  fetches the weights, recomputes the output, and compares. A mismatch cuts
  the peer's trust, and enough mismatches ban it
  (`TestRemoteExecAuditSlashes`).
- Transport: mutual TLS 1.3 with self-signed certificates whose CN must
  equal the ID derived from the ed25519 key. This authenticates keys, not
  organisations. Whether to trust a key is up to the reputation system.

**Activation codec.** Each fp16 value is split by field into an exponent
lane (zstd-compressed), a sign lane, and a mantissa lane (both bit-packed
and left raw). Measured on Gaussian-ish activations:

| codec | size vs fp16 |
|---|---|
| `byte_split_zstd` (lossless) | about 12% smaller |
| `fp8_quant` (E5M2: 2 mantissa bits) | about 62% smaller |

*Correction to the RFC:* splitting fp16 by **byte** gives no compression,
because the high byte mixes sign and mantissa bits in with the exponent (we
measured -0.2%). The RFC's "40-55% lossless" figure fits bf16 checkpoints,
whose 8-bit exponent holds most of the redundancy. It does not fit fp16
activations.

## Status vs. the RFC

| RFC item | State |
|---|---|
| CLI tree, config schema, `--json` | Done |
| gRPC protocol | Done, with additive fields: `ExpertExecResponse.error`, `StatusResponse.{model_id, listen_addr, known_peers}`, `StatusRequest.caller_addr`, plus a separate loopback `LocalControlService` |
| Weight streaming, two-tier LRU, singleflight, lookahead prefetch | Done |
| Remote execution, set-cover grouping across peers, hint prefetch | Done |
| Hybrid mode (remote under an RTT threshold, stream the rest) | Done |
| Hedged requests, EWMA peer scoring | Done |
| Merkle weight verification, blacklisting, TOPLOC-style audits | Done |
| Byte-split activation compression | Done (field split, see the correction above) |
| mTLS | Done (key-bound, no CA) |
| Batch queue (`run --mode batch`) | Done (client-side queue over the daemon) |
| Orthogonal obfuscation | Math and test only (`codec/obfuscate.go`). It is not wired into the request path. It needs peers that host Q-rotated weights, which means a weight-distribution step the RFC does not specify. RMSNorm and other non-linear ops are not rotation-invariant, so only the expert FFN can be rotated. |
| libp2p Kademlia DHT | Not used. Discovery is bootstrap plus gossip through `NodeStatus`, with inbound peers learned from the caller's address. That converges fine for tens to low hundreds of nodes. `transport.Registry` is the seam for a Kademlia backend. |
| GGUF backbone/expert splitting on real GPUs | Done with `--backend llama`: real GGUF models; experts or whole layers on peer GPUs; tensors staged from the peer's own copy; ggml RPC over mTLS. llama.cpp runs as a supervised subprocess, not through CGo. That backend has no weight *streaming* into a cache and no per-expert verification: peers pair by GGUF fingerprint, and llama.cpp keeps weights resident. The synthetic backend still runs the full streaming and verification path. |
| Real VRAM / pinned memory | Real under `--backend llama` (Metal and CUDA via llama.cpp). Under the synthetic engine, both cache tiers are host memory, though the budgets and the promotion and demotion logic are real. |
| QUIC transport | Not built (HTTP/2 only) |

## License

MIT. See [LICENSE](LICENSE).
