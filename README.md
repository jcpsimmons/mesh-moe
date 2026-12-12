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

This implements the RFC "Decentralized Hybrid-MoE Inference CLI (mesh-moe)",
Phases 1 to 4, against a pure-Go reference engine and synthetic models. See
[Status vs. the RFC](#status-vs-the-rfc) for what is real and what is stubbed.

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

## Commands

| Command | What it does |
|---|---|
| `init --model --vram-budget --data-dir --experts --seed` | Writes the dense backbone, a manifest with per-expert SHA-256 digests under a Merkle root, the expert shards selected by `--experts`, and an ed25519 node identity. |
| `daemon --listen --bootstrap --serve-experts --max-bandwidth --mode --insecure` | Starts the peer gRPC server (mutual TLS by default), discovery, and the loopback control API used by the other commands. |
| `run --prompt --mode stream\|remote\|hybrid\|batch --prefetch-depth --max-tokens` | Streams tokens from the daemon and prints cache, transfer and prefetch stats. In `batch` mode it reads prompts from `--prompt-file` or stdin, runs `--concurrency` of them at a time, and writes JSON lines. |
| `cache status --layer --top` | Shows hit rate, hot and warm tier usage, promotions, demotions, evictions, prefetch counters, predictor recall, and the hottest experts. |
| `peers list --sort rtt\|bandwidth\|experts` | Lists peers with EWMA RTT, observed bandwidth, advertised expert ranges, trust, and audit results. |
| `bench --concurrency --prompt-len --gen-len --requests --mode` | Single-stream latency (concurrency 1) or concurrent throughput: tok/s, p50/p95 latency, hit rate, bytes moved. |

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
| GGUF backbone/expert splitting, llama.cpp / MLX via CGo | Not built. The engine is a pure-Go reference over synthetic, seed-deterministic models (`synthetic-tiny`, `-small`, `-base`), so their output text is meaningless. `engine/bridge.go` marks the seam. |
| Real VRAM / pinned memory | Both cache tiers are host memory under the reference engine. The budgets and the promotion and demotion logic are real. |
| QUIC transport | Not built (HTTP/2 only) |
