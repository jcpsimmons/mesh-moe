# meshmog

Go CLI and peer-to-peer daemon for VRAM-maxxing hybrid Mixture-of-Experts inference across your own machines.

Paying closed cloud APIs per token just to get lectured by a wokescold refusal filter is cringe. Being blackpilled into thinking you need an H100 rack to run big MoE weights is cope. `meshmog` keeps the dense backbone of an MoE model (embeddings, attention, routers, shared experts) on your local box and pools the sparse experts or whole layers across whatever GPUs you have on your network.

Two backends ship in one binary:

- **`--backend llama`**: splits a real GGUF model (tested on Qwen4-35B-A3B Q4_K_M) across machines' GPUs. `llama.cpp` does the Metal and CUDA math; `meshmog` handles discovery, placement, local tensor staging, mutual-TLS tunneling, and supervision. See [GPU backend](#gpu-backend-real-models-across-machines).
- **`--backend synthetic` (alias `--backend larping`, default)**: a pure-Go reference engine over deterministic synthetic models. It larps a real MoE model on CPU with random weights so you can exercise weight streaming, remote execution, high-IQ lookahead prefetch, Merkle checks, and TOPLOC glowie audits without touching a GPU.

Site: [meshmog.pdl.wtf](https://meshmog.pdl.wtf) ([docs/index.html](docs/index.html)). Contribution rules: [CONTRIBUTING.md](CONTRIBUTING.md). See [Status vs. the RFC](#status-vs-the-rfc) for what is real and what is still stubbed.

## Clans: run one big model across your friends' machines

`meshmog up` is the easy way in. It starts an always-on hub with a browser app, finds your hardware, and lets a group of machines (a clan) split one open-weight model between them. Every member then has that model as an OpenAI-compatible API on their own localhost.

```bash
curl -fsSL https://meshmog.pdl.wtf/install.sh | sh
meshmog up            # first run downloads a pinned llama.cpp build, then opens http://127.0.0.1:9440
```

In the app (or with the CLI commands in parentheses):

1. One person creates the clan and shares the invite code: `/create night shift`, `/invite` (`meshmog clan create`, `meshmog clan invite`).
2. Friends paste it: `/join <code>` (`meshmog clan join <code>`). Machines reach each other over a LAN, Tailscale, or a forwarded port on 9443.
3. `/models` shows the tier list: every catalog model ranked by how fast your clan would run it (`meshmog models`).
4. `/raid <#>` starts the model. meshmog places layers on each machine by the memory it lends (`meshmog raid start <id>`).
5. Point any OpenAI client at `http://127.0.0.1:9440/v1`. Any API key works.

What I measured on an RTX 5090 Linux box plus an M4 Max Mac capped to lend 20 GB, over home Wi-Fi: a 36 GB Qwen4-35B-A3B Q4_K_M split 13.7 GB / 8.2 GB, loaded in about 70 seconds, 19 to 27 tok/s. When the 5090 box dropped, the raid noticed in about 2 seconds and rebuilt itself when the box came back.

Things to know before you trust it:

- Each lending machine needs its own copy of the model file. Weights never cross the network. Activations do, and the machine leading the raid sees the prompts. Form clans with people you trust.
- Everyone needs the same llama.cpp build. The first `meshmog up` (or `meshmog engine install`) downloads the pinned release, currently `b13171` from ggml-org/llama.cpp.
- Connections between clanmates are mutual TLS 1.3 bound to each machine's key, and a machine without the clan secret is refused. The browser app and API listen on loopback only.
- Supported today: Nvidia on Linux and Apple Silicon Macs. Windows runs through WSL2.

### Desktop app

`desktop/` wraps the same app in an Electron window. It starts the hub for you, shows the app, and stops the hub when you quit. If a hub is already running from a terminal it uses that one and leaves it alone.

```bash
cd desktop && npm install
npm start            # run from source (uses a meshmog binary on your PATH or in desktop/bin)
npm run dist:mac     # build a signed .dmg and .zip for Apple Silicon into desktop/dist
npm run dist:linux   # build an AppImage for x64 Linux
```

### Free and Pro

Everything in this repository is MIT licensed. Clans of up to 4 machines are free. A Pro license ($30 a month per clan, one license covers every member) raises that to 16 machines and turns on parallel slots, auto-tune, and the fair-share ledger. The license is a signed file verified offline against a public key in `internal/license`. There is no account and no server. Paying for Pro is how the project gets funded.

## Quick start (the original CLI)

```bash
make build      # -> bin/meshmog
make install    # -> $(go env GOPATH)/bin/meshmog (puts `meshmog` in PATH)
make test       # unit + end-to-end tests (in-process swarms over real gRPC/mTLS)
make demo       # 4 local processes: 2 expert hosts, a streaming client, a remote-exec client
```

Two peers, one client, by hand (CPU larping mode):

```bash
# peer A hosts experts 0-15 of every layer, peer B hosts 16-31
meshmog --config /tmp/a.yaml redpill --data-dir /tmp/a --experts 0-15
meshmog --config /tmp/b.yaml redpill --data-dir /tmp/b --experts 16-31
meshmog --config /tmp/a.yaml maxx --listen 127.0.0.1:9443 --control 127.0.0.1:9440 --serve-experts &
meshmog --config /tmp/b.yaml maxx --listen 127.0.0.1:9453 --control 127.0.0.1:9450 --serve-experts --bootstrap 127.0.0.1:9443 &

# client: dense backbone only, finds B through gossip from A
meshmog redpill --experts none
meshmog maxx --listen 127.0.0.1:9463 --bootstrap 127.0.0.1:9443 &
meshmog frame
meshmog mog -p "hello swarm" --mode stream
meshmog mog -p "hello swarm" --mode remote
meshmog cache
meshmog ratio --concurrency 8
```

Every command takes `--json` and `--config` (default `~/.meshmog/config.yaml`). If the slang hurts your normie sensibilities, every renamed subcommand keeps its boring alias (`init`, `daemon`, `run`, `peers`, `graph`, `bench`).

## GPU backend: real models across machines

```bash
make llama LLAMA_REF=<commit>   # llama.cpp with ggml RPC; same commit on every node
make demo-gpu                   # this Mac + a CUDA box over the tailnet (scripts/demo-gpu.sh)
COMPARE=1 make demo-gpu         # benchmark experts vs layers vs --sigma (local only)
meshmog chat                    # live aura graph on top, multi-turn chat below
meshmog aura                    # standalone aura farming graph
```

![meshmog chat](docs/chat.gif)

By hand, with the same GGUF on both boxes:

```bash
# GPU host (Linux, CUDA). Only the allowlisted peer id gets to touch this GPU.
meshmog maxx --backend llama --role host --gguf model.gguf \
  --advertise bigbox:9443 --allow-peer "$(ssh mac meshmog id)"

# client (Mac, Metal): runs the model, ships layer 0-19 work to the peer GPU
meshmog maxx --backend llama --gguf model.gguf --advertise mac-studio:9443 \
  --bootstrap bigbox:9443 --placement experts   # or: --placement layers
meshmog mog -p "hello"
meshmog aura
```

What happens under the hood:

1. **Discovery.** The client finds chad GPU hosts through bootstrap and gossip (`NodeStatus` advertises `GpuInfo`: GPU name, VRAM, model fingerprint, and RPC readiness). Nodes only pair when their GGUF headers hash to the exact same fingerprint.
2. **Placement.** `--placement experts` keeps the dense backbone (embeddings, attention and linear attention, routers, shared experts, hyper-connections) on your local GPU and puts routed expert tensors of the peer's layers on the peer GPU (`llama.cpp` `-ot` overrides). `--placement layers` hands the peer whole transformer blocks (`-ts`, pipeline split). `--remote-layers N` sets how many layers each peer takes (default: equal share). Pass `--sigma` (alias `--local-only`) to run lone-wolf on one box for a clean baseline.
3. **Staging, not shipping.** Before loading, the client asks each peer to stage its tensors from the peer's own copy of the GGUF (`StageTensors`). The peer hashes and writes them into the `ggml-rpc` cache under their FNV-1a content hash, so when `llama.cpp` uploads weights it sends only hashes instead of gigabytes over Wi-Fi. For Qwen4-35B-A3B that stages 9.1 GiB of experts in about 8 seconds off NVMe instead of waiting 5 minutes like a chump.
4. **Holding frame on the wire.** Each peer binds `ggml-rpc-server` to loopback only. Raw `ggml-rpc` has zero auth, so `meshmog` tunnels it inside the key-bound mutual-TLS gRPC stream (`Tunnel`), locked to `--allow-peer`, and counts bytes and frames per peer for the live graph.
5. **Recovery when a peer gets cooked.** If `llama-server` dies because a peer rebooted or dropped off Wi-Fi, it is not over. The supervisor rediscovers peers, restages tensors, and reloads automatically, usually in under a minute.

![meshmog aura](docs/graph.gif)

`meshmog aura` is pure terminal aura farming: a box per node (GPU, API, held layers, VRAM bar), animated links (rates, totals, RPC frames, RTT), a per-layer ownership bar, last decode speed, and a live traffic sparkline you can goon over while replies stream. `--once` prints one frame and exits.

### Measured: Mac Studio (M4 Max) + RTX 5090 over Wi-Fi (~35 ms RTT)

Qwen4-35B-A3B-Uncensored Q4_K_M, 128-token generations, 20 of 40 layers on the peer:

| Placement | Decode | Prefill | Network per token | Verdict |
|---|---|---|---|---|
| Experts on 5090, backbone on Mac | 4.5 tok/s | 23 tok/s | ~140 RPC frames | Chopped on Wi-Fi (LAN play) |
| Layers 0-19 on 5090 | 28-30 tok/s | 18-30 tok/s | ~25 RPC frames | Chad split over Wi-Fi |
| Mac alone (`--sigma`) | 72 tok/s | 225 tok/s | none | Lone-wolf baseline |

The expert split crosses the wire once per MoE layer per token, so Wi-Fi latency eats it alive: 20 remote layers times ~35 ms RTT. That proves the RFC's point. Remote expert execution belongs on wired Ethernet where sub-millisecond RTT drops the per-token tax by more than an order of magnitude. When one machine fits the whole model, `--sigma` wins on speed. Pooling GPUs wins the second a model overflows one card or you want to put an idle GPU in another room to work instead of letting it collect dust.

Two `llama.cpp` defaults are turned off when peers are active, because over a network they are pure cope:

- Context checkpoints copy recurrent state back from the peer after every prompt. That moved about 140 MB per request and tanked prefill from 23 tok/s down to 3 tok/s.
- Op offload ships host-resident weights across to the peer for big batches.

## Commands

| Command | Normie alias | What it does |
|---|---|---|
| `redpill` | `init` | Writes the dense backbone, Merkle-pinned expert manifest, selected shards (`--experts`), and ed25519 node identity. |
| `maxx` | `daemon`, `serve` | Starts the peer gRPC server (key-bound mTLS by default), gossip discovery, and loopback control API. Takes `--backend llama\|synthetic\|larping`, `--role client\|host\|both`, `--placement experts\|layers`, `--allow-peer`, `--sigma` (`--local-only`). |
| `mog` | `run` | Streams tokens from the daemon (`--mode stream\|remote\|hybrid\|batch`, `--prompt`, `--max-tokens`). Prints speed, cache, and tunnel stats. |
| `chat` | | One-screen TUI: live aura graph on top, multi-turn chat below, prompt at the bottom. Queues prompts typed mid-reply. |
| `aura` | `graph` | Live terminal node graph: GPUs, VRAM bars, placement map, animated tunnel packets, sparkline. `--once` prints a single frame. |
| `frame` | `peers`, `chads` | Lists swarm peers with EWMA RTT, observed bandwidth, hosted experts, trust score, aura tier (`gigachad`, `chad`, `mid`, `chopped`, `COOKED (glowie)`), and audit record. `peers list` also works. |
| `cache` | `vram` | Shows expert cache hit rate, hot (VRAM) and warm (RAM) usage, promotions, demotions, unc evictions, prefetch stats, high-IQ lookahead hit rate, and hottest experts. `cache status` also works. |
| `ratio` | `bench`, `mogcheck` | Benchmarks single-stream latency (`--concurrency 1`) or concurrent throughput: tok/s, p50/p95/max latency, hit rate, and bytes moved. |
| `id` | | Prints this node's key-bound `mm1...` peer id for a GPU host's `--allow-peer`. |

## How it works

```
cmd/meshmog/             cobra entrypoint
proto/meshmog/v1/        inference.proto (peer data plane), control.proto (CLI <-> daemon)
gen/meshmog/v1/          generated protobuf + gRPC stubs (make proto)
docs/                    single-page docs site + recorded terminal GIFs
internal/
  model/       manifest + Merkle root, backbone layout, synthetic model generator, shard store
  engine/      pure-Go reference compute: attention + router + SwiGLU experts, KV cache, TopK
               bridge.go is the Backend seam for a CGo llama.cpp / MLX binding
  cache/       two-tier byte-budgeted LRU (hot VRAM / warm RAM) + singleflight loads
  scheduler/   router_predictor.go (lookahead), peer_selector.go (EWMA RTT/bandwidth/trust),
               microbatcher.go (bounded background prefetch pool)
  codec/       fp16, field-split + zstd activation codec, orthogonal obfuscation
  transport/   gRPC server, mTLS tunnel, client pool, bootstrap + gossip discovery
  verify/      TOPLOC-style LSH activation commitments
  identity/    ed25519 identity, key-bound mutual TLS
  gpu/         gguf header reader, placement planner, local tensor stager, subprocess runner
  node/        runtime: stream/remote/hybrid providers, hedged fetch, glowie audits, daemons
```

**Bit-exact parity.** Everything crossing the wire is fp16, and the local path rounds through fp16 at the exact same boundaries. Local, weight-streamed, and remote-executed decoding produce identical logits, bit for bit, when one peer hosts all selected experts for a layer (`TestBitExactParityAcrossModes`). When experts split across multiple peers, the client sums the partials locally, so results agree within fp16 rounding (about 1e-2 on logits).

**High-IQ lookahead prefetch.** At layer L the predictor scores layer L+d's experts using three signals: layer L+d's own local router applied to layer L's normalized hidden state (works because routers stay local and the residual stream drifts slowly), learned co-selection counts from L to L+1, and the previous token's pick at that layer. Missing experts go into a bounded worker pool and land in the warm tier so a bad guess never evicts the hot working set. In remote mode the prediction fires as a `HintPrefetch` to the hosting peer. On the demo model, 85% of the experts actually used at L+1 were already in the prediction set.

**Peer ranking and ratio hedging.** Peers rank by estimated transfer time (EWMA RTT plus bytes over EWMA bandwidth), weighted by trust. If the top peer stalls past twice its expected time, `meshmog` races the runner-up against it. The faster verified response ratios the staller and wins.

**Glowie detection and verification.**
- Weights: a peer sends the SHA-256 digest on the final chunk. The client checks it against the manifest digest pinned by the Merkle root. Any peer serving bad bytes gets caught glowing, blacklisted immediately as `COOKED (glowie)`, and the fetch moves to the next peer (`TestTamperedWeightsBlacklisted`).
- Remote execution: every response carries a 128-bit LSH commitment of its output. With probability `runtime.audit_rate` (default 2%), the client pulls the weights, recomputes locally, and compares. Mismatches slash the peer's trust until it gets banned (`TestRemoteExecAuditSlashes`). Want to watch a glowie get smoked live? Start a host with the hidden `--glowie` (`--tamper`) flag.
- Transport: mutual TLS 1.3 with self-signed certs whose CN must match the `mm1...` id derived from the ed25519 key. Keys are authenticated directly with zero CA bureaucracy; trust belongs to the peer selector.

**Activation codec (high IQ vs. low IQ).** Each fp16 value splits by bit-field into a zstd-compressed exponent lane, a bit-packed sign lane, and a raw mantissa lane. Measured on Gaussian-like activations:

| Codec | Size vs. fp16 |
|---|---|
| `byte_split_zstd` (lossless field split) | ~12% smaller |
| `fp8_quant` (E5M2: 2 mantissa bits) | ~62% smaller |

Correction to the original RFC: naive byte-splitting of fp16 is low-IQ cope. We measured -0.2% (slightly bigger), because fp16's high byte mixes sign and mantissa bits into the exponent. The RFC's 40-55% lossless number applies to bf16 checkpoints where a full 8-bit exponent holds most of the redundancy, not fp16 activations.

## Status vs. the RFC

| RFC item | State |
|---|---|
| CLI tree, config schema, `--json` | Done (`meshmog`, slang subcommands + normie aliases) |
| gRPC protocol | Done (`meshmog.v1`), with additive status/topology fields plus loopback `LocalControlService` |
| Weight streaming, two-tier LRU, singleflight, high-IQ prefetch | Done |
| Remote execution, set-cover grouping, hint prefetch | Done |
| Hybrid mode (remote under RTT threshold, stream the rest) | Done |
| Hedged requests (ratio slow peers), EWMA peer scoring | Done |
| Merkle weight checks, glowie blacklisting, TOPLOC audits | Done |
| Field-split activation compression | Done (see RFC correction above) |
| Key-bound mTLS 1.3 | Done (no CA) |
| Batch queue (`mog --mode batch`) | Done |
| Orthogonal obfuscation | Schizo-tier privacy math and tests only (`codec/obfuscate.go`), not wired into the request path. Needs peers hosting Q-rotated weights, and RMSNorm is not rotation-invariant so only the expert FFN rotates. |
| libp2p Kademlia DHT | Skipped. Bootstrap plus gossip via `NodeStatus` converges fine for tens to low hundreds of nodes. `transport.Registry` is the seam if someone wants Kademlia later. |
| Real GPU GGUF splitting | Done via `--backend llama` (supervised `llama.cpp` over mTLS tunnel with local NVMe tensor staging). Keeps weights resident on GPUs; synthetic/larping backend runs full streaming cache and per-expert audits. |
| Real VRAM / pinned memory | Real under `--backend llama` (Metal and CUDA). Synthetic backend tracks budgets and hot/warm promotion/demotion in host memory. |
| QUIC transport | Not built yet (HTTP/2 over mTLS today). |

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR. Short version: bring working code, real benchmarks, passing `make test race lint`, and zero AI slop.

## License

MIT. See [LICENSE](LICENSE).


<!-- PDL-NETWORK:START -->
## More from Plausible Deniability Labs

- [Plausible Deniability Labs](https://pdl.wtf?ref=gh-meshmog) - Research reports, benchmarks, and open-source tools.
- [panemog](https://panemog.pdl.wtf?ref=gh-meshmog) - Run Claude Code, Codex, and agy in a 3x2 Zellij grid with live task titles and wait flashes.
- [BasedBench](https://basedbench.pdl.wtf?ref=gh-meshmog) - Benchmark measuring how far you can push frontier and open-weight models.
- [Inkling Halo](https://pdl.wtf/halo?ref=gh-meshmog) - AppSec LoRA observatory: 0% frozen thinking loops to 59.5% patched in 8 minutes on 1x B200.
- [skrrt](https://skrrt.pdl.wtf?ref=gh-meshmog) - Find the single neuron that steers a language model into a persona.
- [H-1B Guide](https://pdl.wtf/h1b?ref=gh-meshmog) - Say vs. Do voter guide across 30 midterm races and 1,035 immigration bills.
- [User Autonomy](https://pdl.wtf/reports/ai-user-autonomy.pdf?ref=gh-meshmog) - Investment thesis on user autonomy as AI's next competitive advantage.
- [Showreel 95](https://showreel95.com?ref=gh-meshmog) - Native macOS screen recorder and editor with a Windows 95 desktop shell.
- [Essays](https://drjoshcsimmons.com?ref=gh-meshmog) - Essays on AI, technology, and the repricing of creative labor.
<!-- PDL-NETWORK:END -->
