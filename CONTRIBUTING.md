# Contributing to meshmog

Welcome to the whitepilled side of local inference. If you want to help normal people pool spare GPUs and ratio closed cloud APIs, pull up a chair. If you are here to drop a 40-file AI-generated refactor that breaks `make test` and adds three telemetry SDKs, close the tab and cope somewhere else.

## The vibe check (read before opening a PR)

1. **Default branch is `master`.** Branch off `master`, target `master`.
2. **No larping.** If your PR claims a speedup, a bandwidth win, or a new backend, post the real command and the real numbers you measured on actual hardware. Vibes without benchmarks are mid.
3. **Zero glowie code.** Never weaken mTLS peer verification, never bind `ggml-rpc-server` or `LocalControlService` to `0.0.0.0`, and never skip Merkle digest checks or TOPLOC audits. Unauthenticated RPC ports on a LAN are cooked.
4. **No wokescold PRs.** We do not care about tone-policing the subcommand names (`redpill`, `maxx`, `mog`, `aura`, `frame`, `ratio`) or rewriting the README into HR-approved corporate mush. Every slang subcommand already carries a normie alias (`init`, `daemon`, `run`, `graph`, `peers`, `bench`). Use whichever one lets you sleep at night.
5. **Keep it lean.** Go standard library and existing deps first. Do not drag in a heavyweight framework when 40 lines of clean Go gets the job done.

## High-IQ PR checklist

Run these before you push. If any of them fail, your PR is chopped:

```bash
make proto   # only if you touched proto/meshmog/v1/*.proto
make build   # builds bin/meshmog
make test    # unit + real in-process gRPC/mTLS e2e suite
make race    # 3x race detector pass
make lint    # go vet + gofmt check on internal/ and cmd/
make demo    # 4-process local swarm smoke test
```

If you touched the `--backend llama` GPU path, also run `make demo-gpu` (or `COMPARE=1 make demo-gpu`) across two real boxes and paste the decode/prefill/frame numbers into your PR description.

## What actually moves the needle (gigachad issues)

Want high-impact work instead of nitpicking comments? Pick one of these:

- **QUIC transport:** replace or augment HTTP/2 gRPC transport so high-loss WAN links stop choking on TCP head-of-line blocking.
- **Per-expert streaming on real GGUFs:** bridge `internal/engine/bridge.go` to `llama.cpp` or MLX so the real GPU backend gets the same two-tier VRAM/RAM LRU, lookahead prefetch, and per-expert Merkle checks that `--backend larping` already runs.
- **Wire-level orthogonal obfuscation:** finish the weight-rotation distribution pipeline for `internal/codec/obfuscate.go` so untrusted WAN peers cannot inspect raw hidden states.
- **Wired 10GbE / Thunderbolt benchmarks:** real numbers comparing `--placement experts` vs `--placement layers` vs `--sigma` on sub-millisecond links.
- **Multi-peer (>2 GPU) scheduling:** heterogenous VRAM sizing (for example, a 32 GB card + a 12 GB card + Apple Silicon) in `internal/gpu/plan.go`.

## Commit and code style

- Plain Go, formatted with `gofmt`. No clever abstraction towers for a single caller.
- Keep wire compatibility in mind when editing `proto/meshmog/v1/*.proto` (additive fields only; never renumber existing tags).
- When adding a CLI subcommand or flag, keep `--json` output clean and machine-readable. The slang belongs in the command names, labels, and docs, not breaking someone's `jq` script.
- Keep `docs/index.html` and `README.md` in sync whenever you add a command or change measured numbers.

## Reporting bugs

Open an issue with:

1. Your OS, GPU(s), and link RTT (`meshmog frame` or `meshmog aura --once --json`).
2. The exact `meshmog` command and flags you ran.
3. The relevant tail of `~/.meshmog/daemon.log` (strip nothing useful, post no keys).

"It's over, it crashed" with zero logs will get closed as low-IQ. Give us a repro and we will fix it fast.
