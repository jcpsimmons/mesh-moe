#!/usr/bin/env bash
# Three-node local swarm: peers A and B each host half the experts, the
# client holds only the dense backbone. Runs stream + remote generations,
# then prints cache and peer tables. Everything lives in a temp dir.
set -euo pipefail
BIN="${BIN:-$(cd "$(dirname "$0")/.." && pwd)/bin/mesh-moe}"
MODEL="${MODEL:-synthetic-small}"
WORK="$(mktemp -d -t mesh-moe-demo)"
PIDS=()
cleanup() { for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; rm -rf "$WORK"; }
trap cleanup EXIT

mm() { local n=$1; shift; "$BIN" --config "$WORK/$n.yaml" "$@"; }

mm a init --model "$MODEL" --data-dir "$WORK/a" --experts 0-15  >/dev/null
mm b init --model "$MODEL" --data-dir "$WORK/b" --experts 16-31 >/dev/null
mm c init --model "$MODEL" --data-dir "$WORK/c" --experts none  --vram-budget 2 >/dev/null
mm d init --model "$MODEL" --data-dir "$WORK/d" --experts none  >/dev/null
echo "merkle roots (must match):"
for n in a b c d; do grep -o '"merkle_root": "[0-9a-f]\{16\}' "$WORK/$n/models/$MODEL/manifest.json" | sed "s/^/  $n /"; done

for port in 19443 19453 19463 19473; do
  if nc -z 127.0.0.1 $port 2>/dev/null; then echo "port $port busy (stale daemon?)" >&2; exit 1; fi
done
"$BIN" --config "$WORK/a.yaml" daemon --listen 127.0.0.1:19443 --control 127.0.0.1:19444 --serve-experts >"$WORK/a.log" 2>&1 &
PIDS+=($!)
"$BIN" --config "$WORK/b.yaml" daemon --listen 127.0.0.1:19453 --control 127.0.0.1:19454 --serve-experts --bootstrap 127.0.0.1:19443 >"$WORK/b.log" 2>&1 &
PIDS+=($!)
sleep 1
# client only knows A; it finds B through gossip
"$BIN" --config "$WORK/c.yaml" daemon --listen 127.0.0.1:19463 --control 127.0.0.1:19464 --bootstrap 127.0.0.1:19443 >"$WORK/c.log" 2>&1 &
PIDS+=($!)
"$BIN" --config "$WORK/d.yaml" daemon --listen 127.0.0.1:19473 --control 127.0.0.1:19474 --bootstrap 127.0.0.1:19453 --mode remote_exec >"$WORK/d.log" 2>&1 &
PIDS+=($!)
sleep 2

ctl() { mm c "$@" ; }
sed -i.bak 's/control_addr: .*/control_addr: 127.0.0.1:19464/' "$WORK/c.yaml"
sed -i.bak 's/control_addr: .*/control_addr: 127.0.0.1:19474/' "$WORK/d.yaml"

echo; echo "== peers list (client) =="; ctl peers list
echo; echo "== run --mode stream (WAN weight streaming) =="; ctl run -p "The swarm holds the experts." --max-tokens 24 --mode stream
echo; echo "== run --mode stream again (warm cache) =="; ctl run -p "The swarm holds the experts." --max-tokens 24 --mode stream
echo; echo "== cache status =="; ctl cache status --top 5
echo; echo "== bench --concurrency 4 =="; ctl bench --concurrency 4 --prompt-len 16 --gen-len 16
echo; echo "== second client, run --mode remote (LAN remote execution; weights move only for ~2% audits) =="
mm d run -p "The swarm holds the experts." --max-tokens 24 --mode remote
