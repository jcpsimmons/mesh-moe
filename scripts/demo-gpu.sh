#!/usr/bin/env bash
# Two-machine GPU demo: this Mac (Metal) + a Linux CUDA box, one real GGUF MoE
# model split across both GPUs, ggml RPC carried over meshmog's mTLS tunnel.
#
#   scripts/demo-gpu.sh            deploy, start both daemons, run a prompt, show the aura graph
#   COMPARE=1 scripts/demo-gpu.sh  also benchmark experts vs layers vs --sigma (local-only)
#   scripts/demo-gpu.sh stop       stop both daemons
#
# Then launch directly:  meshmog chat   (or: meshmog aura)
set -euo pipefail

HOST=${HOST:-bigbox}                         # ssh alias / tailnet name of the GPU host
SELF=${SELF:-$(tailscale status --json 2>/dev/null | python3 -c 'import json,sys;print(json.load(sys.stdin)["Self"]["DNSName"].split(".")[0])' 2>/dev/null || hostname -s)}
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-uncensored/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf}
REMOTE_HOME=${REMOTE_HOME:-$(ssh "$HOST" 'echo $HOME')}
REMOTE_MODEL=${REMOTE_MODEL:-$REMOTE_HOME/models/qwen4-35b-a3b-uncensored/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf}
REMOTE_DIR=${REMOTE_DIR:-$REMOTE_HOME/work/meshmog}
REMOTE_LLAMA_BIN=${REMOTE_LLAMA_BIN:-$REMOTE_DIR/llama.cpp-q4/build/bin}
LLAMA_BIN=${LLAMA_BIN:-$HOME/.meshmog/llama.cpp/build/bin}
PLACEMENT=${PLACEMENT:-layers}
PROMPT=${PROMPT:-"In three sentences: what is a Mixture-of-Experts model, and why can its experts live on another computer?"}
CFG=${CFG:-$HOME/.meshmog/config.yaml}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=$ROOT/bin/meshmog
LOG=$HOME/.meshmog/daemon.log

stop_local() {
  pkill -f "(meshmog|mesh-moe) --config .* (maxx|daemon)" 2>/dev/null || true
  for _ in $(seq 1 20); do lsof -iTCP:9443 -sTCP:LISTEN >/dev/null 2>&1 || return 0; sleep 0.5; done
  echo "port 9443 is still in use:"; lsof -iTCP:9443 -sTCP:LISTEN; exit 1
}
stop_remote() { ssh "$HOST" "tmux kill-session -t meshmog 2>/dev/null || tmux kill-session -t meshmoe 2>/dev/null || true"; }

if [[ ${1:-} == stop ]]; then stop_local; stop_remote; echo "stopped"; exit 0; fi

echo "== preflight"
[[ -f $MODEL ]] || { echo "missing local model $MODEL (copy it: rsync -a $HOST:$REMOTE_MODEL $(dirname "$MODEL")/)"; exit 1; }
[[ -x $LLAMA_BIN/llama-server ]] || { echo "missing $LLAMA_BIN/llama-server (run: make llama)"; exit 1; }
if ssh "$HOST" 'command -v rig >/dev/null && rig status | grep -q "^mode: gaming"'; then
  echo "$HOST is in gaming mode: its GPU is reserved. Not starting."; exit 1
fi
ssh "$HOST" "test -f $REMOTE_MODEL && test -x $REMOTE_LLAMA_BIN/ggml-rpc-server" ||
  { echo "$HOST needs $REMOTE_MODEL and $REMOTE_LLAMA_BIN/ggml-rpc-server (llama.cpp built with -DGGML_CUDA=ON -DGGML_RPC=ON)"; exit 1; }

echo "== build + deploy"
(cd "$ROOT" && go build -o bin/meshmog ./cmd/meshmog && GOOS=linux GOARCH=amd64 go build -o bin/meshmog-linux-amd64 ./cmd/meshmog)
ssh "$HOST" "mkdir -p $REMOTE_DIR"
scp -q "$ROOT/bin/meshmog-linux-amd64" "$HOST:$REMOTE_DIR/meshmog.new"
mkdir -p "$(dirname "$CFG")"
MYID=$("$BIN" --config "$CFG" id)
echo "   this node: $SELF ($MYID)"

ssh "$HOST" "mv $REMOTE_DIR/meshmog.new $REMOTE_DIR/meshmog && cat > $REMOTE_DIR/config.yaml" <<YAML
data_dir: $REMOTE_DIR/state
node:
  listen_addr: 0.0.0.0:9443
  advertise_addr: $HOST:9443
  control_addr: 127.0.0.1:9444
gpu:
  backend: llama
  role: host
  model_file: $REMOTE_MODEL
  llama_bin: $REMOTE_LLAMA_BIN
  allow_peers: [$MYID]
YAML
stop_remote
ssh "$HOST" "tmux new-session -d -s meshmog '$REMOTE_DIR/meshmog --config $REMOTE_DIR/config.yaml maxx 2>&1 | tee $REMOTE_DIR/daemon.log'"
for _ in $(seq 1 60); do ssh "$HOST" "grep -q 'daemon up' $REMOTE_DIR/daemon.log" && break; sleep 1; done
ssh "$HOST" "grep -E 'daemon up|level=ERROR' $REMOTE_DIR/daemon.log" | sed 's/^/   '"$HOST"': /' | cut -c1-200
HOSTID=$(ssh "$HOST" "$REMOTE_DIR/meshmog --config $REMOTE_DIR/config.yaml id")
echo "   $HOST id: $HOSTID"

if [[ -f $CFG && ! -f ${CFG}.bak ]]; then
  cp "$CFG" "${CFG}.bak"
fi
cat > "$CFG" <<YAML
data_dir: ~/.meshmog
node:
  listen_addr: 127.0.0.1:9443
  advertise_addr: $SELF:9443
  control_addr: 127.0.0.1:9444
  bootstrap_peers: [$HOSTID@$HOST:9443]
gpu:
  backend: llama
  role: client
  model_file: $MODEL
  llama_bin: $LLAMA_BIN
  placement: $PLACEMENT
  allow_hosts: [$HOSTID]
YAML

start_local() { # extra daemon flags...
  stop_local
  nohup "$BIN" --config "$CFG" maxx "$@" >"$LOG" 2>&1 &
  for _ in $(seq 1 240); do
    st=$("$BIN" --config "$CFG" aura --once --json 2>/dev/null | python3 -c 'import json,sys;print(json.load(sys.stdin).get("state",""))' 2>/dev/null || true)
    [[ $st == ready ]] && return 0
    if [[ $st == error ]]; then echo "daemon error:"; tail -5 "$LOG"; exit 1; fi
    sleep 1
  done
  echo "timed out waiting for the model; see $LOG"; exit 1
}

decode_tps() { # placement label, daemon flags...
  local label=$1; shift
  start_local "$@"
  "$BIN" --config "$CFG" mog -p "Name three uses for a spare GPU, one line each." --max-tokens 64 >/dev/null # warm-up
  local line
  line=$("$BIN" --config "$CFG" mog -p "Explain in four sentences how a network packet finds its way across the internet." --max-tokens 128 | grep -- '^-- .*decode')
  printf "   %-34s %s\n" "$label" "${line#-- }"
}

if [[ ${COMPARE:-0} == 1 ]]; then
  echo "== compare placements (same prompt, 128 tokens)"
  decode_tps "experts on $HOST (backbone local)" --placement experts
  decode_tps "layers 0-19 on $HOST" --placement layers
  decode_tps "sigma local only (no peer)" --sigma
fi

echo "== start $SELF (placement $PLACEMENT)"
start_local --placement "$PLACEMENT"
grep -E "staged|state=ready" "$LOG" | sed 's/^/   /' | cut -c1-160

echo "== mog"
"$BIN" --config "$CFG" mog -p "$PROMPT" --max-tokens 160
echo
echo "== aura"
"$BIN" --config "$CFG" aura --once --width "${COLUMNS:-110}"
echo
echo "Both daemons are still running. Chat + live aura graph:  meshmog chat"
echo "More prompts:  meshmog mog -p '...'      Stop:  $0 stop"
