#!/bin/sh
# Install meshmog: curl -fsSL https://raw.githubusercontent.com/jcpsimmons/meshmog/master/install.sh | sh
#
# MESHMOG_BIN_DIR   where to put the binary (default ~/.local/bin)
# MESHMOG_VERSION   release tag to install (default: latest)
set -eu

REPO="jcpsimmons/meshmog"
BIN_DIR="${MESHMOG_BIN_DIR:-$HOME/.local/bin}"

say() { printf '%s\n' "$*"; }
die() { printf 'meshmog install: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

case "$(uname -s)" in
  Darwin) os=darwin ;;
  Linux) os=linux ;;
  MINGW* | MSYS* | CYGWIN*) die "Windows is not supported directly. Install WSL2 and run this script inside it." ;;
  *) die "unsupported OS: $(uname -s)" ;;
esac

case "$(uname -m)" in
  x86_64 | amd64) arch=amd64 ;;
  arm64 | aarch64) arch=arm64 ;;
  *) die "unsupported CPU: $(uname -m)" ;;
esac

if [ "$os" = darwin ] && [ "$arch" = amd64 ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ]; then
  arch=arm64 # shell is running under Rosetta on an Apple Silicon Mac
fi

if have curl; then
  fetch() { curl -fsSL "$1" -o "$2"; }
elif have wget; then
  fetch() { wget -q "$1" -O "$2"; }
else
  die "need curl or wget"
fi

asset="meshmog_${os}_${arch}.tar.gz"
if [ -n "${MESHMOG_VERSION:-}" ]; then
  base="https://github.com/$REPO/releases/download/$MESHMOG_VERSION"
else
  base="https://github.com/$REPO/releases/latest/download"
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT INT TERM

installed=""
say "Downloading $asset"
if fetch "$base/$asset" "$tmp/$asset" 2>/dev/null; then
  # Verify against the release checksums when they are published.
  if fetch "$base/checksums.txt" "$tmp/checksums.txt" 2>/dev/null; then
    want="$(grep " $asset\$" "$tmp/checksums.txt" | cut -d ' ' -f 1)"
    if have sha256sum; then
      got="$(sha256sum "$tmp/$asset" | cut -d ' ' -f 1)"
    elif have shasum; then
      got="$(shasum -a 256 "$tmp/$asset" | cut -d ' ' -f 1)"
    else
      got=""
    fi
    if [ -n "$want" ] && [ -n "$got" ] && [ "$want" != "$got" ]; then
      die "checksum mismatch for $asset"
    fi
  fi
  tar -xzf "$tmp/$asset" -C "$tmp" meshmog
  mkdir -p "$BIN_DIR"
  mv "$tmp/meshmog" "$BIN_DIR/meshmog"
  chmod 755 "$BIN_DIR/meshmog"
  installed="$BIN_DIR/meshmog"
elif have go; then
  say "No release binary for $os/$arch yet; building with go install"
  mkdir -p "$BIN_DIR"
  GOBIN="$BIN_DIR" go install "github.com/$REPO/cmd/meshmog@${MESHMOG_VERSION:-latest}"
  installed="$BIN_DIR/meshmog"
else
  die "no release binary for $os/$arch and Go is not installed. Get Go from https://go.dev/dl/ and run: go install github.com/$REPO/cmd/meshmog@latest"
fi

say "Installed $installed"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) say "Add it to your PATH:  export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac

say ""
say "Next:"
say "  meshmog engine install   # download the llama.cpp engine"
say "  meshmog up               # start meshmog and open the app"
