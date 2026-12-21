#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$ROOT/src"
ARENA_ADAPT="$ROOT/terceros/pdf-arena"
BIN_DIR="$ROOT/build/bin"
ASAN_DIR="$ROOT/build/bin-asan"

mkdir -p "$BIN_DIR" "$ASAN_DIR"

SRCS=("$SRC_DIR"/*.c)
COMMON_FLAGS=(-std=c11 -D_POSIX_C_SOURCE=200809L -pthread -Wall -Wextra -Wno-unused-parameter -I"$ARENA_ADAPT" -I"$SRC_DIR")
LIBS=(-lm -ldl -pthread)
CC="${CC:-cc}"
TUNE=(-march=native)
if [[ "$(uname -s)" == Darwin ]]; then
    COMMON_FLAGS+=(-D_DARWIN_C_SOURCE)
    LIBS=(-lm -pthread)
fi
if [[ "$(uname -m)" == arm64 || "$(uname -m)" == aarch64 ]]; then
    TUNE=(-mcpu=native)
fi

MODE="${1:-all}"

build_release() {
    echo "[build] release -> $BIN_DIR/goodhartpdf"
    "$CC" "${COMMON_FLAGS[@]}" -O3 "${TUNE[@]}" -DNDEBUG "${SRCS[@]}" "${LIBS[@]}" -o "$BIN_DIR/goodhartpdf"
}

build_asan() {
    echo "[build] asan+ubsan -> $ASAN_DIR/goodhartpdf"
    "$CC" "${COMMON_FLAGS[@]}" -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer "${SRCS[@]}" "${LIBS[@]}" -o "$ASAN_DIR/goodhartpdf"
}

case "$MODE" in
    release) build_release ;;
    asan)    build_asan ;;
    all)     build_release; build_asan ;;
    *)       echo "Uso: $0 [release|asan|all]" >&2; exit 2 ;;
esac
