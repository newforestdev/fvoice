#!/bin/sh
set -eu
cd "$(dirname "$0")"
cargo build --release --locked
lib="${CARGO_TARGET_DIR:-target}/release/mlx.metallib"
if [ ! -s "$lib" ]; then
    echo "Missing $lib. Check the Metal compiler or MLX_PREBUILT_PATH." >&2
    exit 1
fi
