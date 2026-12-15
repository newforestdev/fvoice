#!/bin/sh
set -eu
cd "$(dirname "$0")"
cargo build --release --locked
lib="${CARGO_TARGET_DIR:-target}/release/mlx.metallib"
if [ ! -s "$lib" ]; then
    echo "Missing $lib. Check the Metal compiler or MLX_PREBUILT_PATH." >&2
    exit 1
fi

# Build the offline Core ML caches only for installed default bundles.
model=../AmphionLive/mac/models/AmphionLive-1.0-4B-MLX-4bit
if [ ! -d "$model" ]; then model=../fvoice-models/AmphionLive-1.0-4B-MLX-4bit; fi
weights="$model/encoder/encoder_mlx.safetensors"
if [ -f "$weights" ]; then
    for i in 0 1 2 3; do
        graph=target/ane24/stack$i.mlmodelc/coremldata.bin
        if [ ! -s "$graph" ] || [ "$weights" -nt "$graph" ] || [ validation/ane-block/export.rb -nt "$graph" ]; then
            FVOICE_MODEL="$model" FVOICE_ANE_LISTENER=target/ane24 validation/ane-listener/prepare.sh
            break
        fi
    done
fi
weights=models/qwen-base/speech_tokenizer/model.safetensors
if [ -f "$weights" ]; then
    for i in 2 4; do
        graph=target/ane/phase$i.mlmodelc/coremldata.bin
        if [ ! -s "$graph" ] || [ "$weights" -nt "$graph" ] || [ validation/ane/export.rb -nt "$graph" ]; then
            validation/ane/prepare.sh
            break
        fi
    done
fi
