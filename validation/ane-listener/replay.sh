#!/bin/bash
# Run from the checkout root after prepare.sh and cargo build --release --locked.
set -euo pipefail
models=${FVOICE_ANE_LISTENER:-target/ane24}
dir=$(mktemp -d target/listener-test.XXXXXX)
echo "Replay output in $dir"
# Explicit custom paths keep automatic offload disabled for the Metal controls.
bundle=../AmphionLive/mac/models/AmphionLive-1.0-4B-MLX-4bit
if [[ ! -d $bundle ]]; then bundle=../fvoice-models/AmphionLive-1.0-4B-MLX-4bit; fi
ln -s "$PWD/$bundle" "$dir/bundle"
ln -s "$PWD/models/qwen-base" "$dir/voice"
swiftc -O validation/monitor.swift -o "$dir/monitor"
for label in "${@:-}"; do
    case "$label" in
        metal*) unset FVOICE_ANE_LISTENER ;;
        ane*) export FVOICE_ANE_LISTENER="$models" ;;
        *) echo 'Supply replay names such as metal ane ane-irq ane-paced' >&2; exit 1 ;;
    esac
    args=(bench --input validation/question.wav --frames 127)
    case "$label" in
        *-irq) args=(bench --input validation/interrupt.wav --frames 202) ;;
        *-paced) args=(wav --input validation/question.wav --tail-frames 98) ;;
    esac
    "$dir/monitor" "$dir/$label-sys.csv" ./target/release/speech "${args[@]}" \
        --model-dir "$dir/bundle" --tts-dir "$dir/voice" --voice-ref validation/voice.wav --trace "$dir/$label.csv" \
        --output "$dir/$label.wav" 2>&1 | tee "$dir/$label.log"
done
