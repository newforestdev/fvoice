#!/bin/bash
set -euo pipefail
export FVOICE_ANE_LISTENER=target/ane24
out=$(mktemp -d target/dual-test.XXXXXX)
echo "$out"
# Use a custom path for the Metal waveform control with identical weights.
ln -s "$PWD/models/qwen-base" "$out/voice"
swiftc -O validation/monitor.swift -o "$out/monitor"
for name in "$@"; do
  case "$name" in
    both*) voice=models/qwen-base ;;
    listener*) voice="$out/voice" ;;
    *) exit 1 ;;
  esac
  args=(bench --input validation/question.wav --frames 127)
  case "$name" in
    *-irq) args=(bench --input validation/interrupt.wav --frames 202) ;;
    *-paced) args=(wav --input validation/question.wav --tail-frames 98) ;;
  esac
  "$out/monitor" "$out/$name-sys.csv" ./target/release/speech --tts-dir "$voice" "${args[@]}" --backbone 4b \
    --voice-ref validation/voice.wav --trace "$out/$name.csv" --output "$out/$name.wav" \
    2>&1 | tee "$out/$name.txt"
done
