#!/bin/bash
# Run from the repository root. Keep the large intermediates on the model volume.
set -euo pipefail
export FVOICE_MODEL=${FVOICE_MODEL:-../fvoice-models/AmphionLive-1.0-4B-MLX-4bit}
export FVOICE_ANE_LISTENER=${FVOICE_ANE_LISTENER:-target/ane24}
dir="$FVOICE_ANE_LISTENER"
mkdir -p "$dir"
cargo test --release --locked --lib export_listener -- --ignored
ruby validation/ane-block/export.rb "$dir" --stack
for i in 0 1 2 3; do
    xcrun coremlcompiler compile "$dir/stack$i.mlmodel" "$dir"
done
swiftc -O validation/ane-listener/placement.swift -o "$dir/check"
"$dir/check" "$dir" > "$dir/placement"
awk '/^placement / {n[$NF]++} END {for (k in n) print "preferred", k, n[k]}' "$dir/placement"
cargo test --release --locked --lib stack_parity -- --ignored --nocapture 2>&1 | tee "$dir/parity.log"
